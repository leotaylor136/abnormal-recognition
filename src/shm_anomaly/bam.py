from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader

from .bam_models import (
    AUX_FEATURE_NAMES,
    BAMCWTNet,
    BAMDataset,
    RobustAuxScaler,
    TrendSignalCache,
    extract_aux_features,
    sqrt_class_weights,
)
from .config import RunConfig
from .constants import CLASS_NAMES, N_CLASSES
from .data import SignalDataset
from .features import ThreeChannelCWTCache
from .metrics import classification_metrics, save_confusion_matrix, write_metrics
from .models import RawSignalCache
from .splits import HoldoutSplit, proportional_hour_split
from .training import select_device


def _append_jsonl(path: Path, item: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def _labels(dataset: SignalDataset, indices: np.ndarray) -> np.ndarray:
    return np.asarray([dataset.records[int(index)].label for index in indices], dtype=np.int64)


def _write_split_assignments(dataset: SignalDataset, split: HoldoutSplit, path: Path) -> None:
    rows: list[dict[str, object]] = []
    for partition, indices in (
        ("train", split.train_indices),
        ("validation", split.validation_indices),
        ("test", split.test_indices),
    ):
        for index in indices:
            record = dataset.records[int(index)]
            rows.append(
                {
                    "index": int(index),
                    "partition": partition,
                    "hour_index": record.hour_index,
                    "day_index": record.day_index,
                    "hour_of_day": record.hour_of_day,
                    "sensor_id": record.sensor_id,
                    "direction": record.direction,
                    "label": record.label,
                    "class_name": CLASS_NAMES[record.label],
                }
            )
    pd.DataFrame(rows).sort_values("index").to_csv(path, index=False)


@torch.no_grad()
def _predict(
    model: BAMCWTNet,
    dataset: BAMDataset,
    *,
    batch_size: int,
    device: torch.device,
    num_workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    probabilities: list[np.ndarray] = []
    embeddings: list[np.ndarray] = []
    gates: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for image, trend, auxiliary, target in loader:
        logits, embedding, gate = model(
            image.to(device, non_blocking=True),
            trend.to(device, non_blocking=True),
            auxiliary.to(device, non_blocking=True),
        )
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
        embeddings.append(embedding.cpu().numpy())
        gates.append(gate.cpu().numpy())
        labels.append(target.numpy())
    return (
        np.concatenate(probabilities),
        np.concatenate(embeddings),
        np.concatenate(gates),
        np.concatenate(labels),
    )


def _train(
    model: BAMCWTNet,
    train_dataset: BAMDataset,
    validation_dataset: BAMDataset,
    train_labels: np.ndarray,
    config: RunConfig,
    *,
    device: torch.device,
    metrics_path: Path,
    checkpoint_path: Path,
    deadline: float,
) -> dict[str, object]:
    bam = config.bam
    model = model.to(device)
    train_loader = DataLoader(
        train_dataset,
        batch_size=bam.batch_size,
        shuffle=True,
        num_workers=bam.num_workers,
        pin_memory=device.type == "cuda",
    )
    weights = sqrt_class_weights(
        train_labels,
        device,
        bam.class_weight_min,
        bam.class_weight_max,
    )
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=bam.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=bam.learning_rate,
        weight_decay=bam.weight_decay,
    )
    best_state = copy.deepcopy(model.state_dict())
    best_score = -np.inf
    best_epoch = 0
    stale = 0
    started = time.monotonic()
    for epoch in range(1, bam.epochs + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Hard timeout reached before BAM-CWTNet epoch {epoch}")
        if epoch <= bam.warmup_epochs:
            factor = epoch / max(bam.warmup_epochs, 1)
        else:
            progress = (epoch - bam.warmup_epochs) / max(bam.epochs - bam.warmup_epochs, 1)
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        learning_rate = bam.learning_rate * factor
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        model.train()
        running_loss = 0.0
        count = 0
        train_predictions: list[np.ndarray] = []
        train_targets: list[np.ndarray] = []
        for image, trend, auxiliary, target in train_loader:
            image = image.to(device, non_blocking=True)
            trend = trend.to(device, non_blocking=True)
            auxiliary = auxiliary.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits, _, _ = model(image, trend, auxiliary)
            loss = criterion(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), bam.gradient_clip_norm)
            optimizer.step()
            running_loss += float(loss.item()) * target.size(0)
            count += target.size(0)
            train_predictions.append(logits.detach().argmax(dim=1).cpu().numpy())
            train_targets.append(target.detach().cpu().numpy())
        validation_probabilities, _, _, validation_labels = _predict(
            model,
            validation_dataset,
            batch_size=bam.batch_size,
            device=device,
            num_workers=bam.num_workers,
        )
        validation_predictions = validation_probabilities.argmax(axis=1)
        train_prediction = np.concatenate(train_predictions)
        train_target = np.concatenate(train_targets)
        validation_recall = recall_score(
            validation_labels,
            validation_predictions,
            labels=np.arange(N_CLASSES),
            average=None,
            zero_division=0,
        )
        score = f1_score(
            validation_labels,
            validation_predictions,
            labels=np.arange(N_CLASSES),
            average="macro",
            zero_division=0,
        )
        row = {
            "event": "epoch",
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": running_loss / max(count, 1),
            "train_accuracy": accuracy_score(train_target, train_prediction),
            "train_macro_f1": f1_score(
                train_target,
                train_prediction,
                labels=np.arange(N_CLASSES),
                average="macro",
                zero_division=0,
            ),
            "validation_accuracy": accuracy_score(validation_labels, validation_predictions),
            "validation_macro_f1": score,
            "validation_balanced_accuracy": recall_score(
                validation_labels,
                validation_predictions,
                labels=np.arange(N_CLASSES),
                average="macro",
                zero_division=0,
            ),
            "validation_recall": {
                CLASS_NAMES[index]: float(validation_recall[index]) for index in range(N_CLASSES)
            },
            "elapsed_seconds": time.monotonic() - started,
        }
        _append_jsonl(metrics_path, row)
        if score > best_score + 1e-6:
            best_score = float(score)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= bam.patience:
                break
    model.load_state_dict(best_state)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_score,
            "class_weights": weights.detach().cpu().numpy().tolist(),
        },
        checkpoint_path,
    )
    return {
        "model": model,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_score,
        "duration_seconds": time.monotonic() - started,
        "class_weights": weights.detach().cpu().numpy().tolist(),
    }


def _plot_history(metrics_path: Path, output_path: Path) -> None:
    rows = [
        row
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in (json.loads(line),)
        if row.get("event") == "epoch"
    ]
    epochs = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(epochs, [row["train_loss"] for row in rows], linewidth=2)
    axes[0].set_title("Training loss")
    axes[0].set_ylabel("Weighted cross-entropy")
    axes[1].plot(epochs, [row["train_accuracy"] for row in rows], label="train", linewidth=2)
    axes[1].plot(epochs, [row["validation_accuracy"] for row in rows], label="validation", linewidth=2)
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[2].plot(epochs, [row["train_macro_f1"] for row in rows], label="train", linewidth=2)
    axes[2].plot(epochs, [row["validation_macro_f1"] for row in rows], label="validation", linewidth=2)
    axes[2].set_title("Macro-F1")
    axes[2].legend()
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(True, linestyle="--", alpha=0.35)
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].set_ylim(0.0, 1.02)
    axes[2].set_ylim(0.0, 1.02)
    fig.suptitle("BAM-CWTNet training curves", fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_bam_holdout(
    dataset: SignalDataset,
    config: RunConfig,
    output_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    models_dir = output_dir / "models"
    figures_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)
    cache_root = Path(cache_dir) if cache_dir is not None else output_dir / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    deadline = started + config.hard_timeout_hours * 3600.0
    metrics_path = output_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    _append_jsonl(metrics_path, {"event": "run_started", "device": str(select_device())})

    split = proportional_hour_split(
        dataset.records,
        train_fraction=config.split.train_fraction,
        validation_fraction=config.split.validation_fraction,
        test_fraction=config.split.test_fraction,
        seed=config.split.seed,
    )
    _write_split_assignments(dataset, split, output_dir / "split_assignments.csv")
    (output_dir / "config_snapshot.json").write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _append_jsonl(
        metrics_path,
        {
            "event": "split_completed",
            "train_hours": int(split.train_hours.size),
            "validation_hours": int(split.validation_hours.size),
            "test_hours": int(split.test_hours.size),
        },
    )

    cwt_cache = ThreeChannelCWTCache(cache_root, config.cwt_three_channel)
    raw_cache = RawSignalCache(cache_root, config.cwt.target_length)
    trend_cache = TrendSignalCache(cache_root, raw_cache, config.bam.trend_length)
    _append_jsonl(metrics_path, {"event": "aux_features_started"})
    train_aux_raw = extract_aux_features(dataset, split.train_indices, cwt_cache)
    validation_aux_raw = extract_aux_features(dataset, split.validation_indices, cwt_cache)
    test_aux_raw = extract_aux_features(dataset, split.test_indices, cwt_cache)
    aux_scaler = RobustAuxScaler.fit(train_aux_raw)
    train_aux = aux_scaler.transform(train_aux_raw)
    validation_aux = aux_scaler.transform(validation_aux_raw)
    test_aux = aux_scaler.transform(test_aux_raw)
    (output_dir / "aux_scaler.json").write_text(
        json.dumps(aux_scaler.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    np.savez_compressed(
        output_dir / "aux_features.npz",
        feature_names=np.asarray(AUX_FEATURE_NAMES),
        train=train_aux,
        validation=validation_aux,
        test=test_aux,
    )
    _append_jsonl(metrics_path, {"event": "aux_features_completed"})

    train_dataset = BAMDataset(dataset, split.train_indices, cwt_cache, trend_cache, train_aux)
    validation_dataset = BAMDataset(dataset, split.validation_indices, cwt_cache, trend_cache, validation_aux)
    test_dataset = BAMDataset(dataset, split.test_indices, cwt_cache, trend_cache, test_aux)
    train_labels = _labels(dataset, split.train_indices)
    seed = config.split.seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = select_device()
    model = BAMCWTNet(len(AUX_FEATURE_NAMES), config.bam)
    _append_jsonl(metrics_path, {"event": "training_started", "device": str(device)})
    training = _train(
        model,
        train_dataset,
        validation_dataset,
        train_labels,
        config,
        device=device,
        metrics_path=metrics_path,
        checkpoint_path=models_dir / "bam_cwtnet.pt",
        deadline=deadline,
    )
    model = training.pop("model")
    _append_jsonl(metrics_path, {"event": "training_completed", **training})
    _plot_history(metrics_path, figures_dir / "training_bam_cwtnet.png")

    if time.monotonic() >= deadline:
        raise TimeoutError("Hard timeout reached before BAM-CWTNet test prediction")
    probabilities, embeddings, gates, test_labels = _predict(
        model,
        test_dataset,
        batch_size=config.bam.batch_size,
        device=device,
        num_workers=config.bam.num_workers,
    )
    predictions = probabilities.argmax(axis=1)
    metrics = classification_metrics(test_labels, predictions)
    save_confusion_matrix(test_labels, predictions, figures_dir / "confusion_bam_cwtnet")

    prediction_rows: dict[str, object] = {
        "index": split.test_indices,
        "label": test_labels,
        "prediction": predictions,
    }
    for class_index, class_name in enumerate(CLASS_NAMES):
        prediction_rows[f"prob_{class_name}"] = probabilities[:, class_index]
    pd.DataFrame(prediction_rows).to_csv(output_dir / "predictions.csv", index=False)
    class_rows = []
    for class_name in CLASS_NAMES:
        row = metrics["per_class"][class_name]
        class_rows.append(
            {
                "class": class_name,
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1-score"],
                "support": row["support"],
            }
        )
    pd.DataFrame(class_rows).to_csv(output_dir / "class_metrics.csv", index=False)
    gate_rows = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        selected = gates[test_labels == class_index]
        mean_gate = selected.mean(axis=0) if selected.size else np.zeros(3)
        gate_rows.append(
            {
                "class": class_name,
                "low_gate": mean_gate[0],
                "mid_gate": mean_gate[1],
                "high_gate": mean_gate[2],
            }
        )
    pd.DataFrame(gate_rows).to_csv(output_dir / "band_gate_summary.csv", index=False)
    np.save(output_dir / "test_embeddings.npy", embeddings.astype(np.float32))

    summary = {
        "material_passport": {
            "origin_skill": "academic-research-suite/experiment-agent",
            "origin_mode": "run",
            "origin_date": "2026-08-25",
            "verification_status": "ANALYZED",
            "version_label": "bam_cwtnet_first_run_v1",
        },
        "status": "completed",
        "device": str(device),
        "split": {
            "train_hours": int(split.train_hours.size),
            "validation_hours": int(split.validation_hours.size),
            "test_hours": int(split.test_hours.size),
            "train_samples": int(split.train_indices.size),
            "validation_samples": int(split.validation_indices.size),
            "test_samples": int(split.test_indices.size),
        },
        "best_epoch": training["best_epoch"],
        "best_validation_macro_f1": training["best_validation_macro_f1"],
        "training_seconds": training["duration_seconds"],
        "test_metrics": metrics,
        "duration_seconds": time.monotonic() - started,
        "cache_dir": str(cache_root),
        "note": "Single fixed holdout; no ablation experiments were run.",
    }
    write_metrics(summary, output_dir / "metrics_summary.json")
    report = f"""## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-08-25
- Verification Status: ANALYZED
- Version Label: bam_cwtnet_first_run_v1

## BAM-CWTNet First-Run Result

- Status: completed
- Device: {device}
- Split: {split.train_hours.size}/{split.validation_hours.size}/{split.test_hours.size} hours
- Best epoch: {training['best_epoch']}
- Best validation macro-F1: {training['best_validation_macro_f1']:.6f}
- Test accuracy: {metrics['accuracy']:.6f}
- Test macro-F1: {metrics['macro_f1']:.6f}
- Test balanced accuracy: {metrics['balanced_accuracy']:.6f}
- No ablation experiments were run.
- This is an exploratory single-holdout result because the fixed test set was previously inspected.
"""
    (output_dir / "EXPERIMENT_RESULT.md").write_text(report, encoding="utf-8")
    _append_jsonl(metrics_path, {"event": "run_completed", "duration_seconds": summary["duration_seconds"]})
    return summary
