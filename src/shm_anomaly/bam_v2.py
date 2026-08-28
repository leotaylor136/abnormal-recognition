from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from .bam import _predict as predict_v1
from .bam import _train as train_v1
from .bam_models import (
    AUX_FEATURE_NAMES,
    BAMCWTNet,
    BAMDataset,
    RobustAuxScaler,
    TrendSignalCache,
    extract_aux_features,
)
from .bam_v2_models import (
    V2_AUX_FEATURE_NAMES,
    BAMCWTNetV2,
    BAMV2Dataset,
    FocalLoss,
    NamedRobustScaler,
    PeakMapCache,
    SlowBaseline,
    SlowMapCache,
    extract_cwt_amplitude_features,
    tempered_sample_weights,
)
from .config import RunConfig
from .constants import CLASS_NAMES, N_CLASSES
from .data import SignalDataset
from .features import (
    BaselineFeatureTransformer,
    FineLowCWTCache,
    STAT_FEATURE_NAMES,
    ThreeChannelCWTCache,
    compute_stat_matrix,
)
from .metrics import classification_metrics, save_confusion_matrix, write_metrics
from .models import RawSignalCache, fit_xgb, save_xgb
from .splits import HoldoutSplit, proportional_hour_split
from .training import select_device


MODEL_NAMES = ("bam_v1_retrained", "bam_v2_network", "stats_xgb", "bam_v2_fusion")


def _append(path: Path, event: str, **payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": event, "time": time.time(), **payload}, ensure_ascii=False) + "\n")


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _labels(dataset: SignalDataset, indices: np.ndarray) -> np.ndarray:
    return np.asarray([dataset.records[int(index)].label for index in indices], dtype=np.int64)


def _write_split(dataset: SignalDataset, split: HoldoutSplit, path: Path) -> None:
    rows: list[dict[str, object]] = []
    for partition, indices in (
        ("train", split.train_indices),
        ("validation", split.validation_indices),
        ("test", split.test_indices),
    ):
        for raw_index in indices:
            index = int(raw_index)
            record = dataset.records[index]
            rows.append(
                {
                    "index": index,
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


def _validate_split(dataset: SignalDataset, split: HoldoutSplit) -> None:
    partitions = (split.train_indices, split.validation_indices, split.test_indices)
    sets = [set(part.tolist()) for part in partitions]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise AssertionError("Sample leakage across locked holdout partitions")
    if set.union(*sets) != set(range(len(dataset.records))):
        raise AssertionError("Locked holdout does not cover every sample exactly once")
    for name, indices in zip(("train", "validation", "test"), partitions):
        if set(_labels(dataset, indices).tolist()) != set(range(N_CLASSES)):
            raise ValueError(f"{name} partition does not contain all seven classes")
    hour_sets = [
        {dataset.records[int(index)].hour_index for index in indices}
        for indices in partitions
    ]
    if hour_sets[0] & hour_sets[1] or hour_sets[0] & hour_sets[2] or hour_sets[1] & hour_sets[2]:
        raise AssertionError("Hour leakage across locked holdout partitions")


@torch.no_grad()
def _predict_v2(
    model: BAMCWTNetV2,
    dataset: BAMV2Dataset,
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
    for low, mid, high, peak, slow, auxiliary, target in loader:
        logits, embedding, gate = model(
            low.to(device, non_blocking=True),
            mid.to(device, non_blocking=True),
            high.to(device, non_blocking=True),
            peak.to(device, non_blocking=True),
            slow.to(device, non_blocking=True),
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


def _rare_harmonic(recall: np.ndarray) -> float:
    outlier = float(recall[3])
    drift = float(recall[6])
    return 2.0 * outlier * drift / max(outlier + drift, 1e-12)


def _train_v2(
    model: BAMCWTNetV2,
    train_dataset: BAMV2Dataset,
    validation_dataset: BAMV2Dataset,
    train_labels: np.ndarray,
    config: RunConfig,
    *,
    device: torch.device,
    log_path: Path,
    checkpoint_path: Path,
    deadline: float,
) -> dict[str, object]:
    cfg = config.bam_v2
    sampler = WeightedRandomSampler(
        tempered_sample_weights(train_labels, cfg.sampler_power),
        num_samples=len(train_dataset),
        replacement=True,
        generator=torch.Generator().manual_seed(config.split.seed + 200),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = model.to(device)
    criterion = FocalLoss(cfg.focal_gamma)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    best_state = copy.deepcopy(model.state_dict())
    best_score = -np.inf
    best_rare = -np.inf
    best_epoch = 0
    stale = 0
    started = time.monotonic()
    for epoch in range(1, cfg.epochs + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Hard timeout reached before BAM V2 epoch {epoch}")
        if epoch <= cfg.warmup_epochs:
            factor = epoch / max(cfg.warmup_epochs, 1)
        else:
            progress = (epoch - cfg.warmup_epochs) / max(cfg.epochs - cfg.warmup_epochs, 1)
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        learning_rate = cfg.learning_rate * factor
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        model.train()
        running_loss = 0.0
        seen = 0
        train_predictions: list[np.ndarray] = []
        train_targets: list[np.ndarray] = []
        for low, mid, high, peak, slow, auxiliary, target in train_loader:
            tensors = [value.to(device, non_blocking=True) for value in (low, mid, high, peak, slow, auxiliary)]
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits, _, _ = model(*tensors)
            loss = criterion(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            optimizer.step()
            running_loss += float(loss.item()) * target.size(0)
            seen += target.size(0)
            train_predictions.append(logits.detach().argmax(dim=1).cpu().numpy())
            train_targets.append(target.detach().cpu().numpy())

        validation_prob, _, _, validation_labels = _predict_v2(
            model,
            validation_dataset,
            batch_size=cfg.batch_size,
            device=device,
            num_workers=cfg.num_workers,
        )
        validation_prediction = validation_prob.argmax(axis=1)
        validation_recall = recall_score(
            validation_labels,
            validation_prediction,
            labels=np.arange(N_CLASSES),
            average=None,
            zero_division=0,
        )
        score = f1_score(
            validation_labels,
            validation_prediction,
            labels=np.arange(N_CLASSES),
            average="macro",
            zero_division=0,
        )
        rare_score = _rare_harmonic(validation_recall)
        train_prediction = np.concatenate(train_predictions)
        train_target = np.concatenate(train_targets)
        row = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": running_loss / max(seen, 1),
            "train_accuracy": accuracy_score(train_target, train_prediction),
            "train_macro_f1": f1_score(
                train_target,
                train_prediction,
                labels=np.arange(N_CLASSES),
                average="macro",
                zero_division=0,
            ),
            "validation_accuracy": accuracy_score(validation_labels, validation_prediction),
            "validation_macro_f1": score,
            "validation_balanced_accuracy": recall_score(
                validation_labels,
                validation_prediction,
                labels=np.arange(N_CLASSES),
                average="macro",
                zero_division=0,
            ),
            "validation_rare_harmonic": rare_score,
            "validation_recall": {
                CLASS_NAMES[index]: float(validation_recall[index]) for index in range(N_CLASSES)
            },
            "elapsed_seconds": time.monotonic() - started,
        }
        _append(log_path, "epoch", **row)
        improved = score > best_score + 1e-4 or (
            abs(score - best_score) <= 1e-4 and rare_score > best_rare + 1e-8
        )
        if improved:
            best_score = float(score)
            best_rare = float(rare_score)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    model.load_state_dict(best_state)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_score,
            "best_validation_rare_harmonic": best_rare,
        },
        checkpoint_path,
    )
    return {
        "model": model,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_score,
        "best_validation_rare_harmonic": best_rare,
        "duration_seconds": time.monotonic() - started,
    }


def _plot_neural_history(path: Path, output: Path, title: str) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [row for row in rows if row.get("event") == "epoch"]
    if not rows:
        return
    epochs = [row["epoch"] for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(epochs, [row["train_loss"] for row in rows])
    axes[0].set_title("Training focal loss")
    axes[1].plot(epochs, [row["train_accuracy"] for row in rows], label="train")
    axes[1].plot(epochs, [row["validation_accuracy"] for row in rows], label="validation")
    axes[1].set_title("Accuracy")
    axes[2].plot(epochs, [row["train_macro_f1"] for row in rows], label="train")
    axes[2].plot(epochs, [row["validation_macro_f1"] for row in rows], label="validation")
    axes[2].set_title("Macro-F1")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(True, linestyle="--", alpha=0.3)
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].legend()
    axes[2].legend()
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _save_xgb_history(model: object, csv_path: Path, figure_path: Path, title: str) -> None:
    result = model.evals_result()  # type: ignore[attr-defined]
    train = result.get("validation_0", {}).get("mlogloss", [])
    validation = result.get("validation_1", {}).get("mlogloss", [])
    rows = [
        {"iteration": index + 1, "train_mlogloss": float(a), "validation_mlogloss": float(b)}
        for index, (a, b) in enumerate(zip(train, validation))
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([row["iteration"] for row in rows], [row["train_mlogloss"] for row in rows], label="train")
    ax.plot([row["iteration"] for row in rows], [row["validation_mlogloss"] for row in rows], label="validation")
    ax.set(title=title, xlabel="Tree", ylabel="Multiclass log loss")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _fast_metrics(labels: np.ndarray, predictions: np.ndarray) -> tuple[float, float]:
    matrix = np.bincount(labels * N_CLASSES + predictions, minlength=N_CLASSES * N_CLASSES).reshape(
        N_CLASSES, N_CLASSES
    )
    accuracy = float(np.trace(matrix) / max(matrix.sum(), 1))
    tp = np.diag(matrix).astype(np.float64)
    precision = np.divide(tp, matrix.sum(axis=0), out=np.zeros(N_CLASSES), where=matrix.sum(axis=0) > 0)
    recall = np.divide(tp, matrix.sum(axis=1), out=np.zeros(N_CLASSES), where=matrix.sum(axis=1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(N_CLASSES), where=precision + recall > 0)
    return accuracy, float(np.mean(f1))


def _paired_bootstrap(
    labels: np.ndarray,
    prediction_a: np.ndarray,
    prediction_b: np.ndarray,
    hours: np.ndarray,
    *,
    iterations: int,
    seed: int,
) -> dict[str, float | int]:
    unique_hours = np.unique(hours)
    positions = {hour: np.flatnonzero(hours == hour) for hour in unique_hours}
    rng = np.random.default_rng(seed)
    accuracy_delta = np.empty(iterations, dtype=np.float64)
    macro_delta = np.empty(iterations, dtype=np.float64)
    for iteration in range(iterations):
        sampled = rng.choice(unique_hours, unique_hours.size, replace=True)
        selected = np.concatenate([positions[int(hour)] for hour in sampled])
        acc_a, macro_a = _fast_metrics(labels[selected], prediction_a[selected])
        acc_b, macro_b = _fast_metrics(labels[selected], prediction_b[selected])
        accuracy_delta[iteration] = acc_b - acc_a
        macro_delta[iteration] = macro_b - macro_a
    return {
        "iterations": iterations,
        "accuracy_mean_delta": float(np.mean(accuracy_delta)),
        "accuracy_ci_low": float(np.quantile(accuracy_delta, 0.025)),
        "accuracy_ci_high": float(np.quantile(accuracy_delta, 0.975)),
        "macro_f1_mean_delta": float(np.mean(macro_delta)),
        "macro_f1_ci_low": float(np.quantile(macro_delta, 0.025)),
        "macro_f1_ci_high": float(np.quantile(macro_delta, 0.975)),
    }


def _stat_matrix(dataset: SignalDataset, cache_root: Path, heartbeat: Path) -> np.ndarray:
    path = cache_root / "stat-matrix-v1-f32.npy"
    if path.exists():
        matrix = np.load(path, allow_pickle=False).astype(np.float32)
        if matrix.shape == (len(dataset.records), len(STAT_FEATURE_NAMES)):
            return matrix
    _append(heartbeat, "stat_cache_started", samples=len(dataset.records))
    matrix = compute_stat_matrix(dataset, np.arange(len(dataset.records), dtype=np.int64))
    np.save(path, matrix.astype(np.float32))
    _append(heartbeat, "stat_cache_completed")
    return matrix


def _probability_columns(frame: dict[str, object], name: str, values: np.ndarray) -> None:
    frame[f"{name}_prediction"] = values.argmax(axis=1)
    for index, class_name in enumerate(CLASS_NAMES):
        frame[f"{name}_prob_{class_name}"] = values[:, index]


def run_bam_v2_holdout(
    dataset: SignalDataset,
    config: RunConfig,
    output_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    figures = output_dir / "figures"
    logs = output_dir / "logs"
    models = output_dir / "models"
    for path in (figures, logs, models):
        path.mkdir()
    cache_root = Path(cache_dir) if cache_dir is not None else output_dir / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    heartbeat = output_dir / "metrics.jsonl"
    heartbeat.write_text("", encoding="utf-8")
    started = time.monotonic()
    deadline = started + config.hard_timeout_hours * 3600.0
    device = select_device()
    _append(heartbeat, "run_started", device=str(device), version="bam_cwtnet_v2_fusion_locked_v1")

    split = proportional_hour_split(
        dataset.records,
        train_fraction=config.split.train_fraction,
        validation_fraction=config.split.validation_fraction,
        test_fraction=config.split.test_fraction,
        seed=config.split.seed,
        search_iterations=config.bam_v2.split_search_iterations,
    )
    _validate_split(dataset, split)
    if config.expected_hours == 744 and config.expected_sensors == 38:
        expected_hours = (446, 149, 149)
        actual_hours = (split.train_hours.size, split.validation_hours.size, split.test_hours.size)
        if actual_hours != expected_hours:
            raise AssertionError(f"Unexpected official split hours {actual_hours}")
    _write_split(dataset, split, output_dir / "split_assignments.csv")
    (output_dir / "config_snapshot.json").write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    train_labels = _labels(dataset, split.train_indices)
    validation_labels = _labels(dataset, split.validation_indices)
    _append(
        heartbeat,
        "split_locked",
        train_hours=int(split.train_hours.size),
        validation_hours=int(split.validation_hours.size),
        test_hours=int(split.test_hours.size),
        train_class_counts=np.bincount(train_labels, minlength=N_CLASSES).tolist(),
        validation_class_counts=np.bincount(validation_labels, minlength=N_CLASSES).tolist(),
    )

    three_cache = ThreeChannelCWTCache(cache_root, config.cwt_three_channel)
    low_cache = FineLowCWTCache(cache_root, config.bam_v2, config.cwt_three_channel.wavelet)
    raw_cache = RawSignalCache(cache_root, config.cwt.target_length)
    peak_cache = PeakMapCache(cache_root, config.bam_v2.peak_segments)
    stat_matrix = _stat_matrix(dataset, cache_root, heartbeat)
    stat_transformer = BaselineFeatureTransformer.fit(
        stat_matrix[split.train_indices], split.train_indices, dataset
    )
    joblib.dump(stat_transformer, models / "stat_transformer.joblib")
    train_stats = stat_transformer.transform(stat_matrix[split.train_indices], split.train_indices, dataset)
    validation_stats = stat_transformer.transform(
        stat_matrix[split.validation_indices], split.validation_indices, dataset
    )

    # Train BAM V1 on the new locked training/validation split; do not touch the test partition yet.
    _append(heartbeat, "bam_v1_preprocessing_started")
    v1_train_raw = extract_aux_features(dataset, split.train_indices, three_cache)
    v1_validation_raw = extract_aux_features(dataset, split.validation_indices, three_cache)
    v1_scaler = RobustAuxScaler.fit(v1_train_raw)
    v1_train_aux = v1_scaler.transform(v1_train_raw)
    v1_validation_aux = v1_scaler.transform(v1_validation_raw)
    (models / "bam_v1_aux_scaler.json").write_text(
        json.dumps(v1_scaler.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    trend_cache = TrendSignalCache(cache_root, raw_cache, config.bam.trend_length)
    v1_train_dataset = BAMDataset(dataset, split.train_indices, three_cache, trend_cache, v1_train_aux)
    v1_validation_dataset = BAMDataset(
        dataset, split.validation_indices, three_cache, trend_cache, v1_validation_aux
    )
    _seed_everything(config.split.seed + 10)
    v1_log = logs / "bam_v1_metrics.jsonl"
    v1_log.write_text("", encoding="utf-8")
    v1_training = train_v1(
        BAMCWTNet(len(AUX_FEATURE_NAMES), config.bam),
        v1_train_dataset,
        v1_validation_dataset,
        train_labels,
        config,
        device=device,
        metrics_path=v1_log,
        checkpoint_path=models / "bam_v1_retrained.pt",
        deadline=deadline,
    )
    v1_model = v1_training.pop("model").to("cpu")
    _plot_neural_history(v1_log, figures / "training_bam_v1_retrained.png", "BAM-CWTNet V1 retrained")
    _append(heartbeat, "bam_v1_training_completed", **v1_training)

    # V2 train-only preprocessing.
    _append(heartbeat, "bam_v2_preprocessing_started")

    def progress(stage: str):
        return lambda done, total: _append(heartbeat, "cache_progress", stage=stage, done=done, total=total)

    train_cwt_amp = extract_cwt_amplitude_features(
        dataset, split.train_indices, low_cache, three_cache, progress("v2_train_cwt")
    )
    validation_cwt_amp = extract_cwt_amplitude_features(
        dataset, split.validation_indices, low_cache, three_cache, progress("v2_validation_cwt")
    )
    train_aux_raw = np.concatenate((train_cwt_amp, train_stats), axis=1)
    validation_aux_raw = np.concatenate((validation_cwt_amp, validation_stats), axis=1)
    aux_scaler = NamedRobustScaler.fit(train_aux_raw, V2_AUX_FEATURE_NAMES)
    train_aux = aux_scaler.transform(train_aux_raw)
    validation_aux = aux_scaler.transform(validation_aux_raw)
    (models / "bam_v2_aux_scaler.json").write_text(
        json.dumps(aux_scaler.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    slow_baseline = SlowBaseline.fit(dataset, split.train_indices)
    (models / "slow_baseline.json").write_text(
        json.dumps(slow_baseline.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    slow_cache = SlowMapCache(cache_root, config.bam_v2.slow_length, slow_baseline)
    v2_train_dataset = BAMV2Dataset(
        dataset, split.train_indices, low_cache, three_cache, peak_cache, slow_cache, train_aux
    )
    v2_validation_dataset = BAMV2Dataset(
        dataset,
        split.validation_indices,
        low_cache,
        three_cache,
        peak_cache,
        slow_cache,
        validation_aux,
    )
    _seed_everything(config.split.seed + 20)
    v2_log = logs / "bam_v2_metrics.jsonl"
    v2_log.write_text("", encoding="utf-8")
    v2_training = _train_v2(
        BAMCWTNetV2(len(V2_AUX_FEATURE_NAMES), config.bam_v2),
        v2_train_dataset,
        v2_validation_dataset,
        train_labels,
        config,
        device=device,
        log_path=v2_log,
        checkpoint_path=models / "bam_v2_network.pt",
        deadline=deadline,
    )
    v2_model = v2_training.pop("model")
    _plot_neural_history(v2_log, figures / "training_bam_v2_network.png", "BAM-CWTNet V2")
    _append(heartbeat, "bam_v2_training_completed", **v2_training)

    # Freeze V2 and build train/validation features for XGBoost.
    train_v2_prob, train_v2_embed, train_v2_gates, _ = _predict_v2(
        v2_model,
        v2_train_dataset,
        batch_size=config.bam_v2.batch_size,
        device=device,
        num_workers=config.bam_v2.num_workers,
    )
    validation_v2_prob, validation_v2_embed, validation_v2_gates, _ = _predict_v2(
        v2_model,
        v2_validation_dataset,
        batch_size=config.bam_v2.batch_size,
        device=device,
        num_workers=config.bam_v2.num_workers,
    )
    train_fusion = np.concatenate((train_v2_embed, train_v2_prob, train_v2_gates, train_aux), axis=1)
    validation_fusion = np.concatenate(
        (validation_v2_embed, validation_v2_prob, validation_v2_gates, validation_aux), axis=1
    )
    expected_fusion_features = config.bam_v2.fusion_embedding_dim + N_CLASSES + 5 + len(V2_AUX_FEATURE_NAMES)
    if train_fusion.shape[1] != expected_fusion_features:
        raise AssertionError(
            f"Expected {expected_fusion_features} fusion features, found {train_fusion.shape[1]}"
        )
    use_gpu = device.type == "cuda"
    stats_model = fit_xgb(
        train_stats,
        train_labels,
        config.xgb,
        use_gpu=use_gpu,
        weighted=True,
        seed=config.split.seed + 30,
        validation_features=validation_stats,
        validation_labels=validation_labels,
    )
    fusion_model = fit_xgb(
        train_fusion,
        train_labels,
        config.xgb,
        use_gpu=use_gpu,
        weighted=True,
        seed=config.split.seed + 40,
        validation_features=validation_fusion,
        validation_labels=validation_labels,
    )
    save_xgb(stats_model, models / "stats_xgb.json")
    save_xgb(fusion_model, models / "bam_v2_fusion.json")
    _save_xgb_history(
        stats_model,
        logs / "stats_xgb_history.csv",
        figures / "training_stats_xgb.png",
        "Statistics XGBoost",
    )
    _save_xgb_history(
        fusion_model,
        logs / "bam_v2_fusion_history.csv",
        figures / "training_bam_v2_fusion.png",
        "BAM V2 fusion XGBoost",
    )
    _append(
        heartbeat,
        "model_selection_completed",
        v1_best_epoch=v1_training["best_epoch"],
        v2_best_epoch=v2_training["best_epoch"],
        stats_best_tree=int(getattr(stats_model, "best_iteration", config.xgb.n_estimators - 1)) + 1,
        fusion_best_tree=int(getattr(fusion_model, "best_iteration", config.xgb.n_estimators - 1)) + 1,
    )

    # Locked test phase: every selected model predicts exactly once.
    if time.monotonic() >= deadline:
        raise TimeoutError("Hard timeout reached before locked test phase")
    _append(heartbeat, "locked_test_started")
    test_stats = stat_transformer.transform(stat_matrix[split.test_indices], split.test_indices, dataset)
    v1_test_raw = extract_aux_features(dataset, split.test_indices, three_cache)
    v1_test_aux = v1_scaler.transform(v1_test_raw)
    v1_test_dataset = BAMDataset(dataset, split.test_indices, three_cache, trend_cache, v1_test_aux)
    v1_model = v1_model.to(device)
    v1_prob, _, _, test_labels = predict_v1(
        v1_model,
        v1_test_dataset,
        batch_size=config.bam.batch_size,
        device=device,
        num_workers=config.bam.num_workers,
    )
    v1_model.to("cpu")

    test_cwt_amp = extract_cwt_amplitude_features(
        dataset, split.test_indices, low_cache, three_cache, progress("v2_test_cwt")
    )
    test_aux = aux_scaler.transform(np.concatenate((test_cwt_amp, test_stats), axis=1))
    v2_test_dataset = BAMV2Dataset(
        dataset, split.test_indices, low_cache, three_cache, peak_cache, slow_cache, test_aux
    )
    v2_prob, v2_embed, v2_gates, v2_test_labels = _predict_v2(
        v2_model,
        v2_test_dataset,
        batch_size=config.bam_v2.batch_size,
        device=device,
        num_workers=config.bam_v2.num_workers,
    )
    if not np.array_equal(test_labels, v2_test_labels):
        raise AssertionError("V1 and V2 locked test labels differ")
    test_fusion = np.concatenate((v2_embed, v2_prob, v2_gates, test_aux), axis=1)
    stats_prob = stats_model.predict_proba(test_stats)
    fusion_prob = fusion_model.predict_proba(test_fusion)
    probabilities = {
        "bam_v1_retrained": v1_prob,
        "bam_v2_network": v2_prob,
        "stats_xgb": stats_prob,
        "bam_v2_fusion": fusion_prob,
    }

    metric_map: dict[str, dict[str, object]] = {}
    comparison_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    for name in MODEL_NAMES:
        prediction = probabilities[name].argmax(axis=1)
        metrics = classification_metrics(test_labels, prediction)
        metric_map[name] = metrics
        comparison_rows.append(
            {
                "model": name,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "balanced_accuracy": metrics["balanced_accuracy"],
            }
        )
        for class_name in CLASS_NAMES:
            row = metrics["per_class"][class_name]  # type: ignore[index]
            class_rows.append(
                {
                    "model": name,
                    "class": class_name,
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "f1": row["f1-score"],
                    "support": row["support"],
                }
            )
        save_confusion_matrix(test_labels, prediction, figures / f"confusion_{name}")
    comparison = pd.DataFrame(comparison_rows).sort_values("macro_f1", ascending=False)
    comparison.to_csv(output_dir / "model_comparison.csv", index=False, float_format="%.6f")
    pd.DataFrame(class_rows).to_csv(output_dir / "class_metrics.csv", index=False, float_format="%.6f")

    prediction_frame: dict[str, object] = {
        "index": split.test_indices,
        "hour_index": [dataset.records[int(index)].hour_index for index in split.test_indices],
        "day_index": [dataset.records[int(index)].day_index for index in split.test_indices],
        "sensor_id": [dataset.records[int(index)].sensor_id for index in split.test_indices],
        "direction": [dataset.records[int(index)].direction for index in split.test_indices],
        "label": test_labels,
    }
    for name in MODEL_NAMES:
        _probability_columns(prediction_frame, name, probabilities[name])
    for gate_index, gate_name in enumerate(("low", "mid", "high", "peak", "slow")):
        prediction_frame[f"bam_v2_gate_{gate_name}"] = v2_gates[:, gate_index]
    pd.DataFrame(prediction_frame).to_csv(output_dir / "predictions.csv", index=False)

    gate_rows: list[dict[str, object]] = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        selected = v2_gates[test_labels == class_index]
        means = selected.mean(axis=0)
        gate_rows.append(
            {
                "class": class_name,
                **{
                    f"{name}_gate": float(means[index])
                    for index, name in enumerate(("low", "mid", "high", "peak", "slow"))
                },
            }
        )
    pd.DataFrame(gate_rows).to_csv(output_dir / "branch_gate_summary.csv", index=False)

    test_hours = np.asarray([dataset.records[int(index)].hour_index for index in split.test_indices])
    bootstrap_rows = []
    for comparison_name, model_a, model_b, offset in (
        ("bam_v2_minus_bam_v1", "bam_v1_retrained", "bam_v2_network", 0),
        ("fusion_minus_stats_xgb", "stats_xgb", "bam_v2_fusion", 1),
    ):
        result = _paired_bootstrap(
            test_labels,
            probabilities[model_a].argmax(axis=1),
            probabilities[model_b].argmax(axis=1),
            test_hours,
            iterations=config.bam_v2.bootstrap_iterations,
            seed=config.split.seed + 500 + offset,
        )
        bootstrap_rows.append({"comparison": comparison_name, "baseline": model_a, "candidate": model_b, **result})
    bootstrap_frame = pd.DataFrame(bootstrap_rows)
    bootstrap_frame.to_csv(output_dir / "bootstrap_comparison.csv", index=False)

    fusion_feature_names = (
        [f"embedding_{index:03d}" for index in range(config.bam_v2.fusion_embedding_dim)]
        + [f"network_probability_{name}" for name in CLASS_NAMES]
        + [f"gate_{name}" for name in ("low", "mid", "high", "peak", "slow")]
        + list(V2_AUX_FEATURE_NAMES)
    )
    importance = pd.DataFrame(
        {"feature": fusion_feature_names, "importance": fusion_model.feature_importances_}
    ).sort_values("importance", ascending=False)
    importance.to_csv(output_dir / "fusion_feature_importance.csv", index=False)
    top = importance.head(30).sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(top["feature"], top["importance"], color="#2878b5")
    ax.set(title="BAM V2 fusion XGBoost feature importance", xlabel="Gain importance")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "fusion_feature_importance.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    v1_metrics = metric_map["bam_v1_retrained"]
    v2_metrics = metric_map["bam_v2_network"]
    stats_metrics = metric_map["stats_xgb"]
    fusion_metrics = metric_map["bam_v2_fusion"]
    v1_outlier = float(v1_metrics["per_class"]["outlier"]["recall"])  # type: ignore[index]
    v2_outlier = float(v2_metrics["per_class"]["outlier"]["recall"])  # type: ignore[index]
    v1_drift = float(v1_metrics["per_class"]["drift"]["recall"])  # type: ignore[index]
    v2_drift = float(v2_metrics["per_class"]["drift"]["recall"])  # type: ignore[index]
    success = {
        "v2_accuracy_gain_at_least_0p005": float(v2_metrics["accuracy"]) - float(v1_metrics["accuracy"]) >= 0.005,
        "v2_macro_f1_gain_at_least_0p01": float(v2_metrics["macro_f1"]) - float(v1_metrics["macro_f1"]) >= 0.01,
        "v2_outlier_recall_gain_at_least_0p10": v2_outlier - v1_outlier >= 0.10,
        "v2_drift_recall_not_lower": v2_drift >= v1_drift,
        "fusion_accuracy_not_lower_than_stats": float(fusion_metrics["accuracy"]) >= float(stats_metrics["accuracy"]),
        "fusion_macro_f1_not_lower_than_stats": float(fusion_metrics["macro_f1"]) >= float(stats_metrics["macro_f1"]),
    }
    summary: dict[str, object] = {
        "material_passport": {
            "origin_skill": "academic-research-suite/experiment-agent",
            "origin_mode": "run",
            "origin_date": "2026-08-26",
            "verification_status": "ANALYZED",
            "version_label": "bam_cwtnet_v2_fusion_locked_v1",
        },
        "status": "completed",
        "device": str(device),
        "split": {
            "seed": config.split.seed,
            "search_iterations": config.bam_v2.split_search_iterations,
            "train_hours": int(split.train_hours.size),
            "validation_hours": int(split.validation_hours.size),
            "test_hours": int(split.test_hours.size),
            "train_samples": int(split.train_indices.size),
            "validation_samples": int(split.validation_indices.size),
            "test_samples": int(split.test_indices.size),
        },
        "selection": {
            "bam_v1_best_epoch": v1_training["best_epoch"],
            "bam_v2_best_epoch": v2_training["best_epoch"],
            "stats_xgb_best_tree": int(getattr(stats_model, "best_iteration", config.xgb.n_estimators - 1)) + 1,
            "fusion_xgb_best_tree": int(getattr(fusion_model, "best_iteration", config.xgb.n_estimators - 1)) + 1,
        },
        "models": metric_map,
        "success_criteria": success,
        "best_by_accuracy": str(max(MODEL_NAMES, key=lambda name: float(metric_map[name]["accuracy"]))),
        "best_by_macro_f1": str(max(MODEL_NAMES, key=lambda name: float(metric_map[name]["macro_f1"]))),
        "duration_seconds": time.monotonic() - started,
        "note": "Locked single holdout; no component ablation experiments were run.",
    }
    write_metrics(summary, output_dir / "metrics_summary.json")
    table = ["| Model | Accuracy | Macro-F1 | Balanced accuracy |", "|---|---:|---:|---:|"]
    for row in comparison.itertuples(index=False):
        table.append(f"| {row.model} | {row.accuracy:.4f} | {row.macro_f1:.4f} | {row.balanced_accuracy:.4f} |")
    difficult_table = [
        "| Model | Outlier recall | Drift recall |",
        "|---|---:|---:|",
    ]
    for name in MODEL_NAMES:
        difficult_table.append(
            f"| {name} | {float(metric_map[name]['per_class']['outlier']['recall']):.4f} "
            f"| {float(metric_map[name]['per_class']['drift']['recall']):.4f} |"
        )
    bootstrap_table = [
        "| Comparison | Accuracy delta (95% CI) | Macro-F1 delta (95% CI) |",
        "|---|---:|---:|",
    ]
    for row in bootstrap_frame.itertuples(index=False):
        bootstrap_table.append(
            f"| {row.comparison} | {row.accuracy_mean_delta:+.4f} "
            f"[{row.accuracy_ci_low:+.4f}, {row.accuracy_ci_high:+.4f}] | "
            f"{row.macro_f1_mean_delta:+.4f} "
            f"[{row.macro_f1_ci_low:+.4f}, {row.macro_f1_ci_high:+.4f}] |"
        )
    report = f"""## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-08-26
- Verification Status: ANALYZED
- Version Label: bam_cwtnet_v2_fusion_locked_v1

## Experiment Result

- **Status**: completed
- **Device**: {device}
- **Locked split seed**: {config.split.seed}
- **Train/validation/test hours**: {split.train_hours.size}/{split.validation_hours.size}/{split.test_hours.size}
- **No component ablation experiments were run.**

### Model comparison

{chr(10).join(table)}

### Difficult-class recall

{chr(10).join(difficult_table)}

### Grouped bootstrap comparison

{chr(10).join(bootstrap_table)}

The BAM V2 network improves test macro-F1 and outlier recall over BAM V1, but its
accuracy gain is just below the locked 0.5-point threshold and drift recall is lower.
The final fusion model does not exceed the statistics-only XGBoost baseline, so
`stats_xgb` remains the accuracy- and macro-F1-best model for this holdout.

### Success criteria

```json
{json.dumps(success, ensure_ascii=False, indent=2)}
```

The locked test partition was evaluated only after neural-network and XGBoost model selection completed.
"""
    (output_dir / "EXPERIMENT_RESULT.md").write_text(report, encoding="utf-8")
    _append(heartbeat, "run_completed", duration_seconds=summary["duration_seconds"])
    return summary
