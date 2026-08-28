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
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score
from torch import nn
from torch.utils.data import DataLoader

from .bam_v2 import (
    _append,
    _labels,
    _paired_bootstrap,
    _plot_neural_history,
    _predict_v2,
    _probability_columns,
    _save_xgb_history,
    _seed_everything,
    _stat_matrix,
    _train_v2,
    _validate_split,
)
from .bam_v2_models import (
    BAMCWTNetV2,
    BAMV2Dataset,
    NamedRobustScaler,
    PeakMapCache,
    SlowBaseline,
    SlowMapCache,
    V2_AUX_FEATURE_NAMES,
    extract_cwt_amplitude_features,
)
from .bam_v3_models import (
    EXPERT_NAMES,
    BAMCWTNetV3,
    ClassBalancedFocalLoss,
    FullEpochRandomSampler,
    FusionInputs,
    ReliabilityResidualFusion,
    class_balanced_weights,
    probability_to_logits,
)
from .config import RunConfig
from .constants import CLASS_NAMES, N_CLASSES
from .data import SignalDataset
from .features import (
    BaselineFeatureTransformer,
    FineLowCWTCache,
    STAT_FEATURE_NAMES,
    ThreeChannelCWTCache,
)
from .metrics import classification_metrics, save_confusion_matrix, write_metrics
from .models import fit_xgb, save_xgb
from .splits import HoldoutSplit, ValidationSubsplit, proportional_hour_split, validation_hour_subsplit
from .training import select_device


MODEL_NAMES = (
    "bam_v2_retrained",
    "stats_xgb",
    "bam_v3_network",
    "fixed_mean_fusion",
    "bam_v3_reliability_fusion",
)


def _write_locked_split(
    dataset: SignalDataset,
    split: HoldoutSplit,
    validation: ValidationSubsplit,
    path: Path,
) -> None:
    base = set(validation.base_select_indices.tolist())
    fusion = set(validation.fusion_fit_indices.tolist())
    rows: list[dict[str, object]] = []
    for partition, indices in (
        ("train", split.train_indices),
        ("validation", split.validation_indices),
        ("test", split.test_indices),
    ):
        for raw_index in indices:
            index = int(raw_index)
            record = dataset.records[index]
            validation_role = ""
            if index in base:
                validation_role = "base_select"
            elif index in fusion:
                validation_role = "fusion_fit"
            rows.append(
                {
                    "index": index,
                    "partition": partition,
                    "validation_role": validation_role,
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


def _validate_four_way_split(
    dataset: SignalDataset,
    split: HoldoutSplit,
    validation: ValidationSubsplit,
) -> None:
    _validate_split(dataset, split)
    partitions = (
        split.train_indices,
        validation.base_select_indices,
        validation.fusion_fit_indices,
        split.test_indices,
    )
    sample_sets = [set(values.tolist()) for values in partitions]
    for left in range(len(sample_sets)):
        for right in range(left + 1, len(sample_sets)):
            if sample_sets[left] & sample_sets[right]:
                raise AssertionError("Sample leakage among train/base-select/fusion-fit/test")
    if sample_sets[1] | sample_sets[2] != set(split.validation_indices.tolist()):
        raise AssertionError("Validation subsplit does not cover the locked validation partition")
    hour_sets = [
        {dataset.records[int(index)].hour_index for index in values}
        for values in partitions
    ]
    for left in range(len(hour_sets)):
        for right in range(left + 1, len(hour_sets)):
            if hour_sets[left] & hour_sets[right]:
                raise AssertionError("Hour leakage among train/base-select/fusion-fit/test")
    for name, values in zip(("train", "base_select", "fusion_fit", "test"), partitions):
        if set(_labels(dataset, values).tolist()) != set(range(N_CLASSES)):
            raise ValueError(f"{name} does not contain all seven classes")


def _binary_weights(target: np.ndarray, classes: int) -> torch.Tensor:
    counts = np.bincount(target, minlength=classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("Every specialist class must be present in training")
    return torch.as_tensor(np.clip(np.sqrt(target.size / (classes * counts)), 0.75, 2.5), dtype=torch.float32)


@torch.no_grad()
def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    model_parameters = dict(model.named_parameters())
    for name, ema_parameter in ema_model.named_parameters():
        ema_parameter.mul_(decay).add_(model_parameters[name], alpha=1.0 - decay)
    model_buffers = dict(model.named_buffers())
    for name, ema_buffer in ema_model.named_buffers():
        ema_buffer.copy_(model_buffers[name])


@torch.no_grad()
def _predict_v3(
    model: BAMCWTNetV3,
    dataset: BAMV2Dataset,
    *,
    batch_size: int,
    device: torch.device,
    num_workers: int,
) -> dict[str, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    collected: dict[str, list[np.ndarray]] = {
        "logits": [],
        "probabilities": [],
        "embedding": [],
        "reliability": [],
        "attention": [],
        "peak_logits": [],
        "slow_logits": [],
        "labels": [],
    }
    for low, mid, high, peak, slow, auxiliary, target in loader:
        output = model(
            low.to(device, non_blocking=True),
            mid.to(device, non_blocking=True),
            high.to(device, non_blocking=True),
            peak.to(device, non_blocking=True),
            slow.to(device, non_blocking=True),
            auxiliary.to(device, non_blocking=True),
        )
        collected["logits"].append(output["logits"].cpu().numpy())
        collected["probabilities"].append(torch.softmax(output["logits"], dim=1).cpu().numpy())
        for key in ("embedding", "reliability", "attention", "peak_logits", "slow_logits"):
            collected[key].append(output[key].cpu().numpy())
        collected["labels"].append(target.numpy())
    return {key: np.concatenate(values) for key, values in collected.items()}


def _train_v3(
    model: BAMCWTNetV3,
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
    cfg = config.bam_v3
    sampler = FullEpochRandomSampler(len(train_dataset), config.split.seed + 300)
    loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = model.to(device)
    ema_model = copy.deepcopy(model).to(device).eval()
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)
    class_weights = class_balanced_weights(
        train_labels,
        minimum=cfg.class_weight_min,
        maximum=cfg.class_weight_max,
    ).to(device)
    peak_target = (train_labels == 3).astype(np.int64)
    slow_target = np.where(train_labels == 5, 1, np.where(train_labels == 6, 2, 0)).astype(np.int64)
    peak_weights = _binary_weights(peak_target, 2).to(device)
    slow_weights = _binary_weights(slow_target, 3).to(device)
    focal = ClassBalancedFocalLoss(class_weights, cfg.focal_gamma)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    best_fallback = (-np.inf, -np.inf, 0, copy.deepcopy(ema_model.state_dict()))
    best_qualified: tuple[float, float, int, dict[str, torch.Tensor]] | None = None
    stale = 0
    started = time.monotonic()
    for epoch in range(1, cfg.epochs + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Hard timeout reached before BAM V3 epoch {epoch}")
        sampler.set_epoch(epoch)
        if epoch <= cfg.warmup_epochs:
            factor = epoch / max(cfg.warmup_epochs, 1)
        else:
            progress = (epoch - cfg.warmup_epochs) / max(cfg.epochs - cfg.warmup_epochs, 1)
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        learning_rate = cfg.learning_rate * factor
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        model.train()
        seen_positions: list[int] = []
        running_loss = 0.0
        train_prediction: list[np.ndarray] = []
        train_target: list[np.ndarray] = []
        for batch in loader:
            low, mid, high, peak, slow, auxiliary, target = batch
            values = [value.to(device, non_blocking=True) for value in (low, mid, high, peak, slow, auxiliary)]
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = model(*values)
            loss = focal(output["logits"], target)
            cwt_loss = sum(
                nn.functional.cross_entropy(output["cwt_logits"][:, index], target, weight=class_weights)
                for index in range(3)
            )
            peak_labels = (target == 3).long()
            slow_labels = torch.where(target == 5, 1, torch.where(target == 6, 2, 0)).long()
            loss = (
                loss
                + cfg.cwt_aux_loss_weight * cwt_loss
                + cfg.aux_expert_loss_weight
                * nn.functional.cross_entropy(output["aux_logits"], target, weight=class_weights)
                + cfg.peak_loss_weight
                * nn.functional.cross_entropy(output["peak_logits"], peak_labels, weight=peak_weights)
                + cfg.slow_loss_weight
                * nn.functional.cross_entropy(output["slow_logits"], slow_labels, weight=slow_weights)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            optimizer.step()
            _update_ema(ema_model, model, cfg.ema_decay)
            running_loss += float(loss.item()) * target.size(0)
            train_prediction.append(output["logits"].detach().argmax(dim=1).cpu().numpy())
            train_target.append(target.detach().cpu().numpy())
            seen_positions.extend(range(target.size(0)))
        if len(seen_positions) != len(train_dataset):
            raise AssertionError("V3 epoch did not visit the complete training set exactly once")

        validation = _predict_v3(
            ema_model,
            validation_dataset,
            batch_size=cfg.batch_size,
            device=device,
            num_workers=cfg.num_workers,
        )
        validation_prediction = validation["probabilities"].argmax(axis=1)
        validation_labels = validation["labels"]
        recalls = recall_score(
            validation_labels,
            validation_prediction,
            labels=np.arange(N_CLASSES),
            average=None,
            zero_division=0,
        )
        accuracy = accuracy_score(validation_labels, validation_prediction)
        macro = f1_score(
            validation_labels,
            validation_prediction,
            labels=np.arange(N_CLASSES),
            average="macro",
            zero_division=0,
        )
        rare = 2.0 * recalls[3] * recalls[6] / max(recalls[3] + recalls[6], 1e-12)
        train_y = np.concatenate(train_target)
        train_p = np.concatenate(train_prediction)
        _append(
            log_path,
            "epoch",
            epoch=epoch,
            learning_rate=learning_rate,
            train_loss=running_loss / len(train_dataset),
            train_accuracy=accuracy_score(train_y, train_p),
            train_macro_f1=f1_score(
                train_y, train_p, labels=np.arange(N_CLASSES), average="macro", zero_division=0
            ),
            validation_accuracy=accuracy,
            validation_macro_f1=macro,
            validation_balanced_accuracy=float(recalls.mean()),
            validation_rare_harmonic=float(rare),
            validation_recall={CLASS_NAMES[index]: float(recalls[index]) for index in range(N_CLASSES)},
            elapsed_seconds=time.monotonic() - started,
        )
        qualified = (
            accuracy >= cfg.qualification_accuracy
            and recalls[3] >= cfg.qualification_outlier_recall
            and recalls[6] >= cfg.qualification_drift_recall
        )
        improved = False
        if qualified:
            if best_qualified is None or macro > best_qualified[0] + 1e-4 or (
                abs(macro - best_qualified[0]) <= 1e-4 and rare > best_qualified[1]
            ):
                best_qualified = (float(macro), float(rare), epoch, copy.deepcopy(ema_model.state_dict()))
                improved = True
        elif best_qualified is None and (
            macro > best_fallback[0] + 1e-4
            or (abs(macro - best_fallback[0]) <= 1e-4 and rare > best_fallback[1])
        ):
            best_fallback = (float(macro), float(rare), epoch, copy.deepcopy(ema_model.state_dict()))
            improved = True
        stale = 0 if improved else stale + 1
        if epoch >= cfg.min_epochs and stale >= cfg.patience:
            break

    selected = best_qualified if best_qualified is not None else best_fallback
    ema_model.load_state_dict(selected[3])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": selected[3],
            "best_epoch": selected[2],
            "best_validation_macro_f1": selected[0],
            "best_validation_rare_harmonic": selected[1],
            "qualified_epoch_found": best_qualified is not None,
        },
        checkpoint_path,
    )
    return {
        "model": ema_model,
        "best_epoch": selected[2],
        "best_validation_macro_f1": selected[0],
        "best_validation_rare_harmonic": selected[1],
        "qualified_epoch_found": best_qualified is not None,
        "duration_seconds": time.monotonic() - started,
    }


def _fusion_inputs(
    stats_probability: np.ndarray,
    network: dict[str, np.ndarray],
    device: torch.device = torch.device("cpu"),
) -> FusionInputs:
    return FusionInputs(
        stats_logits=torch.as_tensor(probability_to_logits(stats_probability), device=device),
        network_logits=torch.as_tensor(network["logits"], dtype=torch.float32, device=device),
        peak_logits=torch.as_tensor(network["peak_logits"], dtype=torch.float32, device=device),
        slow_logits=torch.as_tensor(network["slow_logits"], dtype=torch.float32, device=device),
        attention=torch.as_tensor(network["attention"], dtype=torch.float32, device=device),
    )


def _fit_reliability_fusion(
    stats_probability: np.ndarray,
    network: dict[str, np.ndarray],
    labels: np.ndarray,
    config: RunConfig,
    *,
    log_path: Path,
) -> tuple[ReliabilityResidualFusion, list[dict[str, float]]]:
    _seed_everything(config.split.seed + 600)
    model = ReliabilityResidualFusion().cpu()
    inputs = _fusion_inputs(stats_probability, network)
    target = torch.as_tensor(labels, dtype=torch.long)
    counts = np.bincount(labels, minlength=N_CLASSES).astype(np.float32)
    class_weights = torch.as_tensor(labels.size / (N_CLASSES * counts), dtype=torch.float32)
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=0.5,
        max_iter=config.bam_v3.fusion_max_iterations,
        tolerance_grad=1e-8,
        tolerance_change=1e-10,
        history_size=50,
        line_search_fn="strong_wolfe",
    )
    history: list[dict[str, float]] = []
    closure_calls = 0

    def closure() -> torch.Tensor:
        nonlocal closure_calls
        optimizer.zero_grad(set_to_none=True)
        output = model(inputs)
        cross_entropy = nn.functional.cross_entropy(output["logits"], target, weight=class_weights)
        regularization = sum(parameter.square().sum() for parameter in model.parameters())
        loss = cross_entropy + config.bam_v3.fusion_l2 * regularization
        loss.backward()
        closure_calls += 1
        with torch.no_grad():
            prediction = output["logits"].argmax(dim=1).numpy()
            row = {
                "iteration": float(closure_calls),
                "loss": float(loss.item()),
                "accuracy": float(accuracy_score(labels, prediction)),
                "macro_f1": float(
                    f1_score(labels, prediction, labels=np.arange(N_CLASSES), average="macro", zero_division=0)
                ),
            }
            history.append(row)
        return loss

    optimizer.step(closure)
    for row in history:
        _append(log_path, "iteration", **row)
    return model.eval(), history


@torch.no_grad()
def _predict_fusion(
    model: ReliabilityResidualFusion,
    stats_probability: np.ndarray,
    network: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    output = model(_fusion_inputs(stats_probability, network))
    probability = torch.softmax(output["logits"], dim=1).numpy()
    return probability, output["gates"].numpy(), output["correction"].numpy()


def _plot_fusion_history(history: list[dict[str, float]], path: Path) -> None:
    if not history:
        return
    frame = pd.DataFrame(history)
    frame.to_csv(path.with_suffix(".csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].plot(frame["iteration"], frame["loss"])
    axes[0].set(title="Fusion objective", xlabel="L-BFGS closure", ylabel="Loss")
    axes[1].plot(frame["iteration"], frame["accuracy"], label="accuracy")
    axes[1].plot(frame["iteration"], frame["macro_f1"], label="macro-F1")
    axes[1].set(title="Fusion-fit metrics", xlabel="L-BFGS closure", ylabel="Score")
    axes[1].legend()
    for axis in axes:
        axis.grid(True, linestyle="--", alpha=0.3)
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _expected_calibration_error(
    labels: np.ndarray,
    probability: np.ndarray,
    bins: int = 15,
) -> tuple[float, pd.DataFrame]:
    confidence = probability.max(axis=1)
    correct = (probability.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, float]] = []
    ece = 0.0
    for index in range(bins):
        selected = (confidence > edges[index]) & (confidence <= edges[index + 1])
        if index == 0:
            selected |= confidence == 0.0
        count = int(selected.sum())
        if count == 0:
            rows.append(
                {"bin": index, "count": 0, "mean_confidence": np.nan, "accuracy": np.nan}
            )
            continue
        mean_confidence = float(confidence[selected].mean())
        bin_accuracy = float(correct[selected].mean())
        ece += count / labels.size * abs(mean_confidence - bin_accuracy)
        rows.append(
            {
                "bin": index,
                "count": count,
                "mean_confidence": mean_confidence,
                "accuracy": bin_accuracy,
            }
        )
    return float(ece), pd.DataFrame(rows)


def _save_calibration_outputs(
    labels: np.ndarray,
    probabilities: dict[str, np.ndarray],
    output_dir: Path,
    figure_path: Path,
) -> None:
    metric_rows: list[dict[str, object]] = []
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1, label="perfect")
    for name, probability in probabilities.items():
        ece, curve = _expected_calibration_error(labels, probability)
        one_hot = np.eye(N_CLASSES)[labels]
        metric_rows.append(
            {
                "model": name,
                "negative_log_likelihood": log_loss(labels, probability, labels=np.arange(N_CLASSES)),
                "brier_score": float(np.mean(np.sum((probability - one_hot) ** 2, axis=1))),
                "ece_15_bins": ece,
            }
        )
        visible = curve[curve["count"] > 0]
        ax.plot(visible["mean_confidence"], visible["accuracy"], marker="o", label=name)
    pd.DataFrame(metric_rows).to_csv(output_dir / "calibration_metrics.csv", index=False)
    ax.set(xlabel="Mean confidence", ylabel="Empirical accuracy", title="Reliability diagram")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _dataset_bundle(
    dataset: SignalDataset,
    indices: np.ndarray,
    *,
    low_cache: FineLowCWTCache,
    three_cache: ThreeChannelCWTCache,
    peak_cache: PeakMapCache,
    slow_cache: SlowMapCache,
    stat_matrix: np.ndarray,
    stat_transformer: BaselineFeatureTransformer,
    aux_scaler: NamedRobustScaler | None,
    progress,
) -> tuple[np.ndarray, np.ndarray, BAMV2Dataset | None]:
    stats = stat_transformer.transform(stat_matrix[indices], indices, dataset)
    cwt = extract_cwt_amplitude_features(dataset, indices, low_cache, three_cache, progress)
    aux_raw = np.concatenate((cwt, stats), axis=1)
    if aux_scaler is None:
        return stats, aux_raw, None
    auxiliary = aux_scaler.transform(aux_raw)
    return (
        stats,
        auxiliary,
        BAMV2Dataset(dataset, indices, low_cache, three_cache, peak_cache, slow_cache, auxiliary),
    )


def run_bam_v3_fusion(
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
    _append(
        heartbeat,
        "run_started",
        device=str(device),
        version="bam_cwtnet_v3_reliability_fusion_locked_v1",
    )

    official = config.expected_hours == 744 and config.expected_sensors == 38
    locked_targets = np.asarray(
        (
            (8147, 1782, 1046, 323, 1792, 3450, 408),
            (2708, 579, 361, 100, 614, 1161, 139),
            (2720, 581, 368, 104, 590, 1167, 132),
        ),
        dtype=np.int64,
    ) if official else None
    split = proportional_hour_split(
        dataset.records,
        train_fraction=config.split.train_fraction,
        validation_fraction=config.split.validation_fraction,
        test_fraction=config.split.test_fraction,
        seed=config.split.seed,
        search_iterations=config.bam_v3.split_search_iterations,
        balance_sensor_classes=True,
        target_class_counts=locked_targets,
    )
    base_hours = 75 if split.validation_hours.size == 149 else max(1, int(round(split.validation_hours.size / 2)))
    validation = validation_hour_subsplit(
        split.validation_indices,
        dataset.records,
        base_hours=base_hours,
        seed=config.bam_v3.validation_split_seed,
        search_iterations=config.bam_v3.validation_split_search_iterations,
        balance_sensor_classes=True,
        target_base_counts=np.asarray((1364, 290, 181, 48, 311, 585, 71)) if official else None,
        hour_order=split.validation_hours,
    )
    _validate_four_way_split(dataset, split, validation)
    if official:
        actual_hours = (
            split.train_hours.size,
            validation.base_select_hours.size,
            validation.fusion_fit_hours.size,
            split.test_hours.size,
        )
        if actual_hours != (446, 75, 74, 149):
            raise AssertionError(f"Unexpected official V3 split hours: {actual_hours}")
        expected_counts = {
            "train": [8147, 1782, 1046, 323, 1792, 3450, 408],
            "base_select": [1364, 290, 181, 48, 311, 585, 71],
            "fusion_fit": [1344, 289, 180, 52, 303, 576, 68],
            "test": [2720, 581, 368, 104, 590, 1167, 132],
        }
        actual_counts = {
            "train": np.bincount(_labels(dataset, split.train_indices), minlength=N_CLASSES).tolist(),
            "base_select": np.bincount(
                _labels(dataset, validation.base_select_indices), minlength=N_CLASSES
            ).tolist(),
            "fusion_fit": np.bincount(
                _labels(dataset, validation.fusion_fit_indices), minlength=N_CLASSES
            ).tolist(),
            "test": np.bincount(_labels(dataset, split.test_indices), minlength=N_CLASSES).tolist(),
        }
        if actual_counts != expected_counts:
            raise AssertionError(f"Locked official class counts differ: {actual_counts}")
    _write_locked_split(dataset, split, validation, output_dir / "split_assignments.csv")
    (output_dir / "config_snapshot.json").write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    train_labels = _labels(dataset, split.train_indices)
    base_labels = _labels(dataset, validation.base_select_indices)
    fusion_labels = _labels(dataset, validation.fusion_fit_indices)
    _append(
        heartbeat,
        "split_locked",
        train_hours=int(split.train_hours.size),
        base_select_hours=int(validation.base_select_hours.size),
        fusion_fit_hours=int(validation.fusion_fit_hours.size),
        test_hours=int(split.test_hours.size),
        train_class_counts=np.bincount(train_labels, minlength=N_CLASSES).tolist(),
        base_select_class_counts=np.bincount(base_labels, minlength=N_CLASSES).tolist(),
        fusion_fit_class_counts=np.bincount(fusion_labels, minlength=N_CLASSES).tolist(),
    )

    def progress(stage: str):
        return lambda done, total: _append(
            heartbeat, "cache_progress", stage=stage, done=int(done), total=int(total)
        )

    three_cache = ThreeChannelCWTCache(cache_root, config.cwt_three_channel)
    low_cache = FineLowCWTCache(cache_root, config.bam_v2, config.cwt_three_channel.wavelet)
    peak_cache = PeakMapCache(cache_root, config.bam_v2.peak_segments)
    stat_matrix = _stat_matrix(dataset, cache_root, heartbeat)
    stat_transformer = BaselineFeatureTransformer.fit(
        stat_matrix[split.train_indices], split.train_indices, dataset
    )
    joblib.dump(stat_transformer, models / "stat_transformer.joblib")
    slow_baseline = SlowBaseline.fit(dataset, split.train_indices)
    (models / "slow_baseline.json").write_text(
        json.dumps(slow_baseline.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    slow_cache = SlowMapCache(cache_root, config.bam_v2.slow_length, slow_baseline)

    train_stats = stat_transformer.transform(stat_matrix[split.train_indices], split.train_indices, dataset)
    base_stats = stat_transformer.transform(
        stat_matrix[validation.base_select_indices], validation.base_select_indices, dataset
    )
    fusion_stats = stat_transformer.transform(
        stat_matrix[validation.fusion_fit_indices], validation.fusion_fit_indices, dataset
    )
    train_cwt = extract_cwt_amplitude_features(
        dataset, split.train_indices, low_cache, three_cache, progress("train_cwt")
    )
    base_cwt = extract_cwt_amplitude_features(
        dataset, validation.base_select_indices, low_cache, three_cache, progress("base_select_cwt")
    )
    fusion_cwt = extract_cwt_amplitude_features(
        dataset, validation.fusion_fit_indices, low_cache, three_cache, progress("fusion_fit_cwt")
    )
    train_aux_raw = np.concatenate((train_cwt, train_stats), axis=1)
    base_aux_raw = np.concatenate((base_cwt, base_stats), axis=1)
    fusion_aux_raw = np.concatenate((fusion_cwt, fusion_stats), axis=1)
    aux_scaler = NamedRobustScaler.fit(train_aux_raw, V2_AUX_FEATURE_NAMES)
    (models / "bam_v3_aux_scaler.json").write_text(
        json.dumps(aux_scaler.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    train_aux = aux_scaler.transform(train_aux_raw)
    base_aux = aux_scaler.transform(base_aux_raw)
    fusion_aux = aux_scaler.transform(fusion_aux_raw)
    train_dataset = BAMV2Dataset(
        dataset, split.train_indices, low_cache, three_cache, peak_cache, slow_cache, train_aux
    )
    base_dataset = BAMV2Dataset(
        dataset,
        validation.base_select_indices,
        low_cache,
        three_cache,
        peak_cache,
        slow_cache,
        base_aux,
    )
    fusion_dataset = BAMV2Dataset(
        dataset,
        validation.fusion_fit_indices,
        low_cache,
        three_cache,
        peak_cache,
        slow_cache,
        fusion_aux,
    )

    _seed_everything(config.split.seed + 20)
    v2_log = logs / "bam_v2_metrics.jsonl"
    v2_log.write_text("", encoding="utf-8")
    v2_training = _train_v2(
        BAMCWTNetV2(len(V2_AUX_FEATURE_NAMES), config.bam_v2),
        train_dataset,
        base_dataset,
        train_labels,
        config,
        device=device,
        log_path=v2_log,
        checkpoint_path=models / "bam_v2_retrained.pt",
        deadline=deadline,
    )
    v2_model = v2_training.pop("model")
    _plot_neural_history(v2_log, figures / "training_bam_v2_retrained.png", "BAM-CWTNet V2 retrained")
    _append(heartbeat, "bam_v2_training_completed", **v2_training)

    _seed_everything(config.split.seed + 30)
    v3_log = logs / "bam_v3_metrics.jsonl"
    v3_log.write_text("", encoding="utf-8")
    v3_training = _train_v3(
        BAMCWTNetV3(len(V2_AUX_FEATURE_NAMES), config.bam_v2, config.bam_v3),
        train_dataset,
        base_dataset,
        train_labels,
        config,
        device=device,
        log_path=v3_log,
        checkpoint_path=models / "bam_v3_network.pt",
        deadline=deadline,
    )
    v3_model = v3_training.pop("model")
    _plot_neural_history(v3_log, figures / "training_bam_v3_network.png", "BAM-CWTNet V3")
    _append(heartbeat, "bam_v3_training_completed", **v3_training)

    stats_model = fit_xgb(
        train_stats,
        train_labels,
        config.xgb,
        use_gpu=device.type == "cuda",
        weighted=True,
        seed=config.split.seed + 40,
        validation_features=base_stats,
        validation_labels=base_labels,
    )
    save_xgb(stats_model, models / "stats_xgb.json")
    _save_xgb_history(
        stats_model,
        logs / "stats_xgb_history.csv",
        figures / "training_stats_xgb.png",
        "Statistics XGBoost",
    )
    fusion_network = _predict_v3(
        v3_model,
        fusion_dataset,
        batch_size=config.bam_v3.batch_size,
        device=device,
        num_workers=config.bam_v3.num_workers,
    )
    if not np.array_equal(fusion_network["labels"], fusion_labels):
        raise AssertionError("Fusion-fit network labels are misaligned")
    fusion_stats_probability = stats_model.predict_proba(fusion_stats)
    fusion_log = logs / "reliability_fusion_metrics.jsonl"
    fusion_log.write_text("", encoding="utf-8")
    fusion_model, fusion_history = _fit_reliability_fusion(
        fusion_stats_probability,
        fusion_network,
        fusion_labels,
        config,
        log_path=fusion_log,
    )
    torch.save(
        {"state_dict": fusion_model.state_dict(), "fusion_fit_indices": validation.fusion_fit_indices},
        models / "reliability_fusion.pt",
    )
    _plot_fusion_history(fusion_history, figures / "training_reliability_fusion.png")
    _append(
        heartbeat,
        "model_selection_completed",
        bam_v2_best_epoch=v2_training["best_epoch"],
        bam_v3_best_epoch=v3_training["best_epoch"],
        stats_best_tree=int(getattr(stats_model, "best_iteration", config.xgb.n_estimators - 1)) + 1,
        fusion_iterations=len(fusion_history),
    )

    if time.monotonic() >= deadline:
        raise TimeoutError("Hard timeout reached before locked test phase")
    _append(heartbeat, "locked_test_started")
    test_labels = _labels(dataset, split.test_indices)
    test_stats, test_aux_raw, _ = _dataset_bundle(
        dataset,
        split.test_indices,
        low_cache=low_cache,
        three_cache=three_cache,
        peak_cache=peak_cache,
        slow_cache=slow_cache,
        stat_matrix=stat_matrix,
        stat_transformer=stat_transformer,
        aux_scaler=None,
        progress=progress("test_cwt"),
    )
    test_aux = aux_scaler.transform(test_aux_raw)
    test_dataset = BAMV2Dataset(
        dataset, split.test_indices, low_cache, three_cache, peak_cache, slow_cache, test_aux
    )
    v2_probability, _, _, v2_labels = _predict_v2(
        v2_model,
        test_dataset,
        batch_size=config.bam_v2.batch_size,
        device=device,
        num_workers=config.bam_v2.num_workers,
    )
    v3_test = _predict_v3(
        v3_model,
        test_dataset,
        batch_size=config.bam_v3.batch_size,
        device=device,
        num_workers=config.bam_v3.num_workers,
    )
    if not np.array_equal(test_labels, v2_labels) or not np.array_equal(test_labels, v3_test["labels"]):
        raise AssertionError("Locked test predictions are misaligned")
    stats_probability = stats_model.predict_proba(test_stats)
    fixed_probability = 0.5 * stats_probability + 0.5 * v3_test["probabilities"]
    fixed_probability /= fixed_probability.sum(axis=1, keepdims=True)
    final_probability, final_gates, final_correction = _predict_fusion(
        fusion_model, stats_probability, v3_test
    )
    probabilities = {
        "bam_v2_retrained": v2_probability,
        "stats_xgb": stats_probability,
        "bam_v3_network": v3_test["probabilities"],
        "fixed_mean_fusion": fixed_probability,
        "bam_v3_reliability_fusion": final_probability,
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
    for index, expert in enumerate(EXPERT_NAMES):
        prediction_frame[f"bam_v3_reliability_{expert}"] = v3_test["reliability"][:, index]
    for index, class_name in enumerate(CLASS_NAMES):
        prediction_frame[f"fusion_gate_{class_name}"] = final_gates[:, index]
        prediction_frame[f"specialist_correction_{class_name}"] = final_correction[:, index]
    pd.DataFrame(prediction_frame).to_csv(output_dir / "predictions.csv", index=False)

    attention_rows = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        values = v3_test["attention"][:, class_index, :].mean(axis=0)
        attention_rows.append(
            {"class_query": class_name, **{expert: float(values[i]) for i, expert in enumerate(EXPERT_NAMES)}}
        )
    pd.DataFrame(attention_rows).to_csv(output_dir / "class_branch_attention.csv", index=False)
    with torch.no_grad():
        fusion_parameters = fusion_model(_fusion_inputs(stats_probability, v3_test))
    gate_rows = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        gate_rows.append(
            {
                "class": class_name,
                "mean_gate": float(final_gates[:, class_index].mean()),
                "stats_temperature": float(fusion_parameters["stats_temperature"].item()),
                "bam_v3_temperature": float(fusion_parameters["network_temperature"].item()),
                "specialist_strength": float(
                    fusion_model.specialist_strength[
                        {3: 0, 5: 1, 6: 2}.get(class_index, 0)
                    ].item()
                )
                if class_index in (3, 5, 6)
                else 0.0,
            }
        )
    pd.DataFrame(gate_rows).to_csv(output_dir / "fusion_gate_summary.csv", index=False)
    _save_calibration_outputs(test_labels, probabilities, output_dir, figures / "reliability_diagram.png")

    test_hours = np.asarray([dataset.records[int(index)].hour_index for index in split.test_indices])
    bootstrap_rows = []
    for name, baseline, candidate, offset in (
        ("bam_v3_minus_bam_v2", "bam_v2_retrained", "bam_v3_network", 0),
        ("reliability_fusion_minus_stats", "stats_xgb", "bam_v3_reliability_fusion", 1),
        ("reliability_fusion_minus_fixed_mean", "fixed_mean_fusion", "bam_v3_reliability_fusion", 2),
    ):
        result = _paired_bootstrap(
            test_labels,
            probabilities[baseline].argmax(axis=1),
            probabilities[candidate].argmax(axis=1),
            test_hours,
            iterations=config.bam_v3.bootstrap_iterations,
            seed=config.split.seed + 700 + offset,
        )
        bootstrap_rows.append(
            {"comparison": name, "baseline": baseline, "candidate": candidate, **result}
        )
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap.to_csv(output_dir / "bootstrap_comparison.csv", index=False)

    v2_metrics = metric_map["bam_v2_retrained"]
    stats_metrics = metric_map["stats_xgb"]
    v3_metrics = metric_map["bam_v3_network"]
    final_metrics = metric_map["bam_v3_reliability_fusion"]
    final_recalls = np.asarray(
        [final_metrics["per_class"][name]["recall"] for name in CLASS_NAMES], dtype=np.float64  # type: ignore[index]
    )
    stats_recalls = np.asarray(
        [stats_metrics["per_class"][name]["recall"] for name in CLASS_NAMES], dtype=np.float64  # type: ignore[index]
    )
    bootstrap_ci = float(
        bootstrap.loc[bootstrap["comparison"] == "reliability_fusion_minus_stats", "macro_f1_ci_low"].iloc[0]
    )
    success = {
        "final_accuracy_at_least_0p98": bool(float(final_metrics["accuracy"]) >= 0.98),
        "final_macro_f1_at_least_0p95": bool(float(final_metrics["macro_f1"]) >= 0.95),
        "final_outlier_recall_at_least_0p80": bool(final_recalls[3] >= 0.80),
        "final_drift_recall_at_least_0p88": bool(final_recalls[6] >= 0.88),
        "final_accuracy_not_lower_than_stats": bool(
            float(final_metrics["accuracy"]) >= float(stats_metrics["accuracy"])
        ),
        "final_macro_f1_not_lower_than_stats": bool(
            float(final_metrics["macro_f1"]) >= float(stats_metrics["macro_f1"])
        ),
        "fusion_macro_f1_bootstrap_ci_low_above_zero": bool(bootstrap_ci > 0.0),
        "bam_v3_macro_f1_gain_at_least_0p01": bool(
            float(v3_metrics["macro_f1"]) - float(v2_metrics["macro_f1"]) >= 0.01
        ),
        "no_class_recall_drop_over_0p02_vs_stats": bool(np.all(final_recalls >= stats_recalls - 0.02)),
    }
    summary: dict[str, object] = {
        "material_passport": {
            "origin_skill": "academic-research-suite/experiment-agent",
            "origin_mode": "run",
            "origin_date": "2026-08-26",
            "verification_status": "ANALYZED",
            "version_label": "bam_cwtnet_v3_reliability_fusion_locked_v1",
        },
        "status": "completed",
        "device": str(device),
        "split": {
            "seed": config.split.seed,
            "search_iterations": config.bam_v3.split_search_iterations,
            "train_hours": int(split.train_hours.size),
            "base_select_hours": int(validation.base_select_hours.size),
            "fusion_fit_hours": int(validation.fusion_fit_hours.size),
            "test_hours": int(split.test_hours.size),
            "train_samples": int(split.train_indices.size),
            "base_select_samples": int(validation.base_select_indices.size),
            "fusion_fit_samples": int(validation.fusion_fit_indices.size),
            "test_samples": int(split.test_indices.size),
        },
        "selection": {
            "bam_v2_best_epoch": v2_training["best_epoch"],
            "bam_v3_best_epoch": v3_training["best_epoch"],
            "bam_v3_qualified_epoch_found": v3_training["qualified_epoch_found"],
            "stats_xgb_best_tree": int(getattr(stats_model, "best_iteration", config.xgb.n_estimators - 1)) + 1,
            "fusion_lbfgs_closures": len(fusion_history),
        },
        "models": metric_map,
        "success_criteria": success,
        "all_success_criteria_met": all(success.values()),
        "best_by_accuracy": max(MODEL_NAMES, key=lambda name: float(metric_map[name]["accuracy"])),
        "best_by_macro_f1": max(MODEL_NAMES, key=lambda name: float(metric_map[name]["macro_f1"])),
        "duration_seconds": time.monotonic() - started,
        "note": "Locked single holdout; no component ablation and no test-set tuning.",
    }
    write_metrics(summary, output_dir / "metrics_summary.json")

    table = ["| Model | Accuracy | Macro-F1 | Balanced accuracy |", "|---|---:|---:|---:|"]
    for row in comparison.itertuples(index=False):
        table.append(
            f"| {row.model} | {row.accuracy:.4f} | {row.macro_f1:.4f} | {row.balanced_accuracy:.4f} |"
        )
    report = f"""## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-08-26
- Verification Status: ANALYZED
- Version Label: bam_cwtnet_v3_reliability_fusion_locked_v1

## Experiment Result

- **Status**: completed
- **Device**: {device}
- **Locked split**: train/base_select/fusion_fit/test = {split.train_hours.size}/{validation.base_select_hours.size}/{validation.fusion_fit_hours.size}/{split.test_hours.size} hours
- **Fusion policy**: probability/logit reliability fusion only; no sensor identifier and no 128-dimensional embedding input
- **No component ablation experiments were run.**

### Model comparison

{chr(10).join(table)}

### Success criteria

```json
{json.dumps(success, ensure_ascii=False, indent=2)}
```

The locked test partition was loaded only after BAM V2, BAM V3, XGBoost, temperature,
class gates, and specialist correction parameters were frozen. If any success criterion
is false, the measured best model is retained and this test set must not be used for
further tuning.
"""
    (output_dir / "EXPERIMENT_RESULT.md").write_text(report, encoding="utf-8")
    _append(heartbeat, "run_completed", duration_seconds=summary["duration_seconds"])
    return summary
