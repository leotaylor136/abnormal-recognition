from __future__ import annotations

import copy
import json
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight
from torch import nn
from torch.utils.data import DataLoader, Dataset
from xgboost import XGBClassifier

from .bam_v2_models import PeakMapCache
from .config import RunConfig, XGBConfig
from .constants import CLASS_NAMES, N_CLASSES
from .data import SignalDataset
from .features import BaselineFeatureTransformer, CWTCache, CWTScaler, compute_stat_matrix
from .metrics import classification_metrics, grouped_bootstrap_delta, save_confusion_matrix, write_metrics
from .models import CWTMapDataset, fit_xgb, save_xgb
from .single_stack_models import (
    STACKING_FEATURE_NAMES,
    DualResolution1DCNN,
    DualResolutionTemporalDataset,
    FrequencyPreservingCWT2DCNN,
    TemporalGlobalScaler,
    TemporalRawCache,
    apply_temperature,
    fit_temperature,
    stacking_features,
)
from .splits import HoldoutSplit, ValidationSubsplit, proportional_hour_split, validation_hour_subsplit
from .training import select_device


MODEL_NAMES = (
    "stats_xgb",
    "temporal_1dcnn",
    "single_cwt_2dcnn",
    "fixed_probability_mean",
    "oof_xgb_stacking",
)


class _StallWatchdog:
    """Record a non-destructive advisory when experiment logs stop advancing."""

    def __init__(self, path: Path, stall_minutes: float) -> None:
        self.path = path
        self.threshold_seconds = float(stall_minutes) * 60.0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="single-stack-stall-watchdog", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=2.0)

    def _run(self) -> None:
        alerted_for_time: float | None = None
        while not self.stop_event.wait(min(60.0, max(1.0, self.threshold_seconds / 4.0))):
            try:
                rows = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
                non_stall = [row for row in rows if row.get("event") != "stall_suspected"]
                if not non_stall:
                    continue
                last_time = float(non_stall[-1]["time"])
                if time.time() - last_time >= self.threshold_seconds and alerted_for_time != last_time:
                    _append(
                        self.path,
                        "stall_suspected",
                        inactive_seconds=float(time.time() - last_time),
                        action="advisory_only_no_restart",
                    )
                    alerted_for_time = last_time
                elif time.time() - last_time < self.threshold_seconds:
                    alerted_for_time = None
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue


def _append(path: Path, event: str, **values: object) -> None:
    row = {"event": event, "time": time.time(), **values}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _labels(dataset: SignalDataset, indices: np.ndarray) -> np.ndarray:
    return np.asarray([dataset.records[int(index)].label for index in indices], dtype=np.int64)


def _hours(dataset: SignalDataset, indices: np.ndarray) -> np.ndarray:
    return np.asarray([dataset.records[int(index)].hour_index for index in indices], dtype=np.int64)


def _check_deadline(deadline: float, stage: str) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError(f"Hard timeout reached during {stage}")


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sqrt_class_weights(labels: np.ndarray, config: RunConfig, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=N_CLASSES).astype(np.float64)
    weights = np.sqrt(labels.size / np.maximum(N_CLASSES * counts, 1.0))
    weights = np.clip(
        weights,
        config.single_stacking.class_weight_min,
        config.single_stacking.class_weight_max,
    )
    return torch.as_tensor(weights, dtype=torch.float32, device=device)


@torch.no_grad()
def _predict(
    model: nn.Module,
    dataset: Dataset,
    *,
    batch_size: int,
    device: torch.device,
    num_workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    probabilities: list[np.ndarray] = []
    embeddings: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for batch in loader:
        *inputs, target = batch
        logits, embedding = model(*(value.to(device, non_blocking=True) for value in inputs))
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
        embeddings.append(embedding.cpu().numpy())
        labels.append(target.numpy())
    return np.concatenate(probabilities), np.concatenate(embeddings), np.concatenate(labels)


def _train_classifier(
    model: nn.Module,
    train_dataset: Dataset,
    train_labels: np.ndarray,
    config: RunConfig,
    *,
    device: torch.device,
    log_path: Path,
    checkpoint_path: Path | None,
    seed: int,
    validation_dataset: Dataset | None = None,
    fixed_epochs: int | None = None,
    deadline: float,
) -> dict[str, object]:
    _seed_everything(seed)
    cfg = config.single_stacking
    model = model.to(device)
    loader_generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )
    criterion = nn.CrossEntropyLoss(weight=_sqrt_class_weights(train_labels, config, device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    total_epochs = int(fixed_epochs or cfg.epochs)
    best_state = copy.deepcopy(model.state_dict())
    best_score = -np.inf
    best_epoch = 0
    stale = 0
    started = time.monotonic()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")
    for epoch in range(1, total_epochs + 1):
        _check_deadline(deadline, f"neural training epoch {epoch}")
        model.train()
        loss_sum = 0.0
        seen = 0
        for batch in loader:
            *inputs, target = batch
            inputs = [value.to(device, non_blocking=True) for value in inputs]
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(*inputs)
            loss = criterion(logits, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            optimizer.step()
            loss_sum += float(loss.item()) * target.size(0)
            seen += int(target.size(0))
        if seen != len(train_dataset):
            raise AssertionError(f"Epoch visited {seen} samples, expected {len(train_dataset)}")
        row: dict[str, object] = {
            "event": "epoch",
            "epoch": epoch,
            "train_loss": loss_sum / max(seen, 1),
            "samples_seen": seen,
            "elapsed_seconds": time.monotonic() - started,
        }
        if validation_dataset is not None:
            validation_probability, _, validation_labels = _predict(
                model,
                validation_dataset,
                batch_size=cfg.batch_size,
                device=device,
                num_workers=cfg.num_workers,
            )
            score = f1_score(
                validation_labels,
                validation_probability.argmax(axis=1),
                labels=np.arange(N_CLASSES),
                average="macro",
                zero_division=0,
            )
            row["validation_macro_f1"] = float(score)
            if score > best_score + 1e-6:
                best_score = float(score)
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
        else:
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        _append(log_path, **row)
        if validation_dataset is not None and epoch >= cfg.min_epochs and stale >= cfg.patience:
            break
    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": best_state,
                "best_epoch": int(best_epoch),
                "best_macro_f1": float(best_score),
                "train_indices": np.asarray(getattr(train_dataset, "indices"), dtype=np.int64),
            },
            checkpoint_path,
        )
    return {
        "model": model,
        "best_epoch": int(best_epoch),
        "best_macro_f1": float(best_score),
        "duration_seconds": time.monotonic() - started,
    }


def _fit_cwt_scaler(
    dataset: SignalDataset,
    indices: np.ndarray,
    cache: CWTCache,
    config: RunConfig,
    *,
    seed: int,
) -> CWTScaler:
    rng = np.random.default_rng(seed)
    limit = config.single_stacking.scaler_sample_size
    selected = indices if indices.size <= limit else np.sort(rng.choice(indices, limit, replace=False))
    maps = [cache.get(dataset, int(index)) for index in selected]
    return CWTScaler.fit(maps, config.cwt.quantile_low, config.cwt.quantile_high, seed=seed)


def _load_stat_matrix(dataset: SignalDataset, cache_root: Path, heartbeat: Path) -> np.ndarray:
    path = cache_root / f"stat-features-v1-{len(dataset.records)}.npy"
    if path.exists():
        matrix = np.load(path, allow_pickle=False).astype(np.float32)
        if matrix.shape[0] == len(dataset.records):
            return matrix
    _append(heartbeat, "stat_features_started", samples=len(dataset.records))
    matrix = compute_stat_matrix(dataset, np.arange(len(dataset.records), dtype=np.int64))
    np.save(path, matrix.astype(np.float32))
    _append(heartbeat, "stat_features_completed", samples=len(dataset.records))
    return matrix


def _fixed_xgb_config(config: XGBConfig, n_estimators: int) -> XGBConfig:
    return replace(config, n_estimators=max(1, int(n_estimators)))


def _best_tree(model: XGBClassifier, fallback: int) -> int:
    return int(getattr(model, "best_iteration", fallback - 1)) + 1


def _fit_stacking_xgb(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    config: RunConfig,
    *,
    use_gpu: bool,
) -> XGBClassifier:
    cfg = config.single_stacking
    model = XGBClassifier(
        objective="multi:softprob",
        num_class=N_CLASSES,
        eval_metric="mlogloss",
        tree_method="hist",
        device="cuda" if use_gpu else "cpu",
        random_state=config.split.seed + 900,
        n_jobs=-1,
        n_estimators=cfg.stacking_n_estimators,
        max_depth=cfg.stacking_max_depth,
        learning_rate=cfg.stacking_learning_rate,
        subsample=cfg.stacking_subsample,
        colsample_bytree=cfg.stacking_colsample_bytree,
        reg_alpha=cfg.stacking_reg_alpha,
        reg_lambda=cfg.stacking_reg_lambda,
        min_child_weight=1.0,
        early_stopping_rounds=cfg.stacking_early_stopping_rounds,
    )
    model.fit(
        train_features,
        train_labels,
        sample_weight=compute_sample_weight("balanced", train_labels),
        eval_set=[(train_features, train_labels), (validation_features, validation_labels)],
        verbose=False,
    )
    return model


def _save_split(
    dataset: SignalDataset,
    split: HoldoutSplit,
    validation: ValidationSubsplit,
    path: Path,
) -> None:
    train = set(split.train_indices.tolist())
    base = set(validation.base_select_indices.tolist())
    fusion = set(validation.fusion_fit_indices.tolist())
    rows = []
    for record in dataset.records:
        if record.index in train:
            partition, role = "train", "oof_source"
        elif record.index in base:
            partition, role = "validation", "base_select"
        elif record.index in fusion:
            partition, role = "validation", "fusion_select"
        else:
            partition, role = "test", "locked_test"
        rows.append(
            {
                "index": record.index,
                "hour_index": record.hour_index,
                "day_index": record.day_index,
                "sensor_id": record.sensor_id,
                "direction": record.direction,
                "label": record.label,
                "partition": partition,
                "validation_role": role,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def _validate_split(dataset: SignalDataset, split: HoldoutSplit, validation: ValidationSubsplit) -> None:
    partitions = (
        split.train_indices,
        validation.base_select_indices,
        validation.fusion_fit_indices,
        split.test_indices,
    )
    for left in range(len(partitions)):
        if np.any(np.bincount(_labels(dataset, partitions[left]), minlength=N_CLASSES) == 0):
            raise AssertionError("Every partition must contain all seven classes")
        for right in range(left + 1, len(partitions)):
            if set(partitions[left].tolist()) & set(partitions[right].tolist()):
                raise AssertionError("Sample leakage among locked partitions")
            if set(_hours(dataset, partitions[left]).tolist()) & set(_hours(dataset, partitions[right]).tolist()):
                raise AssertionError("Hour leakage among locked partitions")


def _plot_neural_history(path: Path, output: Path, title: str) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return
    frame = pd.DataFrame(rows)
    fig, left = plt.subplots(figsize=(8, 4.5))
    left.plot(frame["epoch"], frame["train_loss"], label="train loss", color="#1f77b4")
    left.set(xlabel="Epoch", ylabel="Loss", title=title)
    if "validation_macro_f1" in frame:
        right = left.twinx()
        right.plot(frame["epoch"], frame["validation_macro_f1"], label="validation macro-F1", color="#d62728")
        right.set_ylabel("Macro-F1")
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _save_xgb_history(model: XGBClassifier, csv_path: Path, figure_path: Path, title: str) -> None:
    result = model.evals_result()
    rows: dict[str, object] = {"iteration": np.arange(len(next(iter(result.values()))["mlogloss"])) + 1}
    for name, metrics in result.items():
        rows[f"{name}_mlogloss"] = metrics["mlogloss"]
    frame = pd.DataFrame(rows)
    frame.to_csv(csv_path, index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for column in frame.columns[1:]:
        ax.plot(frame["iteration"], frame[column], label=column)
    ax.set(xlabel="Tree", ylabel="Multiclass log loss", title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _complementarity(
    labels: np.ndarray,
    stats_probability: np.ndarray,
    temporal_probability: np.ndarray,
    cwt_probability: np.ndarray,
    config: RunConfig,
) -> tuple[pd.DataFrame, bool]:
    stats = stats_probability.argmax(axis=1)
    temporal = temporal_probability.argmax(axis=1)
    cwt = cwt_probability.argmax(axis=1)
    stats_error = stats != labels
    corrected = stats_error & ((temporal == labels) | (cwt == labels))
    correction_fraction = float(corrected.sum() / max(stats_error.sum(), 1))
    oracle = stats.copy()
    oracle[stats_error & (temporal == labels)] = temporal[stats_error & (temporal == labels)]
    still_wrong = oracle != labels
    oracle[still_wrong & (cwt == labels)] = cwt[still_wrong & (cwt == labels)]
    stats_macro = f1_score(labels, stats, labels=np.arange(N_CLASSES), average="macro", zero_division=0)
    oracle_macro = f1_score(labels, oracle, labels=np.arange(N_CLASSES), average="macro", zero_division=0)
    difficult = np.isin(labels, (3, 6)) & stats_error
    difficult_corrected = difficult & ((temporal == labels) | (cwt == labels))
    difficult_fraction = float(difficult_corrected.sum() / max(difficult.sum(), 1))
    cfg = config.single_stacking
    checks = {
        "stats_error_correction_fraction": (correction_fraction, cfg.correction_fraction_threshold),
        "oracle_macro_f1_gain": (float(oracle_macro - stats_macro), cfg.oracle_macro_f1_gain_threshold),
        "difficult_error_correction_fraction": (difficult_fraction, cfg.difficult_correction_fraction_threshold),
    }
    rows = [
        {"criterion": name, "observed": observed, "threshold": threshold, "passed": observed >= threshold}
        for name, (observed, threshold) in checks.items()
    ]
    return pd.DataFrame(rows), all(bool(row["passed"]) for row in rows)


def _plot_reliability(labels: np.ndarray, probabilities: dict[str, np.ndarray], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6))
    edges = np.linspace(0.0, 1.0, 11)
    for name, values in probabilities.items():
        confidence = values.max(axis=1)
        correct = values.argmax(axis=1) == labels
        x_values, y_values = [], []
        for low, high in zip(edges[:-1], edges[1:]):
            mask = (confidence >= low) & (confidence < high if high < 1.0 else confidence <= high)
            if np.any(mask):
                x_values.append(float(confidence[mask].mean()))
                y_values.append(float(correct[mask].mean()))
        ax.plot(x_values, y_values, marker="o", label=name)
    ax.plot((0, 1), (0, 1), "--", color="black", linewidth=1)
    ax.set(xlabel="Mean confidence", ylabel="Accuracy", title="Probability reliability", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _metric_outputs(
    dataset: SignalDataset,
    indices: np.ndarray,
    labels: np.ndarray,
    probabilities: dict[str, np.ndarray],
    output_dir: Path,
) -> dict[str, dict[str, object]]:
    figures = output_dir / "figures"
    metric_map: dict[str, dict[str, object]] = {}
    comparison_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    prediction_rows: dict[str, object] = {
        "index": indices,
        "hour_index": _hours(dataset, indices),
        "day_index": [dataset.records[int(index)].day_index for index in indices],
        "sensor_id": [dataset.records[int(index)].sensor_id for index in indices],
        "direction": [dataset.records[int(index)].direction for index in indices],
        "label": labels,
    }
    for name in MODEL_NAMES:
        prediction = probabilities[name].argmax(axis=1)
        metrics = classification_metrics(labels, prediction)
        metric_map[name] = metrics
        comparison_rows.append({"model": name, **{key: metrics[key] for key in ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy")}})
        for class_name in CLASS_NAMES:
            values = metrics["per_class"][class_name]  # type: ignore[index]
            class_rows.append(
                {
                    "model": name,
                    "class": class_name,
                    "precision": values["precision"],
                    "recall": values["recall"],
                    "f1": values["f1-score"],
                    "support": values["support"],
                }
            )
        prediction_rows[f"{name}_prediction"] = prediction
        for class_index, class_name in enumerate(CLASS_NAMES):
            prediction_rows[f"{name}_prob_{class_name}"] = probabilities[name][:, class_index]
        save_confusion_matrix(labels, prediction, figures / f"confusion_{name}")
    pd.DataFrame(comparison_rows).sort_values("macro_f1", ascending=False).to_csv(
        output_dir / "model_comparison.csv", index=False, float_format="%.6f"
    )
    pd.DataFrame(class_rows).to_csv(output_dir / "class_metrics.csv", index=False, float_format="%.6f")
    pd.DataFrame(prediction_rows).to_csv(output_dir / "predictions.csv", index=False)
    return metric_map


def run_single_cwt_stacking(
    dataset: SignalDataset,
    config: RunConfig,
    output_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    figures, logs, models = output_dir / "figures", output_dir / "logs", output_dir / "models"
    for path in (figures, logs, models):
        path.mkdir()
    cache_root = Path(cache_dir) if cache_dir is not None else output_dir / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    heartbeat = output_dir / "metrics.jsonl"
    heartbeat.write_text("", encoding="utf-8")
    started = time.monotonic()
    deadline = started + config.hard_timeout_hours * 3600.0
    device = select_device()
    cfg = config.single_stacking
    _append(heartbeat, "run_started", device=str(device), version="single_cwt_temporal_stacking_v1")
    watchdog = _StallWatchdog(heartbeat, config.stall_minutes)
    watchdog.start()

    split = proportional_hour_split(
        dataset.records,
        train_fraction=config.split.train_fraction,
        validation_fraction=config.split.validation_fraction,
        test_fraction=config.split.test_fraction,
        seed=config.split.seed,
        search_iterations=cfg.split_search_iterations,
        balance_sensor_classes=True,
    )
    base_hours = 75 if split.validation_hours.size == 149 else max(1, int(round(split.validation_hours.size / 2)))
    validation = validation_hour_subsplit(
        split.validation_indices,
        dataset.records,
        base_hours=base_hours,
        seed=cfg.validation_split_seed,
        search_iterations=cfg.validation_split_search_iterations,
        balance_sensor_classes=True,
    )
    _validate_split(dataset, split, validation)
    if config.expected_hours == 744 and config.expected_sensors == 38:
        actual = (split.train_hours.size, validation.base_select_hours.size, validation.fusion_fit_hours.size, split.test_hours.size)
        if actual != (446, 75, 74, 149):
            raise AssertionError(f"Unexpected official split hours: {actual}")
    _save_split(dataset, split, validation, output_dir / "split_assignments.csv")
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
        fusion_select_hours=int(validation.fusion_fit_hours.size),
        test_hours=int(split.test_hours.size),
    )

    raw_cache = TemporalRawCache(cache_root, cfg.temporal_length)
    peak_cache = PeakMapCache(cache_root, cfg.peak_segments)
    cwt_cache = CWTCache(cache_root, config.cwt)
    stat_matrix = _load_stat_matrix(dataset, cache_root, heartbeat)

    temporal_scaler = TemporalGlobalScaler.fit(
        dataset,
        split.train_indices,
        raw_cache,
        max_signals=cfg.scaler_sample_size,
        seed=config.split.seed,
    )
    (models / "temporal_scaler.json").write_text(
        json.dumps(temporal_scaler.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cwt_scaler = _fit_cwt_scaler(dataset, split.train_indices, cwt_cache, config, seed=config.split.seed)
    (models / "cwt_scaler.json").write_text(json.dumps(asdict(cwt_scaler), indent=2), encoding="utf-8")
    stat_transformer = BaselineFeatureTransformer.fit(
        stat_matrix[split.train_indices], split.train_indices, dataset
    )
    joblib.dump(stat_transformer, models / "stat_transformer.joblib")

    temporal_train = DualResolutionTemporalDataset(dataset, split.train_indices, raw_cache, peak_cache, temporal_scaler)
    temporal_base = DualResolutionTemporalDataset(dataset, validation.base_select_indices, raw_cache, peak_cache, temporal_scaler)
    temporal_fusion = DualResolutionTemporalDataset(dataset, validation.fusion_fit_indices, raw_cache, peak_cache, temporal_scaler)
    cwt_train = CWTMapDataset(dataset, split.train_indices, cwt_cache, cwt_scaler)
    cwt_base = CWTMapDataset(dataset, validation.base_select_indices, cwt_cache, cwt_scaler)
    cwt_fusion = CWTMapDataset(dataset, validation.fusion_fit_indices, cwt_cache, cwt_scaler)

    temporal_training = _train_classifier(
        DualResolution1DCNN(cfg.embedding_dim, cfg.dropout),
        temporal_train,
        train_labels,
        config,
        device=device,
        log_path=logs / "temporal_1dcnn_metrics.jsonl",
        checkpoint_path=models / "temporal_1dcnn.pt",
        seed=config.split.seed + 10,
        validation_dataset=temporal_base,
        deadline=deadline,
    )
    temporal_model = temporal_training.pop("model")
    _plot_neural_history(logs / "temporal_1dcnn_metrics.jsonl", figures / "training_temporal_1dcnn.png", "Dual-resolution temporal 1D-CNN")
    cwt_training = _train_classifier(
        FrequencyPreservingCWT2DCNN(cfg.embedding_dim, cfg.dropout),
        cwt_train,
        train_labels,
        config,
        device=device,
        log_path=logs / "single_cwt_2dcnn_metrics.jsonl",
        checkpoint_path=models / "single_cwt_2dcnn.pt",
        seed=config.split.seed + 20,
        validation_dataset=cwt_base,
        deadline=deadline,
    )
    cwt_model = cwt_training.pop("model")
    _plot_neural_history(logs / "single_cwt_2dcnn_metrics.jsonl", figures / "training_single_cwt_2dcnn.png", "Frequency-preserving single-CWT 2D-CNN")

    train_stats = stat_transformer.transform(stat_matrix[split.train_indices], split.train_indices, dataset)
    base_stats = stat_transformer.transform(stat_matrix[validation.base_select_indices], validation.base_select_indices, dataset)
    fusion_stats = stat_transformer.transform(stat_matrix[validation.fusion_fit_indices], validation.fusion_fit_indices, dataset)
    stats_model = fit_xgb(
        train_stats,
        train_labels,
        config.xgb,
        use_gpu=device.type == "cuda",
        weighted=True,
        seed=config.split.seed + 30,
        validation_features=base_stats,
        validation_labels=base_labels,
    )
    save_xgb(stats_model, models / "stats_xgb.json")
    _save_xgb_history(stats_model, logs / "stats_xgb_history.csv", figures / "training_stats_xgb.png", "Statistics XGBoost")

    temporal_base_probability, _, aligned = _predict(temporal_model, temporal_base, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers)
    if not np.array_equal(aligned, base_labels):
        raise AssertionError("Temporal base-select predictions are misaligned")
    cwt_base_probability, _, aligned = _predict(cwt_model, cwt_base, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers)
    if not np.array_equal(aligned, base_labels):
        raise AssertionError("CWT base-select predictions are misaligned")
    stats_base_probability = stats_model.predict_proba(base_stats)
    temperatures = {
        "stats": fit_temperature(stats_base_probability, base_labels),
        "temporal": fit_temperature(temporal_base_probability, base_labels),
        "cwt": fit_temperature(cwt_base_probability, base_labels),
    }
    (models / "temperatures.json").write_text(json.dumps(temperatures, indent=2), encoding="utf-8")

    temporal_fusion_probability, _, aligned = _predict(temporal_model, temporal_fusion, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers)
    if not np.array_equal(aligned, fusion_labels):
        raise AssertionError("Temporal fusion-select predictions are misaligned")
    cwt_fusion_probability, _, aligned = _predict(cwt_model, cwt_fusion, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers)
    if not np.array_equal(aligned, fusion_labels):
        raise AssertionError("CWT fusion-select predictions are misaligned")
    fusion_probabilities = {
        "stats": apply_temperature(stats_model.predict_proba(fusion_stats), temperatures["stats"]),
        "temporal": apply_temperature(temporal_fusion_probability, temperatures["temporal"]),
        "cwt": apply_temperature(cwt_fusion_probability, temperatures["cwt"]),
    }
    complementarity, gate_passed = _complementarity(
        fusion_labels,
        fusion_probabilities["stats"],
        fusion_probabilities["temporal"],
        fusion_probabilities["cwt"],
        config,
    )
    complementarity.to_csv(output_dir / "complementarity_analysis.csv", index=False)
    _append(heartbeat, "complementarity_gate", passed=gate_passed, records=complementarity.to_dict("records"))
    if not gate_passed:
        summary = {
            "material_passport": {
                "origin_skill": "academic-research-suite/experiment-agent",
                "origin_mode": "run",
                "origin_date": "2026-08-27",
                "verification_status": "ANALYZED",
                "version_label": "single_cwt_temporal_stacking_v1",
            },
            "status": "stopped_complementarity_gate",
            "device": str(device),
            "test_loaded": False,
            "complementarity_gate": complementarity.to_dict("records"),
            "selection": {
                "temporal_best_epoch": temporal_training["best_epoch"],
                "cwt_best_epoch": cwt_training["best_epoch"],
                "stats_best_tree": _best_tree(stats_model, config.xgb.n_estimators),
            },
            "duration_seconds": time.monotonic() - started,
        }
        write_metrics(summary, output_dir / "metrics_summary.json")
        (output_dir / "EXPERIMENT_RESULT.md").write_text(
            "## Material Passport\n\n"
            "- Origin Skill: academic-research-suite / experiment-agent\n"
            "- Origin Mode: run\n- Origin Date: 2026-08-27\n"
            "- Verification Status: ANALYZED\n- Version Label: single_cwt_temporal_stacking_v1\n\n"
            "## Experiment Result\n\n"
            "The validation-only complementarity gate failed. OOF stacking and the locked test evaluation were not run; statistics XGBoost remains the retained model.\n",
            encoding="utf-8",
        )
        watchdog.stop()
        return summary

    _check_deadline(deadline, "OOF stacking preparation")
    groups = _hours(dataset, split.train_indices)
    splitter = StratifiedGroupKFold(n_splits=cfg.oof_folds, shuffle=True, random_state=config.split.seed + 100)
    oof_stats = np.zeros((split.train_indices.size, N_CLASSES), dtype=np.float32)
    oof_temporal = np.zeros_like(oof_stats)
    oof_cwt = np.zeros_like(oof_stats)
    assignment_rows: list[dict[str, object]] = []
    stats_trees = _best_tree(stats_model, config.xgb.n_estimators)
    for fold, (fit_position, hold_position) in enumerate(splitter.split(np.zeros(train_labels.size), train_labels, groups)):
        _check_deadline(deadline, f"OOF fold {fold}")
        fit_indices = split.train_indices[fit_position]
        hold_indices = split.train_indices[hold_position]
        if set(_hours(dataset, fit_indices).tolist()) & set(_hours(dataset, hold_indices).tolist()):
            raise AssertionError(f"Hour leakage in OOF fold {fold}")
        if np.any(np.bincount(_labels(dataset, hold_indices), minlength=N_CLASSES) == 0):
            raise AssertionError(f"OOF fold {fold} lacks at least one class")
        for position in hold_position:
            assignment_rows.append(
                {"index": int(split.train_indices[position]), "hour_index": int(groups[position]), "oof_fold": fold}
            )

        fold_temporal_scaler = TemporalGlobalScaler.fit(
            dataset,
            fit_indices,
            raw_cache,
            max_signals=cfg.scaler_sample_size,
            seed=config.split.seed + 200 + fold,
        )
        fold_cwt_scaler = _fit_cwt_scaler(dataset, fit_indices, cwt_cache, config, seed=config.split.seed + 300 + fold)
        fold_temporal_train = DualResolutionTemporalDataset(dataset, fit_indices, raw_cache, peak_cache, fold_temporal_scaler)
        fold_temporal_hold = DualResolutionTemporalDataset(dataset, hold_indices, raw_cache, peak_cache, fold_temporal_scaler)
        fold_temporal_base = DualResolutionTemporalDataset(dataset, validation.base_select_indices, raw_cache, peak_cache, fold_temporal_scaler)
        fold_cwt_train = CWTMapDataset(dataset, fit_indices, cwt_cache, fold_cwt_scaler)
        fold_cwt_hold = CWTMapDataset(dataset, hold_indices, cwt_cache, fold_cwt_scaler)
        fold_cwt_base = CWTMapDataset(dataset, validation.base_select_indices, cwt_cache, fold_cwt_scaler)

        fold_temporal_result = _train_classifier(
            DualResolution1DCNN(cfg.embedding_dim, cfg.dropout),
            fold_temporal_train,
            _labels(dataset, fit_indices),
            config,
            device=device,
            log_path=logs / f"oof_{fold}_temporal.jsonl",
            checkpoint_path=None,
            seed=config.split.seed + 400 + fold,
            fixed_epochs=int(temporal_training["best_epoch"]),
            deadline=deadline,
        )
        fold_temporal_model = fold_temporal_result["model"]
        hold_temporal_raw, _, aligned = _predict(fold_temporal_model, fold_temporal_hold, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers)
        if not np.array_equal(aligned, train_labels[hold_position]):
            raise AssertionError("OOF temporal labels are misaligned")
        base_fold_temporal, _, _ = _predict(fold_temporal_model, fold_temporal_base, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers)
        fold_temperature = fit_temperature(base_fold_temporal, base_labels)
        oof_temporal[hold_position] = apply_temperature(hold_temporal_raw, fold_temperature)

        fold_cwt_result = _train_classifier(
            FrequencyPreservingCWT2DCNN(cfg.embedding_dim, cfg.dropout),
            fold_cwt_train,
            _labels(dataset, fit_indices),
            config,
            device=device,
            log_path=logs / f"oof_{fold}_cwt.jsonl",
            checkpoint_path=None,
            seed=config.split.seed + 500 + fold,
            fixed_epochs=int(cwt_training["best_epoch"]),
            deadline=deadline,
        )
        fold_cwt_model = fold_cwt_result["model"]
        hold_cwt_raw, _, aligned = _predict(fold_cwt_model, fold_cwt_hold, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers)
        if not np.array_equal(aligned, train_labels[hold_position]):
            raise AssertionError("OOF CWT labels are misaligned")
        base_fold_cwt, _, _ = _predict(fold_cwt_model, fold_cwt_base, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers)
        fold_temperature = fit_temperature(base_fold_cwt, base_labels)
        oof_cwt[hold_position] = apply_temperature(hold_cwt_raw, fold_temperature)

        fold_transformer = BaselineFeatureTransformer.fit(stat_matrix[fit_indices], fit_indices, dataset)
        fold_fit_stats = fold_transformer.transform(stat_matrix[fit_indices], fit_indices, dataset)
        fold_hold_stats = fold_transformer.transform(stat_matrix[hold_indices], hold_indices, dataset)
        fold_base_stats = fold_transformer.transform(
            stat_matrix[validation.base_select_indices], validation.base_select_indices, dataset
        )
        fold_stats_model = fit_xgb(
            fold_fit_stats,
            _labels(dataset, fit_indices),
            _fixed_xgb_config(config.xgb, stats_trees),
            use_gpu=device.type == "cuda",
            weighted=True,
            seed=config.split.seed + 600 + fold,
        )
        fold_stats_temperature = fit_temperature(fold_stats_model.predict_proba(fold_base_stats), base_labels)
        oof_stats[hold_position] = apply_temperature(fold_stats_model.predict_proba(fold_hold_stats), fold_stats_temperature)
        _append(heartbeat, "oof_fold_completed", fold=fold, held_samples=int(hold_indices.size))

    if np.any(oof_stats.sum(axis=1) <= 0) or np.any(oof_temporal.sum(axis=1) <= 0) or np.any(oof_cwt.sum(axis=1) <= 0):
        raise AssertionError("OOF predictions do not cover every training sample")
    pd.DataFrame(assignment_rows).sort_values("index").to_csv(output_dir / "oof_assignments.csv", index=False)
    np.savez_compressed(
        output_dir / "oof_probabilities.npz",
        indices=split.train_indices,
        labels=train_labels,
        stats=oof_stats,
        temporal=oof_temporal,
        cwt=oof_cwt,
    )
    train_stack_features = stacking_features(oof_stats, oof_temporal, oof_cwt)
    fusion_stack_features = stacking_features(
        fusion_probabilities["stats"], fusion_probabilities["temporal"], fusion_probabilities["cwt"]
    )
    stacking_model = _fit_stacking_xgb(
        train_stack_features,
        train_labels,
        fusion_stack_features,
        fusion_labels,
        config,
        use_gpu=device.type == "cuda",
    )
    save_xgb(stacking_model, models / "oof_xgb_stacking.json")
    _save_xgb_history(stacking_model, logs / "oof_xgb_history.csv", figures / "training_oof_xgb_stacking.png", "OOF XGBoost stacking")
    pd.DataFrame(
        {"feature": STACKING_FEATURE_NAMES, "importance": stacking_model.feature_importances_}
    ).sort_values("importance", ascending=False).to_csv(output_dir / "stacking_feature_importance.csv", index=False)
    _append(heartbeat, "model_selection_frozen", stacking_best_tree=_best_tree(stacking_model, cfg.stacking_n_estimators))

    _check_deadline(deadline, "locked test")
    _append(heartbeat, "locked_test_started")
    test_labels = _labels(dataset, split.test_indices)
    test_stats = stat_transformer.transform(stat_matrix[split.test_indices], split.test_indices, dataset)
    temporal_test = DualResolutionTemporalDataset(dataset, split.test_indices, raw_cache, peak_cache, temporal_scaler)
    cwt_test = CWTMapDataset(dataset, split.test_indices, cwt_cache, cwt_scaler)
    temporal_test_raw, _, aligned = _predict(temporal_model, temporal_test, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers)
    if not np.array_equal(aligned, test_labels):
        raise AssertionError("Temporal test predictions are misaligned")
    cwt_test_raw, _, aligned = _predict(cwt_model, cwt_test, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers)
    if not np.array_equal(aligned, test_labels):
        raise AssertionError("CWT test predictions are misaligned")
    stats_test_probability = apply_temperature(stats_model.predict_proba(test_stats), temperatures["stats"])
    temporal_test_probability = apply_temperature(temporal_test_raw, temperatures["temporal"])
    cwt_test_probability = apply_temperature(cwt_test_raw, temperatures["cwt"])
    fixed_mean = (stats_test_probability + temporal_test_probability + cwt_test_probability) / 3.0
    stack_probability = stacking_model.predict_proba(
        stacking_features(stats_test_probability, temporal_test_probability, cwt_test_probability)
    )
    probabilities = {
        "stats_xgb": stats_test_probability,
        "temporal_1dcnn": temporal_test_probability,
        "single_cwt_2dcnn": cwt_test_probability,
        "fixed_probability_mean": fixed_mean,
        "oof_xgb_stacking": stack_probability,
    }
    metric_map = _metric_outputs(dataset, split.test_indices, test_labels, probabilities, output_dir)
    _plot_reliability(test_labels, probabilities, figures / "reliability_diagram.png")

    test_hours = _hours(dataset, split.test_indices)
    bootstrap_rows: list[dict[str, object]] = []
    for offset, candidate in enumerate(("oof_xgb_stacking", "fixed_probability_mean")):
        result = grouped_bootstrap_delta(
            test_labels,
            probabilities[candidate].argmax(axis=1),
            probabilities["stats_xgb"].argmax(axis=1),
            test_hours,
            iterations=cfg.bootstrap_iterations,
            seed=config.split.seed + 1000 + offset,
        )
        bootstrap_rows.append(
            {"comparison": f"{candidate}_minus_stats_xgb", "baseline": "stats_xgb", "candidate": candidate, **result}
        )
    pd.DataFrame(bootstrap_rows).to_csv(output_dir / "bootstrap_comparison.csv", index=False)
    bootstrap = bootstrap_rows[0]
    stats_metrics = metric_map["stats_xgb"]
    stack_metrics = metric_map["oof_xgb_stacking"]
    stats_recalls = np.asarray([stats_metrics["per_class"][name]["recall"] for name in CLASS_NAMES])  # type: ignore[index]
    stack_recalls = np.asarray([stack_metrics["per_class"][name]["recall"] for name in CLASS_NAMES])  # type: ignore[index]
    success = {
        "accuracy_gain_at_least_0p003": bool(float(stack_metrics["accuracy"]) - float(stats_metrics["accuracy"]) >= cfg.accuracy_gain_threshold),
        "macro_f1_gain_at_least_0p005": bool(float(stack_metrics["macro_f1"]) - float(stats_metrics["macro_f1"]) >= cfg.macro_f1_gain_threshold),
        "no_class_recall_drop_over_0p02": bool(np.all(stack_recalls >= stats_recalls - cfg.maximum_recall_drop)),
        "outlier_recall_not_lower": bool(stack_recalls[3] >= stats_recalls[3]),
        "drift_recall_not_lower": bool(stack_recalls[6] >= stats_recalls[6]),
        "bootstrap_ci_low_above_zero": bool(bootstrap["ci_low"] > 0.0),
    }
    summary: dict[str, object] = {
        "material_passport": {
            "origin_skill": "academic-research-suite/experiment-agent",
            "origin_mode": "run",
            "origin_date": "2026-08-27",
            "verification_status": "ANALYZED",
            "version_label": "single_cwt_temporal_stacking_v1",
        },
        "status": "completed",
        "device": str(device),
        "test_loaded": True,
        "split": {
            "seed": config.split.seed,
            "train_hours": int(split.train_hours.size),
            "base_select_hours": int(validation.base_select_hours.size),
            "fusion_select_hours": int(validation.fusion_fit_hours.size),
            "test_hours": int(split.test_hours.size),
        },
        "selection": {
            "temporal_best_epoch": temporal_training["best_epoch"],
            "cwt_best_epoch": cwt_training["best_epoch"],
            "stats_best_tree": stats_trees,
            "stacking_best_tree": _best_tree(stacking_model, cfg.stacking_n_estimators),
            "temperatures": temperatures,
        },
        "models": metric_map,
        "complementarity_gate": complementarity.to_dict("records"),
        "success_criteria": success,
        "all_success_criteria_met": all(success.values()),
        "best_by_accuracy": max(MODEL_NAMES, key=lambda name: float(metric_map[name]["accuracy"])),
        "best_by_macro_f1": max(MODEL_NAMES, key=lambda name: float(metric_map[name]["macro_f1"])),
        "duration_seconds": time.monotonic() - started,
        "note": "Single locked holdout; five-fold grouping is used only for leakage-free stacking features.",
    }
    write_metrics(summary, output_dir / "metrics_summary.json")
    comparison = pd.read_csv(output_dir / "model_comparison.csv")
    rows = ["| Model | Accuracy | Macro-F1 | Balanced accuracy |", "|---|---:|---:|---:|"]
    for row in comparison.itertuples(index=False):
        rows.append(f"| {row.model} | {row.accuracy:.4f} | {row.macro_f1:.4f} | {row.balanced_accuracy:.4f} |")
    (output_dir / "EXPERIMENT_RESULT.md").write_text(
        "## Material Passport\n\n"
        "- Origin Skill: academic-research-suite / experiment-agent\n"
        "- Origin Mode: run\n- Origin Date: 2026-08-27\n"
        "- Verification Status: ANALYZED\n- Version Label: single_cwt_temporal_stacking_v1\n\n"
        "## Experiment Result\n\n"
        f"- Status: completed\n- Device: {device}\n"
        "- CWT input: one channel only (1×48×256 in the paper configuration)\n"
        "- Sensor identifiers were not supplied to any classifier or stacking feature.\n\n"
        "### Model comparison\n\n" + "\n".join(rows) + "\n\n"
        "### Paired hour bootstrap versus statistics XGBoost\n\n"
        + "\n".join(
            f"- {row['candidate']}: mean macro-F1 delta {row['mean_delta']:.6f}, "
            f"95% CI [{row['ci_low']:.6f}, {row['ci_high']:.6f}]"
            for row in bootstrap_rows
        )
        + "\n\n"
        "### Success criteria\n\n```json\n" + json.dumps(success, ensure_ascii=False, indent=2) + "\n```\n\n"
        "The locked test was evaluated once after base-model selection, calibration, OOF generation, and stacking selection were frozen. "
        "A fusion result is retained as the paper main model only when every predeclared success criterion is satisfied.\n",
        encoding="utf-8",
    )
    _append(heartbeat, "run_completed", duration_seconds=summary["duration_seconds"])
    watchdog.stop()
    return summary
