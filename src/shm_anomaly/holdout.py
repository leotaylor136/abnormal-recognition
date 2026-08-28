from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import RunConfig
from .constants import CLASS_NAMES, N_CLASSES
from .data import SignalDataset
from .features import (
    STAT_FEATURE_NAMES,
    BaselineFeatureTransformer,
    CWTCache,
    CWTScaler,
    ThreeChannelCWTCache,
    ThreeChannelCWTScaler,
    compute_stat_matrix,
)
from .metrics import classification_metrics, save_confusion_matrix, write_metrics
from .models import (
    CWT2DCNN,
    CWTMapDataset,
    RawSignalCache,
    RawSignalDataset,
    Signal1DCNN,
    ThreeChannelCWTMapDataset,
    fit_xgb,
    save_xgb,
)
from .splits import HoldoutSplit, proportional_hour_split
from .training import predict_torch, select_device, train_torch_classifier


def _append_event(path: Path, event: str, **payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"event": event, "time": time.time(), **payload}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _labels(dataset: SignalDataset, indices: np.ndarray) -> np.ndarray:
    return np.asarray([dataset.records[int(index)].label for index in indices], dtype=np.int64)


def _check_deadline(started: float, config: RunConfig, stage: str) -> None:
    if time.monotonic() - started > config.hard_timeout_hours * 3600:
        raise TimeoutError(f"Hard timeout of {config.hard_timeout_hours:g} hours reached before {stage}")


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


def _validate_split(dataset: SignalDataset, split: HoldoutSplit) -> None:
    partitions = (split.train_indices, split.validation_indices, split.test_indices)
    index_sets = [set(partition.tolist()) for partition in partitions]
    if index_sets[0] & index_sets[1] or index_sets[0] & index_sets[2] or index_sets[1] & index_sets[2]:
        raise AssertionError("Sample leakage detected across holdout partitions")
    if set.union(*index_sets) != set(range(len(dataset.records))):
        raise AssertionError("Holdout partitions do not cover every sample exactly once")
    for name, indices in zip(("train", "validation", "test"), partitions):
        present = set(_labels(dataset, indices).tolist())
        if present != set(range(N_CLASSES)):
            missing = sorted(set(range(N_CLASSES)) - present)
            raise ValueError(f"{name} partition is missing classes {missing}")


def _plot_cnn_history(metrics_path: Path, output_path: Path, title: str) -> None:
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    epochs = [int(row["epoch"]) for row in rows if row.get("event") == "epoch"]
    losses = [float(row["train_loss"]) for row in rows if row.get("event") == "epoch"]
    scores = [float(row["validation_macro_f1"]) for row in rows if row.get("event") == "epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, losses, color="#1f77b4", linewidth=2)
    axes[0].set_title("Training loss ↓")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted cross-entropy")
    axes[1].plot(epochs, scores, color="#d62728", linewidth=2)
    axes[1].set_title("Validation macro-F1 ↑")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0.0, 1.02)
    for axis in axes:
        axis.grid(True, linestyle="--", alpha=0.35)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _save_xgb_history(model: object, output_dir: Path, name: str) -> None:
    result = model.evals_result()  # type: ignore[attr-defined]
    rows: list[dict[str, object]] = []
    train_values = result.get("validation_0", {}).get("mlogloss", [])
    validation_values = result.get("validation_1", {}).get("mlogloss", [])
    for iteration, (train_loss, validation_loss) in enumerate(
        zip(train_values, validation_values), start=1
    ):
        rows.append(
            {
                "iteration": iteration,
                "train_mlogloss": float(train_loss),
                "validation_mlogloss": float(validation_loss),
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "logs" / f"{name}_history.csv", index=False)
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot([row["iteration"] for row in rows], [row["train_mlogloss"] for row in rows], label="Train")
    ax.plot(
        [row["iteration"] for row in rows],
        [row["validation_mlogloss"] for row in rows],
        label="Validation",
    )
    ax.set_xlabel("Boosting iteration")
    ax.set_ylabel("Multiclass log loss")
    ax.set_title(f"{name}: XGBoost learning curve")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / f"training_{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _save_three_channel_example(
    image: np.ndarray,
    config: RunConfig,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    duration = config.samples_per_hour / config.sample_rate_hz
    for channel_index, (axis, channel) in enumerate(zip(axes, config.cwt_three_channel.channels)):
        axis.imshow(
            image[channel_index],
            aspect="auto",
            origin="lower",
            extent=(0.0, duration, 0, config.cwt_three_channel.scales_per_channel - 1),
            cmap="magma",
        )
        low, high = channel.frequency_hz
        axis.set_yticks(
            [0, config.cwt_three_channel.scales_per_channel - 1],
            [f"{low:g}", f"{high:g}"],
        )
        axis.set_ylabel("Frequency (Hz)")
        axis.set_title(f"{channel.name}: {low:g}–{high:g} Hz")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Three-channel multi-rate CWT example", fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _probability_columns(frame: dict[str, object], name: str, probabilities: np.ndarray) -> None:
    frame[f"{name}_prediction"] = probabilities.argmax(axis=1)
    for class_index, class_name in enumerate(CLASS_NAMES):
        frame[f"{name}_prob_{class_name}"] = probabilities[:, class_index]


def run_holdout(dataset: SignalDataset, config: RunConfig, output_dir: str | Path) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for child in ("cache", "figures", "logs", "models"):
        (output_dir / child).mkdir(parents=True, exist_ok=True)
    heartbeat = output_dir / "metrics.jsonl"
    if heartbeat.exists():
        heartbeat.unlink()
    started = time.monotonic()
    device = select_device()
    use_gpu = device.type == "cuda"
    _append_event(heartbeat, "run_started", device=str(device))
    (output_dir / "config_snapshot.json").write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if config.split.group_by != "hour":
        raise ValueError("run-holdout currently supports only group_by: hour")
    split = proportional_hour_split(
        dataset.records,
        train_fraction=config.split.train_fraction,
        validation_fraction=config.split.validation_fraction,
        test_fraction=config.split.test_fraction,
        seed=config.split.seed,
        stratified=config.split.stratified,
    )
    _validate_split(dataset, split)
    _write_split_assignments(dataset, split, output_dir / "split_assignments.csv")
    _append_event(
        heartbeat,
        "split_completed",
        train=int(split.train_indices.size),
        validation=int(split.validation_indices.size),
        test=int(split.test_indices.size),
        train_hours=int(split.train_hours.size),
        validation_hours=int(split.validation_hours.size),
        test_hours=int(split.test_hours.size),
    )

    _check_deadline(started, config, "feature extraction")
    stat_path = output_dir / "cache" / "stat_features.npy"
    if stat_path.exists():
        stat_matrix = np.load(stat_path, allow_pickle=False)
    else:
        _append_event(heartbeat, "stat_features_started")
        stat_matrix = compute_stat_matrix(dataset, np.arange(len(dataset.records), dtype=np.int64))
        np.save(stat_path, stat_matrix)
        _append_event(heartbeat, "stat_features_completed", rows=int(stat_matrix.shape[0]))
    if stat_matrix.shape[0] != len(dataset.records):
        raise ValueError("Cached statistical feature count does not match the dataset")

    single_cache = CWTCache(output_dir / "cache", config.cwt)
    three_cache = ThreeChannelCWTCache(output_dir / "cache", config.cwt_three_channel)
    raw_cache = RawSignalCache(output_dir / "cache", config.cwt.target_length)
    sample_positions = np.linspace(
        0,
        split.train_indices.size - 1,
        min(256, split.train_indices.size),
        dtype=int,
    )
    scaler_indices = split.train_indices[sample_positions]
    _append_event(heartbeat, "cwt_scalers_started", sampled=int(scaler_indices.size))
    single_scaler = CWTScaler.fit(
        [single_cache.get(dataset, int(index)) for index in scaler_indices],
        config.cwt.quantile_low,
        config.cwt.quantile_high,
        seed=config.split.seed,
    )
    three_scaler = ThreeChannelCWTScaler.fit(
        [three_cache.get(dataset, int(index)) for index in scaler_indices],
        config.cwt_three_channel.quantile_low,
        config.cwt_three_channel.quantile_high,
        seed=config.split.seed,
    )
    (output_dir / "single_cwt_scaler.json").write_text(
        json.dumps(asdict(single_scaler), indent=2), encoding="utf-8"
    )
    (output_dir / "three_channel_cwt_scaler.json").write_text(
        json.dumps(
            {"low": three_scaler.low.tolist(), "high": three_scaler.high.tolist()}, indent=2
        ),
        encoding="utf-8",
    )
    _save_three_channel_example(
        three_cache.get(dataset, int(split.train_indices[0])),
        config,
        output_dir / "figures" / "three_channel_cwt_example.png",
    )
    _append_event(heartbeat, "cwt_scalers_completed")

    train_labels = _labels(dataset, split.train_indices)
    validation_labels = _labels(dataset, split.validation_indices)
    test_labels = _labels(dataset, split.test_indices)
    probabilities: dict[str, np.ndarray] = {}
    durations: dict[str, float] = {}
    selections: dict[str, int] = {}

    def train_cnn(
        name: str,
        model: torch.nn.Module,
        train_data: object,
        validation_data: object,
        *,
        weighted: bool,
        seed_offset: int,
    ) -> torch.nn.Module:
        _check_deadline(started, config, name)
        metrics_path = output_dir / "logs" / f"{name}.jsonl"
        if metrics_path.exists():
            metrics_path.unlink()
        _append_event(heartbeat, "model_started", model=name)
        result = train_torch_classifier(
            model,
            train_data,  # type: ignore[arg-type]
            validation_data,  # type: ignore[arg-type]
            train_labels,
            config.cnn,
            device=device,
            metrics_path=metrics_path,
            checkpoint_path=output_dir / "models" / f"{name}.pt",
            weighted=weighted,
            seed=config.split.seed + seed_offset,
        )
        durations[name] = result.duration_seconds
        selections[name] = result.best_epoch
        _plot_cnn_history(metrics_path, output_dir / "figures" / f"training_{name}.png", name)
        _append_event(
            heartbeat,
            "model_completed",
            model=name,
            duration_seconds=result.duration_seconds,
            best_epoch=result.best_epoch,
            best_validation_macro_f1=result.best_macro_f1,
        )
        return result.model

    single_train = CWTMapDataset(dataset, split.train_indices, single_cache, single_scaler)
    single_validation = CWTMapDataset(dataset, split.validation_indices, single_cache, single_scaler)
    single_test = CWTMapDataset(dataset, split.test_indices, single_cache, single_scaler)
    single_model = train_cnn(
        "cwt_single_2dcnn",
        CWT2DCNN(config.cnn.embedding_dim, config.cnn.dropout, input_channels=1),
        single_train,
        single_validation,
        weighted=True,
        seed_offset=10,
    )
    single_test_prob, single_test_embed, _ = predict_torch(
        single_model, single_test, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
    )
    _, single_train_embed, _ = predict_torch(
        single_model, single_train, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
    )
    _, single_validation_embed, _ = predict_torch(
        single_model, single_validation, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
    )
    probabilities["cwt_single_2dcnn"] = single_test_prob

    three_train = ThreeChannelCWTMapDataset(dataset, split.train_indices, three_cache, three_scaler)
    three_validation = ThreeChannelCWTMapDataset(dataset, split.validation_indices, three_cache, three_scaler)
    three_test = ThreeChannelCWTMapDataset(dataset, split.test_indices, three_cache, three_scaler)
    three_model = train_cnn(
        "cwt_three_2dcnn",
        CWT2DCNN(config.cnn.embedding_dim, config.cnn.dropout, input_channels=3),
        three_train,
        three_validation,
        weighted=True,
        seed_offset=20,
    )
    three_test_prob, three_test_embed, _ = predict_torch(
        three_model, three_test, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
    )
    _, three_train_embed, _ = predict_torch(
        three_model, three_train, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
    )
    _, three_validation_embed, _ = predict_torch(
        three_model, three_validation, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
    )
    probabilities["cwt_three_2dcnn"] = three_test_prob

    signal_train = RawSignalDataset(dataset, split.train_indices, config.cwt.target_length, raw_cache)
    signal_validation = RawSignalDataset(dataset, split.validation_indices, config.cwt.target_length, raw_cache)
    signal_test = RawSignalDataset(dataset, split.test_indices, config.cwt.target_length, raw_cache)
    signal_model = train_cnn(
        "signal_1dcnn",
        Signal1DCNN(config.cnn.embedding_dim, config.cnn.dropout),
        signal_train,
        signal_validation,
        weighted=True,
        seed_offset=30,
    )
    signal_test_prob, _, _ = predict_torch(
        signal_model, signal_test, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
    )
    probabilities["signal_1dcnn"] = signal_test_prob

    transformer = BaselineFeatureTransformer.fit(
        stat_matrix[split.train_indices], split.train_indices, dataset
    )
    joblib.dump(transformer, output_dir / "models" / "stat_transformer.joblib")
    train_stats = transformer.transform(stat_matrix[split.train_indices], split.train_indices, dataset)
    validation_stats = transformer.transform(
        stat_matrix[split.validation_indices], split.validation_indices, dataset
    )
    test_stats = transformer.transform(stat_matrix[split.test_indices], split.test_indices, dataset)
    n_stat = len(STAT_FEATURE_NAMES)
    no_baseline_columns = np.r_[np.arange(n_stat), np.arange(n_stat + 2, n_stat + 5)]
    no_direction_columns = np.arange(n_stat + 2)

    def train_xgb_model(
        name: str,
        train_features: np.ndarray,
        validation_features: np.ndarray,
        test_features: np.ndarray,
        *,
        weighted: bool,
        seed_offset: int,
    ) -> np.ndarray:
        _check_deadline(started, config, name)
        _append_event(heartbeat, "model_started", model=name)
        model_started = time.monotonic()
        model = fit_xgb(
            train_features,
            train_labels,
            config.xgb,
            use_gpu=use_gpu,
            weighted=weighted,
            seed=config.split.seed + seed_offset,
            validation_features=validation_features,
            validation_labels=validation_labels,
        )
        duration = time.monotonic() - model_started
        durations[name] = duration
        best_iteration = int(getattr(model, "best_iteration", config.xgb.n_estimators - 1)) + 1
        selections[name] = best_iteration
        save_xgb(model, output_dir / "models" / f"{name}.json")
        _save_xgb_history(model, output_dir, name)
        _append_event(
            heartbeat,
            "model_completed",
            model=name,
            duration_seconds=duration,
            best_iteration=best_iteration,
        )
        return model.predict_proba(test_features)

    probabilities["stats_xgb"] = train_xgb_model(
        "stats_xgb", train_stats, validation_stats, test_stats, weighted=True, seed_offset=100
    )
    probabilities["embedding_xgb"] = train_xgb_model(
        "embedding_xgb",
        three_train_embed,
        three_validation_embed,
        three_test_embed,
        weighted=True,
        seed_offset=110,
    )
    probabilities["fusion"] = train_xgb_model(
        "fusion",
        np.concatenate((three_train_embed, train_stats), axis=1),
        np.concatenate((three_validation_embed, validation_stats), axis=1),
        np.concatenate((three_test_embed, test_stats), axis=1),
        weighted=True,
        seed_offset=120,
    )
    probabilities["fusion_single_cwt"] = train_xgb_model(
        "fusion_single_cwt",
        np.concatenate((single_train_embed, train_stats), axis=1),
        np.concatenate((single_validation_embed, validation_stats), axis=1),
        np.concatenate((single_test_embed, test_stats), axis=1),
        weighted=True,
        seed_offset=130,
    )

    unweighted_train = ThreeChannelCWTMapDataset(dataset, split.train_indices, three_cache, three_scaler)
    unweighted_validation = ThreeChannelCWTMapDataset(dataset, split.validation_indices, three_cache, three_scaler)
    unweighted_test = ThreeChannelCWTMapDataset(dataset, split.test_indices, three_cache, three_scaler)
    unweighted_model = train_cnn(
        "cwt_three_unweighted",
        CWT2DCNN(config.cnn.embedding_dim, config.cnn.dropout, input_channels=3),
        unweighted_train,
        unweighted_validation,
        weighted=False,
        seed_offset=40,
    )
    _, unweighted_train_embed, _ = predict_torch(
        unweighted_model, unweighted_train, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
    )
    _, unweighted_validation_embed, _ = predict_torch(
        unweighted_model, unweighted_validation, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
    )
    _, unweighted_test_embed, _ = predict_torch(
        unweighted_model, unweighted_test, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
    )
    probabilities["fusion_no_class_weight"] = train_xgb_model(
        "fusion_no_class_weight",
        np.concatenate((unweighted_train_embed, train_stats), axis=1),
        np.concatenate((unweighted_validation_embed, validation_stats), axis=1),
        np.concatenate((unweighted_test_embed, test_stats), axis=1),
        weighted=False,
        seed_offset=140,
    )

    per_image_train = ThreeChannelCWTMapDataset(
        dataset, split.train_indices, three_cache, three_scaler, per_image_normalization=True
    )
    per_image_validation = ThreeChannelCWTMapDataset(
        dataset, split.validation_indices, three_cache, three_scaler, per_image_normalization=True
    )
    per_image_test = ThreeChannelCWTMapDataset(
        dataset, split.test_indices, three_cache, three_scaler, per_image_normalization=True
    )
    per_image_model = train_cnn(
        "cwt_three_per_image",
        CWT2DCNN(config.cnn.embedding_dim, config.cnn.dropout, input_channels=3),
        per_image_train,
        per_image_validation,
        weighted=True,
        seed_offset=50,
    )
    _, per_image_train_embed, _ = predict_torch(
        per_image_model, per_image_train, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
    )
    _, per_image_validation_embed, _ = predict_torch(
        per_image_model, per_image_validation, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
    )
    _, per_image_test_embed, _ = predict_torch(
        per_image_model, per_image_test, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
    )
    probabilities["fusion_per_image_norm"] = train_xgb_model(
        "fusion_per_image_norm",
        np.concatenate((per_image_train_embed, train_stats), axis=1),
        np.concatenate((per_image_validation_embed, validation_stats), axis=1),
        np.concatenate((per_image_test_embed, test_stats), axis=1),
        weighted=True,
        seed_offset=150,
    )
    probabilities["fusion_no_sensor_baseline"] = train_xgb_model(
        "fusion_no_sensor_baseline",
        np.concatenate((three_train_embed, train_stats[:, no_baseline_columns]), axis=1),
        np.concatenate((three_validation_embed, validation_stats[:, no_baseline_columns]), axis=1),
        np.concatenate((three_test_embed, test_stats[:, no_baseline_columns]), axis=1),
        weighted=True,
        seed_offset=160,
    )
    probabilities["fusion_no_direction"] = train_xgb_model(
        "fusion_no_direction",
        np.concatenate((three_train_embed, train_stats[:, no_direction_columns]), axis=1),
        np.concatenate((three_validation_embed, validation_stats[:, no_direction_columns]), axis=1),
        np.concatenate((three_test_embed, test_stats[:, no_direction_columns]), axis=1),
        weighted=True,
        seed_offset=170,
    )

    frame_data: dict[str, object] = {
        "index": split.test_indices,
        "hour_index": [dataset.records[int(index)].hour_index for index in split.test_indices],
        "day_index": [dataset.records[int(index)].day_index for index in split.test_indices],
        "sensor_id": [dataset.records[int(index)].sensor_id for index in split.test_indices],
        "direction": [dataset.records[int(index)].direction for index in split.test_indices],
        "label": test_labels,
    }
    for name, values in probabilities.items():
        _probability_columns(frame_data, name, values)
    pd.DataFrame(frame_data).to_csv(output_dir / "predictions.csv", index=False)

    model_names = (
        "stats_xgb",
        "signal_1dcnn",
        "cwt_single_2dcnn",
        "cwt_three_2dcnn",
        "embedding_xgb",
        "fusion",
    )
    metrics: dict[str, dict[str, object]] = {}
    comparison_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    for name, values in probabilities.items():
        prediction = values.argmax(axis=1)
        metric = classification_metrics(test_labels, prediction)
        metrics[name] = metric
        save_confusion_matrix(test_labels, prediction, output_dir / "figures" / f"confusion_{name}")
        if name in model_names:
            comparison_rows.append(
                {
                    "model": name,
                    "accuracy": metric["accuracy"],
                    "macro_f1": metric["macro_f1"],
                    "weighted_f1": metric["weighted_f1"],
                    "balanced_accuracy": metric["balanced_accuracy"],
                    "training_seconds": durations.get(name, np.nan),
                    "best_epoch_or_iteration": selections.get(name, np.nan),
                }
            )
        for class_name in CLASS_NAMES:
            class_metric = metric["per_class"][class_name]  # type: ignore[index]
            class_rows.append(
                {
                    "model": name,
                    "class": class_name,
                    "precision": class_metric["precision"],
                    "recall": class_metric["recall"],
                    "f1": class_metric["f1-score"],
                    "support": class_metric["support"],
                }
            )
    comparison = pd.DataFrame(comparison_rows).sort_values("macro_f1", ascending=False)
    comparison.to_csv(output_dir / "model_comparison.csv", index=False, float_format="%.6f")
    pd.DataFrame(class_rows).to_csv(output_dir / "class_metrics.csv", index=False, float_format="%.6f")

    ablation_models = {
        "A0_full_three_channel_fusion": "fusion",
        "A1_no_cwt_stats_only": "stats_xgb",
        "A2_no_statistics_embedding_only": "embedding_xgb",
        "A3_single_channel_cwt": "fusion_single_cwt",
        "A4_no_class_weight": "fusion_no_class_weight",
        "A5_per_image_normalization": "fusion_per_image_norm",
        "A6_no_sensor_baseline": "fusion_no_sensor_baseline",
        "A7_no_direction": "fusion_no_direction",
    }
    full_metric = metrics["fusion"]
    ablation_rows: list[dict[str, object]] = []
    for ablation, model_name in ablation_models.items():
        metric = metrics[model_name]
        ablation_rows.append(
            {
                "ablation": ablation,
                "model": model_name,
                "accuracy": metric["accuracy"],
                "macro_f1": metric["macro_f1"],
                "delta_accuracy_vs_full": float(metric["accuracy"]) - float(full_metric["accuracy"]),
                "delta_macro_f1_vs_full": float(metric["macro_f1"]) - float(full_metric["macro_f1"]),
            }
        )
    pd.DataFrame(ablation_rows).to_csv(
        output_dir / "ablation_results.csv", index=False, float_format="%.6f"
    )

    official = (
        len(dataset.records) == config.expected_hours * config.expected_sensors
        and split.train_hours.size == 446
        and split.validation_hours.size == 149
        and split.test_hours.size == 149
    )
    summary: dict[str, object] = {
        "material_passport": {
            "origin_skill": "academic-research-suite/experiment-agent",
            "origin_mode": "run",
            "origin_date": "2026-08-25",
            "verification_status": "ANALYZED" if official else "UNVERIFIED",
            "version_label": "holdout_three_channel_cwt_v1",
        },
        "device": str(device),
        "split": {
            "train_hours": int(split.train_hours.size),
            "validation_hours": int(split.validation_hours.size),
            "test_hours": int(split.test_hours.size),
            "train_samples": int(split.train_indices.size),
            "validation_samples": int(split.validation_indices.size),
            "test_samples": int(split.test_indices.size),
        },
        "models": metrics,
        "best_model_by_accuracy": str(comparison.iloc[0]["model"])
        if comparison.iloc[0]["accuracy"] == comparison["accuracy"].max()
        else str(comparison.sort_values("accuracy", ascending=False).iloc[0]["model"]),
        "best_model_by_macro_f1": str(comparison.iloc[0]["model"]),
        "duration_seconds": time.monotonic() - started,
    }
    write_metrics(summary, output_dir / "metrics_summary.json")

    table_lines = [
        "| Model | Accuracy | Macro-F1 | Balanced accuracy |",
        "|---|---:|---:|---:|",
    ]
    for row in comparison.itertuples(index=False):
        table_lines.append(
            f"| {row.model} | {row.accuracy:.4f} | {row.macro_f1:.4f} | {row.balanced_accuracy:.4f} |"
        )
    result_text = f"""## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run
- Origin Date: 2026-08-25
- Verification Status: {'ANALYZED' if official else 'UNVERIFIED'}
- Version Label: holdout_three_channel_cwt_v1

## Experiment Result

- **ID**: ipc-shm-holdout-60-20-20-three-channel
- **Type**: training
- **Status**: completed
- **Device**: {device}
- **Duration**: {summary['duration_seconds']:.1f} seconds
- **Train/validation/test hours**: {split.train_hours.size}/{split.validation_hours.size}/{split.test_hours.size}

### Model comparison

{chr(10).join(table_lines)}

### Notes

- This is one fixed grouped holdout evaluation, not cross-validation.
- Test data were not used for normalization, early stopping, or model selection.
- Confusion matrices are row-normalized percentages without a count colorbar.
"""
    (output_dir / "EXPERIMENT_RESULT.md").write_text(result_text, encoding="utf-8")
    _append_event(
        heartbeat,
        "run_completed",
        duration_seconds=summary["duration_seconds"],
        best_model_by_macro_f1=summary["best_model_by_macro_f1"],
    )
    return summary
