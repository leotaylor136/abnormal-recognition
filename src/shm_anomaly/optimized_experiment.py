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
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .bam_v2_models import PeakMapCache
from .config import RunConfig
from .constants import CLASS_NAMES, N_CLASSES
from .data import SignalDataset
from .features import BaselineFeatureTransformer, CWTCache, CWTScaler
from .metrics import classification_metrics, grouped_bootstrap_delta, save_confusion_matrix, write_metrics
from .models import CWTMapDataset, fit_xgb, save_xgb
from .single_stack import (
    _StallWatchdog,
    _append,
    _best_tree,
    _check_deadline,
    _fit_cwt_scaler,
    _hours,
    _labels,
    _load_stat_matrix,
    _plot_neural_history,
    _plot_reliability,
    _predict,
    _save_split,
    _save_xgb_history,
    _train_classifier,
    _validate_split,
)
from .single_stack_models import (
    DualResolutionTemporalDataset,
    OptimizedDualResolution1DCNN,
    OptimizedSingleCWT2DCNN,
    TemporalGlobalScaler,
    TemporalRawCache,
    apply_temperature,
    fit_temperature,
    probabilities_to_logits,
)
from .splits import proportional_hour_split, validation_hour_subsplit
from .training import select_device


MODEL_NAMES = (
    "stats_xgb",
    "optimized_1dcnn",
    "single_cwt_64x512_2dcnn",
    "fixed_probability_mean",
    "logits_xgb_fusion",
    "cnn_embedding_stats_xgb",
)


def _fusion_xgb(config: RunConfig, *, seed: int, use_gpu: bool) -> XGBClassifier:
    cfg = config.single_stacking
    return XGBClassifier(
        objective="multi:softprob",
        num_class=N_CLASSES,
        eval_metric="mlogloss",
        tree_method="hist",
        device="cuda" if use_gpu else "cpu",
        random_state=seed,
        n_jobs=-1,
        n_estimators=cfg.stacking_n_estimators,
        max_depth=cfg.stacking_max_depth,
        learning_rate=cfg.stacking_learning_rate,
        subsample=cfg.stacking_subsample,
        colsample_bytree=cfg.stacking_colsample_bytree,
        reg_alpha=cfg.stacking_reg_alpha,
        reg_lambda=cfg.stacking_reg_lambda,
        min_child_weight=5.0,
        early_stopping_rounds=cfg.stacking_early_stopping_rounds,
    )


def _fit_fusion(
    name: str,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    config: RunConfig,
    *,
    seed: int,
    use_gpu: bool,
    output_dir: Path,
) -> XGBClassifier:
    model = _fusion_xgb(config, seed=seed, use_gpu=use_gpu)
    model.fit(
        train_features,
        train_labels,
        sample_weight=compute_sample_weight("balanced", train_labels),
        eval_set=[(train_features, train_labels), (validation_features, validation_labels)],
        verbose=False,
    )
    save_xgb(model, output_dir / "models" / f"{name}.json")
    _save_xgb_history(
        model,
        output_dir / "logs" / f"{name}_history.csv",
        output_dir / "figures" / f"training_{name}.png",
        name,
    )
    return model


def _save_importance(
    name: str,
    model: XGBClassifier,
    feature_names: tuple[str, ...],
    feature_groups: tuple[str, ...],
    output_dir: Path,
) -> None:
    frame = pd.DataFrame(
        {"feature": feature_names, "group": feature_groups, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    frame.to_csv(output_dir / f"{name}_feature_importance.csv", index=False)
    frame.groupby("group", as_index=False)["importance"].sum().sort_values(
        "importance", ascending=False
    ).to_csv(output_dir / f"{name}_feature_group_importance.csv", index=False)
    top = frame.head(25).sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top["feature"], top["importance"], color="#4c78a8")
    ax.set(xlabel="Gain importance", title=f"{name}: top feature importance")
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / f"importance_{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _outputs(
    dataset: SignalDataset,
    indices: np.ndarray,
    labels: np.ndarray,
    probabilities: dict[str, np.ndarray],
    output_dir: Path,
) -> dict[str, dict[str, object]]:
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
    metrics_by_model: dict[str, dict[str, object]] = {}
    for name in MODEL_NAMES:
        prediction = probabilities[name].argmax(axis=1)
        metrics = classification_metrics(labels, prediction)
        metrics_by_model[name] = metrics
        comparison_rows.append(
            {"model": name, **{key: metrics[key] for key in ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy")}}
        )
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
        save_confusion_matrix(labels, prediction, output_dir / "figures" / f"confusion_{name}")
    pd.DataFrame(comparison_rows).sort_values("macro_f1", ascending=False).to_csv(
        output_dir / "model_comparison.csv", index=False, float_format="%.6f"
    )
    pd.DataFrame(class_rows).to_csv(output_dir / "class_metrics.csv", index=False, float_format="%.6f")
    pd.DataFrame(prediction_rows).to_csv(output_dir / "predictions.csv", index=False)
    return metrics_by_model


def _feature_blocks(
    temporal_probability: np.ndarray,
    temporal_embedding: np.ndarray,
    cwt_probability: np.ndarray,
    cwt_embedding: np.ndarray,
    stats_probability: np.ndarray,
    stats_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    temporal_logits = probabilities_to_logits(temporal_probability)
    cwt_logits = probabilities_to_logits(cwt_probability)
    stats_logits = probabilities_to_logits(stats_probability)
    logits = np.concatenate((stats_logits, temporal_logits, cwt_logits), axis=1).astype(np.float32)
    full = np.concatenate(
        (temporal_embedding, temporal_logits, cwt_embedding, cwt_logits, stats_features), axis=1
    ).astype(np.float32)
    if logits.shape[1] != 21 or full.shape[1] != 104:
        raise AssertionError(f"Unexpected optimized fusion dimensions: logits={logits.shape}, full={full.shape}")
    if not np.isfinite(logits).all() or not np.isfinite(full).all():
        raise AssertionError("Fusion features contain NaN or Inf")
    return logits, full


def run_optimized_single_cwt_xgb(
    dataset: SignalDataset,
    config: RunConfig,
    output_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    for child in ("figures", "logs", "models"):
        (output_dir / child).mkdir()
    cache_root = Path(cache_dir) if cache_dir is not None else output_dir / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    heartbeat = output_dir / "metrics.jsonl"
    heartbeat.write_text("", encoding="utf-8")
    started = time.monotonic()
    deadline = started + config.hard_timeout_hours * 3600.0
    device = select_device()
    cfg = config.single_stacking
    resume_root = Path(resume_from) if resume_from is not None else None
    _append(heartbeat, "run_started", device=str(device), version="optimized_single_cwt_cnn_xgb_v1")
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
    _save_split(dataset, split, validation, output_dir / "split_assignments.csv")
    (output_dir / "config_snapshot.json").write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    train_indices = split.train_indices
    base_indices = validation.base_select_indices
    fusion_indices = validation.fusion_fit_indices
    train_labels = _labels(dataset, train_indices)
    base_labels = _labels(dataset, base_indices)
    fusion_labels = _labels(dataset, fusion_indices)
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
    if resume_root is not None and (resume_root / "models" / "temporal_scaler.json").exists():
        raw_scaler = json.loads((resume_root / "models" / "temporal_scaler.json").read_text(encoding="utf-8"))
        temporal_scaler = TemporalGlobalScaler(
            center=float(raw_scaler["center"]),
            scale=float(raw_scaler["scale"]),
            fit_indices=tuple(int(value) for value in raw_scaler["fit_indices"]),
        )
    else:
        temporal_scaler = TemporalGlobalScaler.fit(
            dataset, train_indices, raw_cache, max_signals=cfg.scaler_sample_size, seed=config.split.seed
        )
    (output_dir / "models" / "temporal_scaler.json").write_text(
        json.dumps(temporal_scaler.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if resume_root is not None and (resume_root / "models" / "cwt_scaler.json").exists():
        raw_cwt_scaler = json.loads((resume_root / "models" / "cwt_scaler.json").read_text(encoding="utf-8"))
        cwt_scaler = CWTScaler(low=float(raw_cwt_scaler["low"]), high=float(raw_cwt_scaler["high"]))
    else:
        cwt_scaler = _fit_cwt_scaler(dataset, train_indices, cwt_cache, config, seed=config.split.seed)
    (output_dir / "models" / "cwt_scaler.json").write_text(
        json.dumps(asdict(cwt_scaler), indent=2), encoding="utf-8"
    )
    if resume_root is not None and (resume_root / "models" / "stat_transformer.joblib").exists():
        stat_transformer = joblib.load(resume_root / "models" / "stat_transformer.joblib")
    else:
        stat_transformer = BaselineFeatureTransformer.fit(stat_matrix[train_indices], train_indices, dataset)
    joblib.dump(stat_transformer, output_dir / "models" / "stat_transformer.joblib")

    temporal_train = DualResolutionTemporalDataset(dataset, train_indices, raw_cache, peak_cache, temporal_scaler)
    temporal_base = DualResolutionTemporalDataset(dataset, base_indices, raw_cache, peak_cache, temporal_scaler)
    temporal_fusion = DualResolutionTemporalDataset(dataset, fusion_indices, raw_cache, peak_cache, temporal_scaler)
    cwt_train = CWTMapDataset(dataset, train_indices, cwt_cache, cwt_scaler)
    cwt_base = CWTMapDataset(dataset, base_indices, cwt_cache, cwt_scaler)
    cwt_fusion = CWTMapDataset(dataset, fusion_indices, cwt_cache, cwt_scaler)

    resume_temporal = resume_root / "models" / "optimized_1dcnn.pt" if resume_root is not None else None
    if resume_temporal is not None and resume_temporal.exists():
        temporal_checkpoint = torch.load(resume_temporal, map_location=device, weights_only=False)
        if not np.array_equal(np.asarray(temporal_checkpoint["train_indices"]), train_indices):
            raise AssertionError("Resume temporal checkpoint uses a different training split")
        temporal_model = OptimizedDualResolution1DCNN(cfg.embedding_dim, cfg.dropout).to(device)
        temporal_model.load_state_dict(temporal_checkpoint["state_dict"])
        temporal_result = {
            "best_epoch": int(temporal_checkpoint["best_epoch"]),
            "best_macro_f1": float(temporal_checkpoint["best_macro_f1"]),
            "duration_seconds": 0.0,
        }
        torch.save(temporal_checkpoint, output_dir / "models" / "optimized_1dcnn.pt")
        source_log = resume_root / "logs" / "optimized_1dcnn_metrics.jsonl"
        if source_log.exists():
            (output_dir / "logs" / "optimized_1dcnn_metrics.jsonl").write_text(
                source_log.read_text(encoding="utf-8"), encoding="utf-8"
            )
        _append(heartbeat, "temporal_checkpoint_resumed", best_epoch=temporal_result["best_epoch"])
    else:
        temporal_result = _train_classifier(
            OptimizedDualResolution1DCNN(cfg.embedding_dim, cfg.dropout),
            temporal_train,
            train_labels,
            config,
            device=device,
            log_path=output_dir / "logs" / "optimized_1dcnn_metrics.jsonl",
            checkpoint_path=output_dir / "models" / "optimized_1dcnn.pt",
            seed=config.split.seed + 10,
            validation_dataset=temporal_base,
            deadline=deadline,
        )
        temporal_model = temporal_result.pop("model")
    _plot_neural_history(
        output_dir / "logs" / "optimized_1dcnn_metrics.jsonl",
        output_dir / "figures" / "training_optimized_1dcnn.png",
        "Optimized multi-resolution 1D-CNN",
    )
    _append(heartbeat, "temporal_training_completed", best_epoch=temporal_result["best_epoch"])

    resume_cwt = resume_root / "models" / "single_cwt_64x512_2dcnn.pt" if resume_root is not None else None
    if resume_cwt is not None and resume_cwt.exists():
        cwt_checkpoint = torch.load(resume_cwt, map_location=device, weights_only=False)
        if not np.array_equal(np.asarray(cwt_checkpoint["train_indices"]), train_indices):
            raise AssertionError("Resume CWT checkpoint uses a different training split")
        cwt_model = OptimizedSingleCWT2DCNN(cfg.embedding_dim, cfg.dropout).to(device)
        cwt_model.load_state_dict(cwt_checkpoint["state_dict"])
        cwt_result = {
            "best_epoch": int(cwt_checkpoint["best_epoch"]),
            "best_macro_f1": float(cwt_checkpoint["best_macro_f1"]),
            "duration_seconds": 0.0,
        }
        torch.save(cwt_checkpoint, output_dir / "models" / "single_cwt_64x512_2dcnn.pt")
        source_log = resume_root / "logs" / "single_cwt_64x512_metrics.jsonl"
        if source_log.exists():
            (output_dir / "logs" / "single_cwt_64x512_metrics.jsonl").write_text(
                source_log.read_text(encoding="utf-8"), encoding="utf-8"
            )
        _append(heartbeat, "cwt_checkpoint_resumed", best_epoch=cwt_result["best_epoch"])
    else:
        cwt_result = _train_classifier(
            OptimizedSingleCWT2DCNN(cfg.embedding_dim, cfg.dropout),
            cwt_train,
            train_labels,
            config,
            device=device,
            log_path=output_dir / "logs" / "single_cwt_64x512_metrics.jsonl",
            checkpoint_path=output_dir / "models" / "single_cwt_64x512_2dcnn.pt",
            seed=config.split.seed + 20,
            validation_dataset=cwt_base,
            deadline=deadline,
        )
        cwt_model = cwt_result.pop("model")
    _plot_neural_history(
        output_dir / "logs" / "single_cwt_64x512_metrics.jsonl",
        output_dir / "figures" / "training_single_cwt_64x512_2dcnn.png",
        "Single-channel 64x512 CWT 2D-CNN",
    )
    _append(heartbeat, "cwt_training_completed", best_epoch=cwt_result["best_epoch"])

    train_stats = stat_transformer.transform(stat_matrix[train_indices], train_indices, dataset)
    base_stats = stat_transformer.transform(stat_matrix[base_indices], base_indices, dataset)
    fusion_stats = stat_transformer.transform(stat_matrix[fusion_indices], fusion_indices, dataset)
    if train_stats.shape[1] != 26:
        raise AssertionError(f"Expected 26 statistics features, found {train_stats.shape[1]}")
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
    save_xgb(stats_model, output_dir / "models" / "stats_xgb.json")
    _save_xgb_history(
        stats_model,
        output_dir / "logs" / "stats_xgb_history.csv",
        output_dir / "figures" / "training_stats_xgb.png",
        "Statistics XGBoost",
    )

    temporal_base_probability, _, aligned = _predict(
        temporal_model, temporal_base, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers
    )
    if not np.array_equal(aligned, base_labels):
        raise AssertionError("Temporal base labels are misaligned")
    cwt_base_probability, _, aligned = _predict(
        cwt_model, cwt_base, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers
    )
    if not np.array_equal(aligned, base_labels):
        raise AssertionError("CWT base labels are misaligned")
    temperatures = {
        "stats": fit_temperature(stats_model.predict_proba(base_stats), base_labels),
        "temporal": fit_temperature(temporal_base_probability, base_labels),
        "cwt": fit_temperature(cwt_base_probability, base_labels),
    }
    (output_dir / "models" / "temperatures.json").write_text(
        json.dumps(temperatures, indent=2), encoding="utf-8"
    )

    temporal_train_probability, temporal_train_embedding, aligned = _predict(
        temporal_model, temporal_train, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers
    )
    if not np.array_equal(aligned, train_labels):
        raise AssertionError("Temporal train features are misaligned")
    cwt_train_probability, cwt_train_embedding, aligned = _predict(
        cwt_model, cwt_train, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers
    )
    if not np.array_equal(aligned, train_labels):
        raise AssertionError("CWT train features are misaligned")
    temporal_fusion_probability, temporal_fusion_embedding, aligned = _predict(
        temporal_model, temporal_fusion, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers
    )
    if not np.array_equal(aligned, fusion_labels):
        raise AssertionError("Temporal fusion features are misaligned")
    cwt_fusion_probability, cwt_fusion_embedding, aligned = _predict(
        cwt_model, cwt_fusion, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers
    )
    if not np.array_equal(aligned, fusion_labels):
        raise AssertionError("CWT fusion features are misaligned")

    stats_train_probability = stats_model.predict_proba(train_stats)
    stats_fusion_probability = stats_model.predict_proba(fusion_stats)
    train_logits, train_full = _feature_blocks(
        temporal_train_probability,
        temporal_train_embedding,
        cwt_train_probability,
        cwt_train_embedding,
        stats_train_probability,
        train_stats,
    )
    fusion_logits, fusion_full = _feature_blocks(
        temporal_fusion_probability,
        temporal_fusion_embedding,
        cwt_fusion_probability,
        cwt_fusion_embedding,
        stats_fusion_probability,
        fusion_stats,
    )
    logits_model = _fit_fusion(
        "logits_xgb_fusion",
        train_logits,
        train_labels,
        fusion_logits,
        fusion_labels,
        config,
        seed=config.split.seed + 40,
        use_gpu=device.type == "cuda",
        output_dir=output_dir,
    )
    full_model = _fit_fusion(
        "cnn_embedding_stats_xgb",
        train_full,
        train_labels,
        fusion_full,
        fusion_labels,
        config,
        seed=config.split.seed + 50,
        use_gpu=device.type == "cuda",
        output_dir=output_dir,
    )
    _append(
        heartbeat,
        "model_selection_frozen",
        temporal_best_epoch=temporal_result["best_epoch"],
        cwt_best_epoch=cwt_result["best_epoch"],
        logits_best_tree=_best_tree(logits_model, cfg.stacking_n_estimators),
        full_best_tree=_best_tree(full_model, cfg.stacking_n_estimators),
    )

    temporal_names = tuple(f"temporal_embedding_{index:02d}" for index in range(cfg.embedding_dim))
    cwt_names = tuple(f"cwt_embedding_{index:02d}" for index in range(cfg.embedding_dim))
    temporal_logit_names = tuple(f"temporal_logit_{name}" for name in CLASS_NAMES)
    cwt_logit_names = tuple(f"cwt_logit_{name}" for name in CLASS_NAMES)
    stats_logit_names = tuple(f"stats_logit_{name}" for name in CLASS_NAMES)
    stat_names = tuple(stat_transformer.output_feature_names)
    _save_importance(
        "logits_xgb_fusion",
        logits_model,
        stats_logit_names + temporal_logit_names + cwt_logit_names,
        ("statistics_logits",) * 7 + ("temporal_logits",) * 7 + ("cwt_logits",) * 7,
        output_dir,
    )
    _save_importance(
        "cnn_embedding_stats_xgb",
        full_model,
        temporal_names + temporal_logit_names + cwt_names + cwt_logit_names + stat_names,
        ("temporal_embedding",) * cfg.embedding_dim
        + ("temporal_logits",) * 7
        + ("cwt_embedding",) * cfg.embedding_dim
        + ("cwt_logits",) * 7
        + ("statistics",) * 26,
        output_dir,
    )

    _check_deadline(deadline, "locked test evaluation")
    _append(heartbeat, "locked_test_started", note="exploratory_reuse_of_previously_seen_partition")
    test_indices = split.test_indices
    test_labels = _labels(dataset, test_indices)
    temporal_test = DualResolutionTemporalDataset(dataset, test_indices, raw_cache, peak_cache, temporal_scaler)
    cwt_test = CWTMapDataset(dataset, test_indices, cwt_cache, cwt_scaler)
    test_stats = stat_transformer.transform(stat_matrix[test_indices], test_indices, dataset)
    temporal_test_probability, temporal_test_embedding, aligned = _predict(
        temporal_model, temporal_test, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers
    )
    if not np.array_equal(aligned, test_labels):
        raise AssertionError("Temporal test predictions are misaligned")
    cwt_test_probability, cwt_test_embedding, aligned = _predict(
        cwt_model, cwt_test, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers
    )
    if not np.array_equal(aligned, test_labels):
        raise AssertionError("CWT test predictions are misaligned")
    stats_test_probability = apply_temperature(stats_model.predict_proba(test_stats), temperatures["stats"])
    temporal_test_calibrated = apply_temperature(temporal_test_probability, temperatures["temporal"])
    cwt_test_calibrated = apply_temperature(cwt_test_probability, temperatures["cwt"])
    test_logits, test_full = _feature_blocks(
        temporal_test_probability,
        temporal_test_embedding,
        cwt_test_probability,
        cwt_test_embedding,
        stats_model.predict_proba(test_stats),
        test_stats,
    )
    probabilities = {
        "stats_xgb": stats_test_probability,
        "optimized_1dcnn": temporal_test_calibrated,
        "single_cwt_64x512_2dcnn": cwt_test_calibrated,
        "fixed_probability_mean": (stats_test_probability + temporal_test_calibrated + cwt_test_calibrated) / 3.0,
        "logits_xgb_fusion": logits_model.predict_proba(test_logits),
        "cnn_embedding_stats_xgb": full_model.predict_proba(test_full),
    }
    metric_map = _outputs(dataset, test_indices, test_labels, probabilities, output_dir)
    _plot_reliability(test_labels, probabilities, output_dir / "figures" / "reliability_diagram.png")

    stats_prediction = probabilities["stats_xgb"].argmax(axis=1)
    bootstrap_rows = []
    for offset, candidate in enumerate(("fixed_probability_mean", "logits_xgb_fusion", "cnn_embedding_stats_xgb")):
        delta = grouped_bootstrap_delta(
            test_labels,
            probabilities[candidate].argmax(axis=1),
            stats_prediction,
            _hours(dataset, test_indices),
            iterations=cfg.bootstrap_iterations,
            seed=config.split.seed + 1000 + offset,
        )
        bootstrap_rows.append(
            {"comparison": f"{candidate}_minus_stats_xgb", "baseline": "stats_xgb", "candidate": candidate, **delta}
        )
    pd.DataFrame(bootstrap_rows).to_csv(output_dir / "bootstrap_comparison.csv", index=False)

    best_accuracy = max(MODEL_NAMES, key=lambda name: float(metric_map[name]["accuracy"]))
    best_macro = max(MODEL_NAMES, key=lambda name: float(metric_map[name]["macro_f1"]))
    summary: dict[str, object] = {
        "material_passport": {
            "origin_skill": "academic-research-suite/experiment-agent",
            "origin_mode": "run",
            "origin_date": "2026-08-27",
            "verification_status": "ANALYZED",
            "version_label": "optimized_single_cwt_cnn_xgb_v1",
        },
        "status": "completed_exploratory_test_reuse",
        "device": str(device),
        "cwt_shape": [1, config.cwt.n_scales, config.cwt.output_width],
        "feature_dimensions": {"logits_xgb_fusion": 21, "cnn_embedding_stats_xgb": 104},
        "selection": {
            "temporal_best_epoch": temporal_result["best_epoch"],
            "cwt_best_epoch": cwt_result["best_epoch"],
            "stats_best_tree": _best_tree(stats_model, config.xgb.n_estimators),
            "logits_best_tree": _best_tree(logits_model, cfg.stacking_n_estimators),
            "full_best_tree": _best_tree(full_model, cfg.stacking_n_estimators),
            "temperatures": temperatures,
        },
        "models": metric_map,
        "best_by_accuracy": best_accuracy,
        "best_by_macro_f1": best_macro,
        "duration_seconds": time.monotonic() - started,
        "note": "The test partition was previously inspected; this architecture run is exploratory, not confirmatory.",
    }
    write_metrics(summary, output_dir / "metrics_summary.json")
    comparison = pd.read_csv(output_dir / "model_comparison.csv")
    table = ["| Model | Accuracy | Macro-F1 | Balanced accuracy |", "|---|---:|---:|---:|"]
    for row in comparison.itertuples(index=False):
        table.append(f"| {row.model} | {row.accuracy:.4f} | {row.macro_f1:.4f} | {row.balanced_accuracy:.4f} |")
    (output_dir / "EXPERIMENT_RESULT.md").write_text(
        "## Material Passport\n\n"
        "- Origin Skill: academic-research-suite / experiment-agent\n"
        "- Origin Mode: run\n- Origin Date: 2026-08-27\n"
        "- Verification Status: ANALYZED\n- Version Label: optimized_single_cwt_cnn_xgb_v1\n\n"
        "## Experiment Result\n\n"
        f"- Status: completed exploratory run\n- Device: {device}\n"
        f"- CWT input: one channel, 1×{config.cwt.n_scales}×{config.cwt.output_width}\n"
        "- Final fusion: 32D 1D-CNN embedding + 7 temporal logits + 32D CWT embedding + 7 CWT logits + 26 statistical features.\n"
        "- Sensor identifiers are metadata only and are absent from every classifier input.\n\n"
        "### Model comparison\n\n" + "\n".join(table) + "\n\n"
        f"Best by accuracy: **{best_accuracy}**. Best by macro-F1: **{best_macro}**.\n\n"
        "The test partition had been inspected by earlier experiments, so this result must not be presented as an independent confirmatory evaluation.\n",
        encoding="utf-8",
    )
    _append(heartbeat, "run_completed", duration_seconds=summary["duration_seconds"])
    watchdog.stop()
    return summary
