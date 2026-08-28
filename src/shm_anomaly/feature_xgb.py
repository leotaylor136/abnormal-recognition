from __future__ import annotations

import json
import time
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
from .features import CWTCache, CWTScaler
from .metrics import classification_metrics, grouped_bootstrap_delta, save_confusion_matrix, write_metrics
from .models import CWTMapDataset
from .single_stack import _predict
from .single_stack_models import (
    DualResolution1DCNN,
    DualResolutionTemporalDataset,
    FrequencyPreservingCWT2DCNN,
    TemporalGlobalScaler,
    TemporalRawCache,
)
from .splits import validation_hour_subsplit
from .training import select_device


MODEL_NAMES = (
    "stats_xgb",
    "fixed_probability_mean",
    "cnn_embedding_xgb",
    "cnn_stats_embedding_xgb",
)


def _append(path: Path, event: str, **values: object) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": event, "time": time.time(), **values}, ensure_ascii=False) + "\n")


def _labels(dataset: SignalDataset, indices: np.ndarray) -> np.ndarray:
    return np.asarray([dataset.records[int(index)].label for index in indices], dtype=np.int64)


def _hours(dataset: SignalDataset, indices: np.ndarray) -> np.ndarray:
    return np.asarray([dataset.records[int(index)].hour_index for index in indices], dtype=np.int64)


def _load_indices(base_run_dir: Path, dataset: SignalDataset) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(base_run_dir / "split_assignments.csv")
    if frame.shape[0] != len(dataset.records) or not frame["index"].is_unique:
        raise ValueError("Base split assignments do not match the current dataset")
    for row in frame.itertuples(index=False):
        record = dataset.records[int(row.index)]
        if record.hour_index != int(row.hour_index) or record.label != int(row.label):
            raise ValueError("Base split metadata differs from the current dataset")
    fusion = frame.loc[frame["validation_role"] == "fusion_select", "index"].to_numpy(dtype=np.int64)
    test = frame.loc[frame["partition"] == "test", "index"].to_numpy(dtype=np.int64)
    if fusion.size == 0 or test.size == 0:
        raise ValueError("Base run lacks fusion-select or test samples")
    if set(_hours(dataset, fusion).tolist()) & set(_hours(dataset, test).tolist()):
        raise AssertionError("Hour leakage between fusion-select and test")
    return fusion, test


def _load_models_and_datasets(
    dataset: SignalDataset,
    config: RunConfig,
    base_run_dir: Path,
    cache_root: Path,
    fusion_indices: np.ndarray,
    test_indices: np.ndarray,
    device: torch.device,
):
    cfg = config.single_stacking
    temporal_scaler_raw = json.loads((base_run_dir / "models" / "temporal_scaler.json").read_text(encoding="utf-8"))
    temporal_scaler = TemporalGlobalScaler(
        center=float(temporal_scaler_raw["center"]),
        scale=float(temporal_scaler_raw["scale"]),
        fit_indices=tuple(int(value) for value in temporal_scaler_raw["fit_indices"]),
    )
    cwt_scaler_raw = json.loads((base_run_dir / "models" / "cwt_scaler.json").read_text(encoding="utf-8"))
    cwt_scaler = CWTScaler(float(cwt_scaler_raw["low"]), float(cwt_scaler_raw["high"]))
    temporal_model = DualResolution1DCNN(cfg.embedding_dim, cfg.dropout).to(device)
    temporal_checkpoint = torch.load(base_run_dir / "models" / "temporal_1dcnn.pt", map_location=device, weights_only=False)
    temporal_model.load_state_dict(temporal_checkpoint["state_dict"])
    cwt_model = FrequencyPreservingCWT2DCNN(cfg.embedding_dim, cfg.dropout).to(device)
    cwt_checkpoint = torch.load(base_run_dir / "models" / "single_cwt_2dcnn.pt", map_location=device, weights_only=False)
    cwt_model.load_state_dict(cwt_checkpoint["state_dict"])
    raw_cache = TemporalRawCache(cache_root, cfg.temporal_length)
    peak_cache = PeakMapCache(cache_root, cfg.peak_segments)
    cwt_cache = CWTCache(cache_root, config.cwt)
    return (
        temporal_model,
        cwt_model,
        DualResolutionTemporalDataset(dataset, fusion_indices, raw_cache, peak_cache, temporal_scaler),
        DualResolutionTemporalDataset(dataset, test_indices, raw_cache, peak_cache, temporal_scaler),
        CWTMapDataset(dataset, fusion_indices, cwt_cache, cwt_scaler),
        CWTMapDataset(dataset, test_indices, cwt_cache, cwt_scaler),
        temporal_checkpoint,
        cwt_checkpoint,
    )


def _build_xgb(config: RunConfig, *, n_estimators: int, use_gpu: bool, early_stopping: bool, seed: int) -> XGBClassifier:
    cfg = config.single_stacking
    parameters: dict[str, object] = {
        "objective": "multi:softprob",
        "num_class": N_CLASSES,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "device": "cuda" if use_gpu else "cpu",
        "random_state": seed,
        "n_jobs": -1,
        "n_estimators": int(n_estimators),
        "max_depth": cfg.stacking_max_depth,
        "learning_rate": cfg.stacking_learning_rate,
        "subsample": cfg.stacking_subsample,
        "colsample_bytree": cfg.stacking_colsample_bytree,
        "reg_alpha": cfg.stacking_reg_alpha,
        "reg_lambda": cfg.stacking_reg_lambda,
        "min_child_weight": 1.0,
    }
    if early_stopping:
        parameters["early_stopping_rounds"] = cfg.stacking_early_stopping_rounds
    return XGBClassifier(**parameters)


def _fit_feature_model(
    name: str,
    all_features: np.ndarray,
    labels: np.ndarray,
    fit_positions: np.ndarray,
    select_positions: np.ndarray,
    config: RunConfig,
    *,
    use_gpu: bool,
    seed: int,
    output_dir: Path,
) -> tuple[XGBClassifier, int]:
    selector = _build_xgb(
        config,
        n_estimators=config.single_stacking.stacking_n_estimators,
        use_gpu=use_gpu,
        early_stopping=True,
        seed=seed,
    )
    selector.fit(
        all_features[fit_positions],
        labels[fit_positions],
        sample_weight=compute_sample_weight("balanced", labels[fit_positions]),
        eval_set=[
            (all_features[fit_positions], labels[fit_positions]),
            (all_features[select_positions], labels[select_positions]),
        ],
        verbose=False,
    )
    best_tree = int(getattr(selector, "best_iteration", config.single_stacking.stacking_n_estimators - 1)) + 1
    result = selector.evals_result()
    history = pd.DataFrame(
        {
            "iteration": np.arange(len(result["validation_0"]["mlogloss"])) + 1,
            "feature_fit_mlogloss": result["validation_0"]["mlogloss"],
            "feature_select_mlogloss": result["validation_1"]["mlogloss"],
        }
    )
    history.to_csv(output_dir / "logs" / f"{name}_history.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history["iteration"], history["feature_fit_mlogloss"], label="feature fit")
    ax.plot(history["iteration"], history["feature_select_mlogloss"], label="feature select")
    ax.axvline(best_tree, color="black", linestyle="--", linewidth=1, label=f"best tree={best_tree}")
    ax.set(xlabel="Tree", ylabel="Multiclass log loss", title=f"{name} learning curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / f"training_{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    final_model = _build_xgb(config, n_estimators=best_tree, use_gpu=use_gpu, early_stopping=False, seed=seed)
    final_model.fit(
        all_features,
        labels,
        sample_weight=compute_sample_weight("balanced", labels),
        verbose=False,
    )
    final_model.save_model(output_dir / "models" / f"{name}.json")
    return final_model, best_tree


def _feature_importance(
    name: str,
    model: XGBClassifier,
    feature_names: tuple[str, ...],
    groups: tuple[str, ...],
    output_dir: Path,
) -> None:
    frame = pd.DataFrame(
        {"feature": feature_names, "group": groups, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    frame.to_csv(output_dir / f"{name}_feature_importance.csv", index=False)
    summary = frame.groupby("group", as_index=False)["importance"].sum().sort_values("importance", ascending=False)
    summary.to_csv(output_dir / f"{name}_feature_group_importance.csv", index=False)
    top = frame.head(25).sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top["feature"], top["importance"], color="#4c78a8")
    ax.set(xlabel="Gain importance", title=f"{name}: top feature importance")
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / f"importance_{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_feature_xgb(
    dataset: SignalDataset,
    config: RunConfig,
    base_run_dir: str | Path,
    output_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, object]:
    base_run_dir = Path(base_run_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    for child in ("figures", "logs", "models"):
        (output_dir / child).mkdir()
    heartbeat = output_dir / "metrics.jsonl"
    heartbeat.write_text("", encoding="utf-8")
    started = time.monotonic()
    device = select_device()
    _append(heartbeat, "run_started", device=str(device), status="exploratory_test_reuse")
    fusion_indices, test_indices = _load_indices(base_run_dir, dataset)
    cache_root = Path(cache_dir) if cache_dir is not None else base_run_dir / "cache"
    bundle = _load_models_and_datasets(
        dataset, config, base_run_dir, cache_root, fusion_indices, test_indices, device
    )
    temporal_model, cwt_model, temporal_fusion, temporal_test, cwt_fusion, cwt_test, temporal_ckpt, cwt_ckpt = bundle
    cfg = config.single_stacking
    temporal_fusion_probability, temporal_fusion_embedding, aligned = _predict(
        temporal_model, temporal_fusion, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers
    )
    fusion_labels = _labels(dataset, fusion_indices)
    if not np.array_equal(aligned, fusion_labels):
        raise AssertionError("Fusion-select temporal embeddings are misaligned")
    cwt_fusion_probability, cwt_fusion_embedding, aligned = _predict(
        cwt_model, cwt_fusion, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers
    )
    if not np.array_equal(aligned, fusion_labels):
        raise AssertionError("Fusion-select CWT embeddings are misaligned")
    embedding_dim = int(cfg.embedding_dim)
    if temporal_fusion_embedding.shape[1] != embedding_dim or cwt_fusion_embedding.shape[1] != embedding_dim:
        raise AssertionError("CNN checkpoint embedding dimensions differ from the active configuration")

    stat_transformer = joblib.load(base_run_dir / "models" / "stat_transformer.joblib")
    stat_path = cache_root / f"stat-features-v1-{len(dataset.records)}.npy"
    if not stat_path.exists():
        fallback = cache_root / "stat-matrix-v1-f32.npy"
        stat_path = fallback if fallback.exists() else stat_path
    stat_matrix = np.load(stat_path, allow_pickle=False).astype(np.float32)
    fusion_stats = stat_transformer.transform(stat_matrix[fusion_indices], fusion_indices, dataset)
    test_stats = stat_transformer.transform(stat_matrix[test_indices], test_indices, dataset)
    if fusion_stats.shape[1] != 26:
        raise AssertionError(f"Expected 26 statistical features, found {fusion_stats.shape[1]}")

    unique_fusion_hours = np.unique(_hours(dataset, fusion_indices))
    if unique_fusion_hours.size >= 4:
        feature_split = validation_hour_subsplit(
            fusion_indices,
            dataset.records,
            base_hours=int(round(unique_fusion_hours.size * 0.70)),
            seed=config.split.seed + 2000,
            search_iterations=cfg.validation_split_search_iterations,
            balance_sensor_classes=True,
        )
        row_lookup = {int(index): row for row, index in enumerate(fusion_indices)}
        fit_positions = np.asarray([row_lookup[int(index)] for index in feature_split.base_select_indices], dtype=np.int64)
        select_positions = np.asarray([row_lookup[int(index)] for index in feature_split.fusion_fit_indices], dtype=np.int64)
    else:
        base_frame = pd.read_csv(base_run_dir / "split_assignments.csv")
        base_indices = base_frame.loc[base_frame["validation_role"] == "base_select", "index"].to_numpy(dtype=np.int64)
        fit_positions = np.arange(fusion_indices.size, dtype=np.int64)
        select_positions = fit_positions.copy()
        _append(heartbeat, "small_smoke_selection_fallback", base_select_samples=int(base_indices.size))

    cnn_features = np.concatenate((temporal_fusion_embedding, cwt_fusion_embedding), axis=1).astype(np.float32)
    cnn_stats_features = np.concatenate((cnn_features, fusion_stats), axis=1).astype(np.float32)
    cnn_dimension = 2 * embedding_dim
    cnn_stats_dimension = cnn_dimension + 26
    if cnn_features.shape[1] != cnn_dimension or cnn_stats_features.shape[1] != cnn_stats_dimension:
        raise AssertionError("Unexpected feature fusion dimensionality")
    cnn_model, cnn_best_tree = _fit_feature_model(
        "cnn_embedding_xgb",
        cnn_features,
        fusion_labels,
        fit_positions,
        select_positions,
        config,
        use_gpu=device.type == "cuda",
        seed=config.split.seed + 2100,
        output_dir=output_dir,
    )
    cnn_stats_model, cnn_stats_best_tree = _fit_feature_model(
        "cnn_stats_embedding_xgb",
        cnn_stats_features,
        fusion_labels,
        fit_positions,
        select_positions,
        config,
        use_gpu=device.type == "cuda",
        seed=config.split.seed + 2200,
        output_dir=output_dir,
    )
    _append(
        heartbeat,
        "models_frozen",
        cnn_best_tree=cnn_best_tree,
        cnn_stats_best_tree=cnn_stats_best_tree,
    )

    temporal_test_probability, temporal_test_embedding, aligned = _predict(
        temporal_model, temporal_test, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers
    )
    test_labels = _labels(dataset, test_indices)
    if not np.array_equal(aligned, test_labels):
        raise AssertionError("Test temporal embeddings are misaligned")
    cwt_test_probability, cwt_test_embedding, aligned = _predict(
        cwt_model, cwt_test, batch_size=cfg.batch_size, device=device, num_workers=cfg.num_workers
    )
    if not np.array_equal(aligned, test_labels):
        raise AssertionError("Test CWT embeddings are misaligned")
    test_cnn_features = np.concatenate((temporal_test_embedding, cwt_test_embedding), axis=1).astype(np.float32)
    test_cnn_stats_features = np.concatenate((test_cnn_features, test_stats), axis=1).astype(np.float32)
    old_predictions = pd.read_csv(base_run_dir / "predictions.csv").set_index("index").loc[test_indices]
    if not np.array_equal(old_predictions["label"].to_numpy(dtype=np.int64), test_labels):
        raise AssertionError("Base predictions do not align with locked test labels")

    def old_probability(name: str) -> np.ndarray:
        return old_predictions[[f"{name}_prob_{class_name}" for class_name in CLASS_NAMES]].to_numpy(dtype=np.float32)

    probabilities = {
        "stats_xgb": old_probability("stats_xgb"),
        "fixed_probability_mean": old_probability("fixed_probability_mean"),
        "cnn_embedding_xgb": cnn_model.predict_proba(test_cnn_features),
        "cnn_stats_embedding_xgb": cnn_stats_model.predict_proba(test_cnn_stats_features),
    }
    metric_map: dict[str, dict[str, object]] = {}
    comparison_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    prediction_output: dict[str, object] = {
        "index": test_indices,
        "hour_index": _hours(dataset, test_indices),
        "label": test_labels,
    }
    for name in MODEL_NAMES:
        prediction = probabilities[name].argmax(axis=1)
        metrics = classification_metrics(test_labels, prediction)
        metric_map[name] = metrics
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
        prediction_output[f"{name}_prediction"] = prediction
        for class_index, class_name in enumerate(CLASS_NAMES):
            prediction_output[f"{name}_prob_{class_name}"] = probabilities[name][:, class_index]
        save_confusion_matrix(test_labels, prediction, output_dir / "figures" / f"confusion_{name}")
    pd.DataFrame(comparison_rows).sort_values("macro_f1", ascending=False).to_csv(
        output_dir / "model_comparison.csv", index=False, float_format="%.6f"
    )
    pd.DataFrame(class_rows).to_csv(output_dir / "class_metrics.csv", index=False, float_format="%.6f")
    pd.DataFrame(prediction_output).to_csv(output_dir / "predictions.csv", index=False)

    temporal_names = tuple(f"temporal_embedding_{index:03d}" for index in range(embedding_dim))
    cwt_names = tuple(f"cwt_embedding_{index:03d}" for index in range(embedding_dim))
    stat_names = tuple(stat_transformer.output_feature_names)
    _feature_importance(
        "cnn_embedding_xgb",
        cnn_model,
        temporal_names + cwt_names,
        ("temporal_1dcnn",) * embedding_dim + ("single_cwt_2dcnn",) * embedding_dim,
        output_dir,
    )
    _feature_importance(
        "cnn_stats_embedding_xgb",
        cnn_stats_model,
        temporal_names + cwt_names + stat_names,
        ("temporal_1dcnn",) * embedding_dim
        + ("single_cwt_2dcnn",) * embedding_dim
        + ("statistics",) * 26,
        output_dir,
    )

    stats_prediction = probabilities["stats_xgb"].argmax(axis=1)
    bootstrap_rows = []
    for offset, candidate in enumerate(("cnn_embedding_xgb", "cnn_stats_embedding_xgb")):
        result = grouped_bootstrap_delta(
            test_labels,
            probabilities[candidate].argmax(axis=1),
            stats_prediction,
            _hours(dataset, test_indices),
            iterations=cfg.bootstrap_iterations,
            seed=config.split.seed + 2300 + offset,
        )
        bootstrap_rows.append(
            {"comparison": f"{candidate}_minus_stats_xgb", "baseline": "stats_xgb", "candidate": candidate, **result}
        )
    pd.DataFrame(bootstrap_rows).to_csv(output_dir / "bootstrap_comparison.csv", index=False)
    pd.DataFrame(
        {
            "partition": ["feature_fit", "feature_select", "locked_test"],
            "samples": [fit_positions.size, select_positions.size, test_indices.size],
            "hours": [
                np.unique(_hours(dataset, fusion_indices[fit_positions])).size,
                np.unique(_hours(dataset, fusion_indices[select_positions])).size,
                np.unique(_hours(dataset, test_indices)).size,
            ],
        }
    ).to_csv(output_dir / "feature_fusion_split.csv", index=False)

    summary: dict[str, object] = {
        "material_passport": {
            "origin_skill": "academic-research-suite/experiment-agent",
            "origin_mode": "run",
            "origin_date": "2026-08-27",
            "verification_status": "ANALYZED",
            "version_label": "single_cwt_feature_xgb_exploratory_v1",
        },
        "status": "completed_exploratory_test_reuse",
        "device": str(device),
        "feature_dimensions": {
            "cnn_embedding_xgb": cnn_dimension,
            "cnn_stats_embedding_xgb": cnn_stats_dimension,
        },
        "selection": {
            "temporal_checkpoint_epoch": int(temporal_ckpt["best_epoch"]),
            "cwt_checkpoint_epoch": int(cwt_ckpt["best_epoch"]),
            "cnn_embedding_xgb_best_tree": cnn_best_tree,
            "cnn_stats_embedding_xgb_best_tree": cnn_stats_best_tree,
        },
        "models": metric_map,
        "bootstrap": bootstrap_rows,
        "best_by_accuracy": max(MODEL_NAMES, key=lambda name: float(metric_map[name]["accuracy"])),
        "best_by_macro_f1": max(MODEL_NAMES, key=lambda name: float(metric_map[name]["macro_f1"])),
        "duration_seconds": time.monotonic() - started,
        "limitation": "The locked test partition was already inspected in the parent experiment; these results are exploratory only.",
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
        "- Verification Status: ANALYZED\n- Version Label: single_cwt_feature_xgb_exploratory_v1\n\n"
        "## Experiment Result\n\n"
        "- Status: completed exploratory experiment\n"
        "- Features: frozen 96-dimensional temporal embedding + frozen 96-dimensional single-CWT embedding; the second model additionally uses 26 statistical features.\n"
        "- Sensor identifiers are metadata only and are absent from both feature matrices.\n"
        "- Limitation: the parent experiment already inspected this test partition, so these measurements are not an independent confirmatory evaluation.\n\n"
        "### Model comparison\n\n" + "\n".join(table) + "\n",
        encoding="utf-8",
    )
    _append(heartbeat, "run_completed", duration_seconds=summary["duration_seconds"])
    return summary
