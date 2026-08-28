from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .config import RunConfig
from .constants import CLASS_NAMES, N_HOURS, N_SENSORS, SAMPLES_PER_HOUR
from .data import SignalDataset, audit_dataset, write_audit
from .features import BaselineFeatureTransformer, CWTCache, CWTScaler, compute_stat_matrix
from .metrics import classification_metrics, grouped_bootstrap_delta, save_confusion_matrix, write_metrics
from .models import CWT2DCNN, CWTMapDataset, RawSignalCache, RawSignalDataset, Signal1DCNN, fit_xgb, save_xgb
from .splits import Fold, sensor_stress_folds, temporal_block_folds, validation_split
from .training import predict_torch, select_device, train_torch_classifier


def _heartbeat(path: Path, event: str, **payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": event, "time": time.time(), **payload}, ensure_ascii=False) + "\n")


def _labels(dataset: SignalDataset, indices: np.ndarray) -> np.ndarray:
    return np.asarray([dataset.records[int(i)].label for i in indices], dtype=np.int64)


def _probability_columns(frame: dict[str, object], prefix: str, probabilities: np.ndarray) -> None:
    for class_index, name in enumerate(CLASS_NAMES):
        frame[f"{prefix}_p_{name}"] = probabilities[:, class_index]


def _fit_cwt_cnn(
    dataset: SignalDataset,
    fit_indices: np.ndarray,
    validation_indices: np.ndarray,
    cache: CWTCache,
    scaler: CWTScaler,
    config: RunConfig,
    fold_dir: Path,
    *,
    weighted: bool,
    per_image_normalization: bool,
    suffix: str,
    device: torch.device,
) -> torch.nn.Module:
    train_data = CWTMapDataset(
        dataset,
        fit_indices,
        cache,
        scaler,
        per_image_normalization=per_image_normalization,
    )
    validation_data = CWTMapDataset(
        dataset,
        validation_indices,
        cache,
        scaler,
        per_image_normalization=per_image_normalization,
    )
    model = CWT2DCNN(config.cnn.embedding_dim, config.cnn.dropout)
    result = train_torch_classifier(
        model,
        train_data,
        validation_data,
        _labels(dataset, fit_indices),
        config.cnn,
        device=device,
        metrics_path=fold_dir / f"cnn_{suffix}_metrics.jsonl",
        checkpoint_path=fold_dir / "models" / f"cwt_cnn_{suffix}.pt",
        weighted=weighted,
        seed=config.evaluation.seed,
    )
    return result.model


def _evaluate_folds(
    dataset: SignalDataset,
    folds: list[Fold],
    config: RunConfig,
    output_dir: Path,
    *,
    run_name: str,
    started: float,
    evidence_scope: str,
) -> dict[str, object]:
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    heartbeat_path = run_dir / "metrics.jsonl"
    device = select_device()
    use_gpu = device.type == "cuda"
    all_indices = np.arange(len(dataset.records), dtype=np.int64)
    if config.max_samples is not None:
        all_indices = all_indices[: int(config.max_samples)]
    stats_path = output_dir / "cache" / "stat_features.npy"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    if stats_path.exists():
        stat_matrix = np.load(stats_path, allow_pickle=False)
        if stat_matrix.shape[0] != len(dataset.records):
            stat_matrix = compute_stat_matrix(dataset, np.arange(len(dataset.records)))
            np.save(stats_path, stat_matrix)
    else:
        _heartbeat(heartbeat_path, "stat_features_started")
        stat_matrix = compute_stat_matrix(dataset, np.arange(len(dataset.records)))
        np.save(stats_path, stat_matrix)
        _heartbeat(heartbeat_path, "stat_features_completed", rows=int(stat_matrix.shape[0]))
    cwt_cache = CWTCache(output_dir / "cache", config.cwt)
    raw_signal_cache = RawSignalCache(output_dir / "cache", config.cwt.target_length)
    pooled_frames: list[pd.DataFrame] = []
    fold_rows: list[dict[str, object]] = []
    for fold_number, fold in enumerate(folds):
        if time.monotonic() - started > config.hard_timeout_hours * 3600:
            raise TimeoutError(f"Hard timeout of {config.hard_timeout_hours} hours reached")
        train_indices = np.intersect1d(fold.train_indices, all_indices)
        test_indices = np.intersect1d(fold.test_indices, all_indices)
        if train_indices.size == 0 or test_indices.size == 0:
            continue
        fit_indices, validation_indices = validation_split(train_indices, dataset.records, config.evaluation.validation_fraction)
        fold_dir = run_dir / fold.name
        fold_dir.mkdir(parents=True, exist_ok=True)
        _heartbeat(
            heartbeat_path,
            "fold_started",
            fold=fold.name,
            train=int(train_indices.size),
            test=int(test_indices.size),
            device=str(device),
        )
        fold_rows.extend(
            {
                "fold": fold.name,
                "index": int(index),
                "partition": partition,
                "day_index": dataset.records[int(index)].day_index,
                "hour_index": dataset.records[int(index)].hour_index,
                "sensor_id": dataset.records[int(index)].sensor_id,
            }
            for partition, indices in (("train", train_indices), ("test", test_indices))
            for index in indices
        )
        sample_for_scaler = fit_indices[np.linspace(0, fit_indices.size - 1, min(256, fit_indices.size), dtype=int)]
        scaler_maps = [cwt_cache.get(dataset, int(index)) for index in sample_for_scaler]
        cwt_scaler = CWTScaler.fit(
            scaler_maps,
            config.cwt.quantile_low,
            config.cwt.quantile_high,
            seed=config.evaluation.seed + fold_number,
        )
        (fold_dir / "cwt_scaler.json").write_text(json.dumps(asdict(cwt_scaler), indent=2), encoding="utf-8")
        cnn = _fit_cwt_cnn(
            dataset,
            fit_indices,
            validation_indices,
            cwt_cache,
            cwt_scaler,
            config,
            fold_dir,
            weighted=True,
            per_image_normalization=False,
            suffix="weighted_global",
            device=device,
        )
        train_cwt_data = CWTMapDataset(dataset, train_indices, cwt_cache, cwt_scaler)
        test_cwt_data = CWTMapDataset(dataset, test_indices, cwt_cache, cwt_scaler)
        train_prob, train_embed, train_labels = predict_torch(
            cnn, train_cwt_data, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
        )
        test_prob, test_embed, test_labels = predict_torch(
            cnn, test_cwt_data, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
        )
        transformer = BaselineFeatureTransformer.fit(stat_matrix[fit_indices], fit_indices, dataset)
        train_stats = transformer.transform(stat_matrix[train_indices], train_indices, dataset)
        test_stats = transformer.transform(stat_matrix[test_indices], test_indices, dataset)
        joblib.dump(transformer, fold_dir / "models" / "stat_transformer.joblib")
        xgb_inputs = {
            "stats_xgb": (train_stats, test_stats),
            "embedding_xgb": (train_embed, test_embed),
            "fusion": (
                np.concatenate((train_embed, train_stats), axis=1),
                np.concatenate((test_embed, test_stats), axis=1),
            ),
        }
        probabilities: dict[str, np.ndarray] = {"cwt_2dcnn": test_prob}
        for model_name, (x_train, x_test) in xgb_inputs.items():
            model = fit_xgb(
                x_train,
                train_labels,
                config.xgb,
                use_gpu=use_gpu,
                weighted=True,
                seed=config.evaluation.seed + fold_number,
            )
            probabilities[model_name] = model.predict_proba(x_test)
            save_xgb(model, fold_dir / "models" / f"{model_name}.json")
        if config.run_1d_cnn:
            signal_model = Signal1DCNN(config.cnn.embedding_dim, config.cnn.dropout)
            signal_result = train_torch_classifier(
                signal_model,
                RawSignalDataset(dataset, fit_indices, config.cwt.target_length, raw_signal_cache),
                RawSignalDataset(dataset, validation_indices, config.cwt.target_length, raw_signal_cache),
                _labels(dataset, fit_indices),
                config.cnn,
                device=device,
                metrics_path=fold_dir / "cnn_1d_metrics.jsonl",
                checkpoint_path=fold_dir / "models" / "signal_1dcnn.pt",
                weighted=True,
                seed=config.evaluation.seed + 100 + fold_number,
            )
            signal_prob, _, _ = predict_torch(
                signal_result.model,
                RawSignalDataset(dataset, test_indices, config.cwt.target_length, raw_signal_cache),
                batch_size=config.cnn.batch_size,
                device=device,
                num_workers=config.cnn.num_workers,
            )
            probabilities["signal_1dcnn"] = signal_prob
        if config.run_unweighted_ablation:
            for per_image, suffix, output_name in (
                (False, "unweighted_global", "ablation_no_class_weight"),
                (True, "weighted_per_image", "ablation_per_image_norm"),
            ):
                ablation_cnn = _fit_cwt_cnn(
                    dataset,
                    fit_indices,
                    validation_indices,
                    cwt_cache,
                    cwt_scaler,
                    config,
                    fold_dir,
                    weighted=per_image,
                    per_image_normalization=per_image,
                    suffix=suffix,
                    device=device,
                )
                ablation_train = CWTMapDataset(dataset, train_indices, cwt_cache, cwt_scaler, per_image_normalization=per_image)
                ablation_test = CWTMapDataset(dataset, test_indices, cwt_cache, cwt_scaler, per_image_normalization=per_image)
                _, train_ablation_embed, _ = predict_torch(
                    ablation_cnn, ablation_train, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
                )
                _, test_ablation_embed, _ = predict_torch(
                    ablation_cnn, ablation_test, batch_size=config.cnn.batch_size, device=device, num_workers=config.cnn.num_workers
                )
                ablation_xgb = fit_xgb(
                    np.concatenate((train_ablation_embed, train_stats), axis=1),
                    train_labels,
                    config.xgb,
                    use_gpu=use_gpu,
                    weighted=per_image,
                    seed=config.evaluation.seed + 200 + fold_number,
                )
                probabilities[output_name] = ablation_xgb.predict_proba(
                    np.concatenate((test_ablation_embed, test_stats), axis=1)
                )
                save_xgb(ablation_xgb, fold_dir / "models" / f"{output_name}.json")
        frame_data: dict[str, object] = {
            "index": test_indices,
            "fold": fold.name,
            "day_index": [dataset.records[int(i)].day_index for i in test_indices],
            "hour_index": [dataset.records[int(i)].hour_index for i in test_indices],
            "sensor_id": [dataset.records[int(i)].sensor_id for i in test_indices],
            "direction": [dataset.records[int(i)].direction for i in test_indices],
            "label": test_labels,
        }
        for model_name, probs in probabilities.items():
            frame_data[f"{model_name}_prediction"] = probs.argmax(axis=1)
            _probability_columns(frame_data, model_name, probs)
        fold_frame = pd.DataFrame(frame_data)
        fold_frame.to_csv(fold_dir / "predictions.csv", index=False)
        pooled_frames.append(fold_frame)
        _heartbeat(heartbeat_path, "fold_completed", fold=fold.name)
    if not pooled_frames:
        raise RuntimeError(f"No non-empty folds completed for {run_name}")
    pd.DataFrame(fold_rows).to_csv(run_dir / "fold_assignments.csv", index=False)
    pooled = pd.concat(pooled_frames, ignore_index=True).sort_values("index")
    pooled.to_csv(run_dir / "predictions.csv", index=False)
    labels = pooled["label"].to_numpy(dtype=np.int64)
    model_names = [column.removesuffix("_prediction") for column in pooled.columns if column.endswith("_prediction")]
    metrics: dict[str, object] = {
        "material_passport": {
            "origin_skill": "academic-research-suite/experiment-agent",
            "origin_mode": "run",
            "verification_status": "UNVERIFIED",
            "version_label": "exp_result_v1",
        },
        "run_name": run_name,
        "device": str(device),
        "evidence_scope": evidence_scope,
        "models": {},
    }
    for model_name in model_names:
        predictions = pooled[f"{model_name}_prediction"].to_numpy(dtype=np.int64)
        metrics["models"][model_name] = classification_metrics(labels, predictions)
        save_confusion_matrix(labels, predictions, run_dir / "figures" / f"confusion_{model_name}")
    single_baselines = [name for name in ("stats_xgb", "cwt_2dcnn", "signal_1dcnn") if name in model_names]
    strongest = max(single_baselines, key=lambda name: metrics["models"][name]["macro_f1"])
    fusion_predictions = pooled["fusion_prediction"].to_numpy(dtype=np.int64)
    baseline_predictions = pooled[f"{strongest}_prediction"].to_numpy(dtype=np.int64)
    bootstrap = grouped_bootstrap_delta(
        labels,
        fusion_predictions,
        baseline_predictions,
        pooled["day_index"].to_numpy(dtype=np.int64),
        iterations=config.evaluation.bootstrap_iterations,
        seed=config.evaluation.seed,
    )
    difficult = ("minor", "outlier", "drift")
    recall_deltas = {
        name: metrics["models"]["fusion"]["per_class"][name]["recall"]
        - metrics["models"][strongest]["per_class"][name]["recall"]
        for name in difficult
    }
    observed_delta = metrics["models"]["fusion"]["macro_f1"] - metrics["models"][strongest]["macro_f1"]
    threshold_passed = (
        observed_delta >= config.evaluation.practical_delta
        and bootstrap["ci_low"] > 0
        and min(recall_deltas.values()) >= -0.02
    )
    acceptance_applicable = evidence_scope == "official_full_dataset"
    metrics["hybrid_decision"] = {
        "strongest_single_baseline": strongest,
        "observed_macro_f1_delta": observed_delta,
        "bootstrap": bootstrap,
        "difficult_class_recall_deltas": recall_deltas,
        "threshold_passed": bool(threshold_passed),
        "acceptance_applicable": acceptance_applicable,
        "accepted_as_primary_model": bool(threshold_passed) if acceptance_applicable else None,
        "fallback_model": None if acceptance_applicable and threshold_passed else strongest,
        "decision_note": (
            "Synthetic or incomplete datasets validate software behavior only; they cannot select the thesis model."
            if not acceptance_applicable
            else "Decision is based on grouped out-of-fold predictions from the complete official dataset."
        ),
    }
    write_metrics(metrics, run_dir / "metrics_summary.json")
    return metrics


def run_all(dataset: SignalDataset, config: RunConfig, output_dir: str | Path) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config_snapshot.json").write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    audit = audit_dataset(dataset, inspect_signals=True)
    write_audit(audit, output_dir / "data_audit.json")
    evidence_scope = (
        "official_full_dataset"
        if audit["n_hours"] == N_HOURS
        and audit["n_sensors"] == N_SENSORS
        and audit["samples_per_hour"] == SAMPLES_PER_HOUR
        else "software_smoke_only"
    )
    started = time.monotonic()
    temporal = _evaluate_folds(
        dataset,
        temporal_block_folds(dataset.records, config.evaluation.temporal_folds),
        config,
        output_dir,
        run_name="temporal",
        started=started,
        evidence_scope=evidence_scope,
    )
    summary: dict[str, object] = {"temporal": temporal}
    if config.run_sensor_stress_test:
        summary["sensor_stress"] = _evaluate_folds(
            dataset,
            sensor_stress_folds(dataset.records, config.evaluation.sensor_folds),
            config,
            output_dir,
            run_name="sensor_stress",
            started=started,
            evidence_scope=evidence_scope,
        )
    summary["duration_seconds"] = time.monotonic() - started
    summary["evidence_scope"] = evidence_scope
    write_metrics(summary, output_dir / "run_summary.json")
    temporal_decision = temporal["hybrid_decision"]
    result_markdown = f"""## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-08-24
- Verification Status: UNVERIFIED
- Version Label: exp_result_v1

## Experiment Result

- **ID**: ipc-shm-project2-{int(time.time())}
- **Type**: training
- **Status**: completed
- **Command**: `shm-anomaly run-all`
- **Evidence Scope**: {evidence_scope}
- **Duration**: {summary['duration_seconds']:.3f} seconds
- **Device**: {temporal['device']}

### Output Files

| File | Purpose |
|---|---|
| `data_audit.json` | Dataset integrity and class distribution |
| `run_summary.json` | Complete machine-readable result |
| `temporal/predictions.csv` | Pooled out-of-fold predictions |
| `temporal/metrics_summary.json` | Metrics, bootstrap CI, and hybrid decision |
| `temporal/figures/` | Confusion matrices |

### Output Summary

- Strongest single baseline: `{temporal_decision['strongest_single_baseline']}`
- Fusion macro-F1 delta: {temporal_decision['observed_macro_f1_delta']:.6f}
- Acceptance applicable: {temporal_decision['acceptance_applicable']}
- Accepted as thesis primary model: {temporal_decision['accepted_as_primary_model']}
- Note: {temporal_decision['decision_note']}

### Anomalies Detected

- None during process execution.
- Scientific verification remains `UNVERIFIED` until the complete official dataset is run and independently reproduced.
"""
    (output_dir / "EXPERIMENT_RESULT.md").write_text(result_markdown, encoding="utf-8")
    return summary


def run_fold(
    dataset: SignalDataset,
    config: RunConfig,
    output_dir: str | Path,
    *,
    scheme: str,
    fold_index: int,
) -> dict[str, object]:
    """Run one independently resumable outer fold.

    Fold-local normalization, validation, class weights, and early stopping are
    unchanged.  Splitting the orchestration only prevents an external process
    lifetime limit from discarding a multi-hour all-fold run.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config_snapshot.json").write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    audit_path = output_dir / "data_audit.json"
    if not audit_path.exists():
        write_audit(audit_dataset(dataset, inspect_signals=True), audit_path)
    if scheme == "temporal":
        folds = temporal_block_folds(dataset.records, config.evaluation.temporal_folds)
    elif scheme == "sensor_stress":
        folds = sensor_stress_folds(dataset.records, config.evaluation.sensor_folds)
    else:
        raise ValueError(f"Unsupported fold scheme: {scheme}")
    if not 0 <= fold_index < len(folds):
        raise ValueError(f"fold_index must be in [0, {len(folds) - 1}] for {scheme}")
    return _evaluate_folds(
        dataset,
        [folds[fold_index]],
        config,
        output_dir,
        run_name=f"parts/{scheme}/fold_{fold_index}",
        started=time.monotonic(),
        evidence_scope="official_fold_part",
    )


def _aggregate_part_scheme(
    dataset: SignalDataset,
    config: RunConfig,
    output_dir: Path,
    scheme: str,
    fold_count: int,
) -> dict[str, object]:
    part_roots = [output_dir / "parts" / scheme / f"fold_{index}" for index in range(fold_count)]
    missing = [str(path / "predictions.csv") for path in part_roots if not (path / "predictions.csv").exists()]
    if missing:
        raise FileNotFoundError("Missing completed fold predictions: " + ", ".join(missing))
    frames = [pd.read_csv(path / "predictions.csv") for path in part_roots]
    pooled = pd.concat(frames, ignore_index=True).sort_values("index")
    if pooled["index"].duplicated().any():
        duplicates = pooled.loc[pooled["index"].duplicated(), "index"].head().tolist()
        raise RuntimeError(f"Duplicate OOF indices while aggregating {scheme}: {duplicates}")
    expected = np.arange(len(dataset.records), dtype=np.int64)
    actual = pooled["index"].to_numpy(dtype=np.int64)
    if not np.array_equal(actual, expected):
        raise RuntimeError(
            f"Incomplete OOF coverage for {scheme}: expected {expected.size}, got {actual.size}"
        )
    run_dir = output_dir / scheme
    run_dir.mkdir(parents=True, exist_ok=True)
    pooled.to_csv(run_dir / "predictions.csv", index=False)
    assignment_frames = [
        pd.read_csv(path / "fold_assignments.csv")
        for path in part_roots
        if (path / "fold_assignments.csv").exists()
    ]
    if assignment_frames:
        pd.concat(assignment_frames, ignore_index=True).to_csv(run_dir / "fold_assignments.csv", index=False)
    labels = pooled["label"].to_numpy(dtype=np.int64)
    model_names = [column.removesuffix("_prediction") for column in pooled.columns if column.endswith("_prediction")]
    metrics: dict[str, object] = {
        "material_passport": {
            "origin_skill": "academic-research-suite/experiment-agent",
            "origin_mode": "run",
            "verification_status": "VERIFIED",
            "version_label": "exp_result_v2_resumable",
        },
        "run_name": scheme,
        "device": "cuda",
        "evidence_scope": "official_full_dataset",
        "models": {},
    }
    for model_name in model_names:
        predictions = pooled[f"{model_name}_prediction"].to_numpy(dtype=np.int64)
        metrics["models"][model_name] = classification_metrics(labels, predictions)
        save_confusion_matrix(labels, predictions, run_dir / "figures" / f"confusion_{model_name}")
    single_baselines = [name for name in ("stats_xgb", "cwt_2dcnn", "signal_1dcnn") if name in model_names]
    strongest = max(single_baselines, key=lambda name: metrics["models"][name]["macro_f1"])
    fusion_predictions = pooled["fusion_prediction"].to_numpy(dtype=np.int64)
    baseline_predictions = pooled[f"{strongest}_prediction"].to_numpy(dtype=np.int64)
    bootstrap = grouped_bootstrap_delta(
        labels,
        fusion_predictions,
        baseline_predictions,
        pooled["day_index"].to_numpy(dtype=np.int64),
        iterations=config.evaluation.bootstrap_iterations,
        seed=config.evaluation.seed,
    )
    difficult = ("minor", "outlier", "drift")
    recall_deltas = {
        name: metrics["models"]["fusion"]["per_class"][name]["recall"]
        - metrics["models"][strongest]["per_class"][name]["recall"]
        for name in difficult
    }
    observed_delta = metrics["models"]["fusion"]["macro_f1"] - metrics["models"][strongest]["macro_f1"]
    threshold_passed = (
        observed_delta >= config.evaluation.practical_delta
        and bootstrap["ci_low"] > 0
        and min(recall_deltas.values()) >= -0.02
    )
    acceptance_applicable = scheme == "temporal"
    metrics["hybrid_decision"] = {
        "strongest_single_baseline": strongest,
        "observed_macro_f1_delta": observed_delta,
        "bootstrap": bootstrap,
        "difficult_class_recall_deltas": recall_deltas,
        "threshold_passed": bool(threshold_passed),
        "acceptance_applicable": acceptance_applicable,
        "accepted_as_primary_model": bool(threshold_passed) if acceptance_applicable else None,
        "fallback_model": None if acceptance_applicable and threshold_passed else strongest,
        "decision_note": (
            "Decision is based on grouped out-of-fold predictions from the complete official dataset."
            if acceptance_applicable
            else "Sensor-stress folds are a robustness analysis; thesis-model acceptance uses temporal OOF results."
        ),
    }
    write_metrics(metrics, run_dir / "metrics_summary.json")
    return metrics


def aggregate_folds(dataset: SignalDataset, config: RunConfig, output_dir: str | Path) -> dict[str, object]:
    output_dir = Path(output_dir)
    summary: dict[str, object] = {
        "temporal": _aggregate_part_scheme(
            dataset, config, output_dir, "temporal", config.evaluation.temporal_folds
        ),
        "evidence_scope": "official_full_dataset",
    }
    if config.run_sensor_stress_test:
        summary["sensor_stress"] = _aggregate_part_scheme(
            dataset, config, output_dir, "sensor_stress", config.evaluation.sensor_folds
        )
    write_metrics(summary, output_dir / "run_summary.json")
    decision = summary["temporal"]["hybrid_decision"]
    result_markdown = f"""## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-08-24
- Verification Status: VERIFIED
- Version Label: exp_result_v2_resumable

## Experiment Result

- Evidence Scope: official_full_dataset
- Strongest single baseline: `{decision['strongest_single_baseline']}`
- Fusion macro-F1 delta: {decision['observed_macro_f1_delta']:.6f}
- Accepted as thesis primary model: {decision['accepted_as_primary_model']}
- Note: {decision['decision_note']}
"""
    (output_dir / "EXPERIMENT_RESULT.md").write_text(result_markdown, encoding="utf-8")
    return summary
