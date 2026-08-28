from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bam import run_bam_holdout
from .bam_v2 import run_bam_v2_holdout
from .bam_v3 import run_bam_v3_fusion
from .config import load_config
from .data import audit_dataset, open_dataset, write_audit
from .feature_xgb import run_feature_xgb
from .holdout import run_holdout
from .optimized_experiment import run_optimized_single_cwt_xgb
from .pipeline import aggregate_folds, run_all, run_fold
from .single_stack import run_single_cwt_stacking
from .synthetic import generate_standardized_dataset


def _dataset_from_args(args: argparse.Namespace):
    config = load_config(args.config)
    dataset = open_dataset(
        args.data_dir,
        sample_rate_hz=config.sample_rate_hz,
        samples_per_hour=config.samples_per_hour,
        expected_hours=config.expected_hours,
        expected_sensors=config.expected_sensors,
    )
    return config, dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shm-anomaly", description="IPC-SHM Project 2 anomaly classification")
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect_parser = subparsers.add_parser("inspect-data", help="Validate and audit the raw dataset")
    inspect_parser.add_argument("--config", default="configs/project2.yaml")
    inspect_parser.add_argument("--data-dir", required=True)
    inspect_parser.add_argument("--output", default="outputs/data_audit.json")
    run_parser = subparsers.add_parser("run-all", help="Run baselines, fusion, ablations, and grouped evaluation")
    run_parser.add_argument("--config", default="configs/project2.yaml")
    run_parser.add_argument("--data-dir", required=True)
    run_parser.add_argument("--output-dir", required=True)
    holdout_parser = subparsers.add_parser(
        "run-holdout",
        help="Run one fixed grouped train/validation/test experiment",
    )
    holdout_parser.add_argument("--config", default="configs/holdout_three_channel.yaml")
    holdout_parser.add_argument("--data-dir", required=True)
    holdout_parser.add_argument("--output-dir", required=True)
    bam_parser = subparsers.add_parser(
        "run-bam-holdout",
        help="Run the band-adaptive multi-rate CWT network on one fixed holdout",
    )
    bam_parser.add_argument("--config", default="configs/bam_cwtnet.yaml")
    bam_parser.add_argument("--data-dir", required=True)
    bam_parser.add_argument("--output-dir", required=True)
    bam_parser.add_argument("--cache-dir", default=None)
    bam_v2_parser = subparsers.add_parser(
        "run-bam-v2-holdout",
        help="Run the peak/slow enhanced BAM-CWTNet V2 and XGBoost fusion on a locked holdout",
    )
    bam_v2_parser.add_argument("--config", default="configs/bam_cwtnet_v2_fusion.yaml")
    bam_v2_parser.add_argument("--data-dir", required=True)
    bam_v2_parser.add_argument("--output-dir", required=True)
    bam_v2_parser.add_argument("--cache-dir", default=None)
    bam_v3_parser = subparsers.add_parser(
        "run-bam-v3-fusion",
        help="Run locked BAM-CWTNet V3 reliability hierarchy and probability residual fusion",
    )
    bam_v3_parser.add_argument(
        "--config", default="configs/bam_cwtnet_v3_reliability_fusion.yaml"
    )
    bam_v3_parser.add_argument("--data-dir", required=True)
    bam_v3_parser.add_argument("--output-dir", required=True)
    bam_v3_parser.add_argument("--cache-dir", default=None)
    single_stack_parser = subparsers.add_parser(
        "run-single-cwt-stacking",
        help="Run the locked single-CWT, dual-resolution 1D-CNN, and leakage-free XGBoost stack",
    )
    single_stack_parser.add_argument(
        "--config", default="configs/single_cwt_temporal_stacking.yaml"
    )
    single_stack_parser.add_argument("--data-dir", required=True)
    single_stack_parser.add_argument("--output-dir", required=True)
    single_stack_parser.add_argument("--cache-dir", default=None)
    feature_xgb_parser = subparsers.add_parser(
        "run-single-cwt-feature-xgb",
        help="Train exploratory XGBoost models on frozen temporal and single-CWT CNN embeddings",
    )
    feature_xgb_parser.add_argument(
        "--config", default="configs/single_cwt_temporal_stacking.yaml"
    )
    feature_xgb_parser.add_argument("--data-dir", required=True)
    feature_xgb_parser.add_argument("--base-run-dir", required=True)
    feature_xgb_parser.add_argument("--output-dir", required=True)
    feature_xgb_parser.add_argument("--cache-dir", default=None)
    optimized_parser = subparsers.add_parser(
        "run-optimized-single-cwt-xgb",
        help="Train optimized 1D-CNN, single-channel 64x512 CWT-CNN, and regularized XGBoost fusion",
    )
    optimized_parser.add_argument(
        "--config", default="configs/optimized_single_cwt_xgb.yaml"
    )
    optimized_parser.add_argument("--data-dir", required=True)
    optimized_parser.add_argument("--output-dir", required=True)
    optimized_parser.add_argument("--cache-dir", default=None)
    optimized_parser.add_argument("--resume-from", default=None)
    fold_parser = subparsers.add_parser("run-fold", help="Run one resumable temporal or sensor-stress fold")
    fold_parser.add_argument("--config", default="configs/project2.yaml")
    fold_parser.add_argument("--data-dir", required=True)
    fold_parser.add_argument("--output-dir", required=True)
    fold_parser.add_argument("--scheme", choices=("temporal", "sensor_stress"), required=True)
    fold_parser.add_argument("--fold-index", type=int, required=True)
    aggregate_parser = subparsers.add_parser("aggregate", help="Aggregate completed fold parts into pooled OOF results")
    aggregate_parser.add_argument("--config", default="configs/project2.yaml")
    aggregate_parser.add_argument("--data-dir", required=True)
    aggregate_parser.add_argument("--output-dir", required=True)
    synthetic_parser = subparsers.add_parser("generate-synthetic", help="Create a deterministic seven-class smoke dataset")
    synthetic_parser.add_argument("--output-dir", required=True)
    synthetic_parser.add_argument("--days", type=int, default=14)
    synthetic_parser.add_argument("--samples", type=int, default=512)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "generate-synthetic":
        path = generate_standardized_dataset(args.output_dir, n_hours=args.days, samples_per_hour=args.samples)
        print(path)
        return 0
    config, dataset = _dataset_from_args(args)
    if args.command == "inspect-data":
        report = audit_dataset(dataset, inspect_signals=True)
        write_audit(report, args.output)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if args.command == "run-all":
        summary = run_all(dataset, config, args.output_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.command == "run-holdout":
        summary = run_holdout(dataset, config, args.output_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.command == "run-bam-holdout":
        summary = run_bam_holdout(dataset, config, args.output_dir, cache_dir=args.cache_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.command == "run-bam-v2-holdout":
        summary = run_bam_v2_holdout(dataset, config, args.output_dir, cache_dir=args.cache_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.command == "run-bam-v3-fusion":
        summary = run_bam_v3_fusion(dataset, config, args.output_dir, cache_dir=args.cache_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.command == "run-single-cwt-stacking":
        summary = run_single_cwt_stacking(dataset, config, args.output_dir, cache_dir=args.cache_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.command == "run-single-cwt-feature-xgb":
        summary = run_feature_xgb(
            dataset,
            config,
            args.base_run_dir,
            args.output_dir,
            cache_dir=args.cache_dir,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.command == "run-optimized-single-cwt-xgb":
        summary = run_optimized_single_cwt_xgb(
            dataset,
            config,
            args.output_dir,
            cache_dir=args.cache_dir,
            resume_from=args.resume_from,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.command == "run-fold":
        summary = run_fold(
            dataset,
            config,
            args.output_dir,
            scheme=args.scheme,
            fold_index=args.fold_index,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.command == "aggregate":
        summary = aggregate_folds(dataset, config, args.output_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
