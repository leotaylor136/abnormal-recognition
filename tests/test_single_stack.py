from pathlib import Path

import numpy as np
import pandas as pd
import torch

from shm_anomaly.bam_v2_models import peak_map
from shm_anomaly.config import load_config
from shm_anomaly.data import open_dataset
from shm_anomaly.feature_xgb import run_feature_xgb
from shm_anomaly.optimized_experiment import _feature_blocks, run_optimized_single_cwt_xgb
from shm_anomaly.single_stack import run_single_cwt_stacking
from shm_anomaly.single_stack_models import (
    STACKING_FEATURE_NAMES,
    DualResolution1DCNN,
    FrequencyPreservingCWT2DCNN,
    OptimizedDualResolution1DCNN,
    OptimizedSingleCWT2DCNN,
    stacking_features,
)
from shm_anomaly.synthetic import generate_standardized_dataset


def test_single_stack_model_shapes_and_gradients():
    temporal = DualResolution1DCNN(embedding_dim=16, dropout=0.0)
    logits, embedding = temporal(torch.rand(2, 2, 128), torch.rand(2, 3, 16))
    assert logits.shape == (2, 7)
    assert embedding.shape == (2, 16)
    logits.mean().backward()
    assert any(parameter.grad is not None for parameter in temporal.shape_encoder.parameters())
    assert any(parameter.grad is not None for parameter in temporal.peak_encoder.parameters())

    cwt = FrequencyPreservingCWT2DCNN(embedding_dim=16, dropout=0.0)
    logits, embedding = cwt(torch.rand(2, 1, 48, 256))
    assert logits.shape == (2, 7)
    assert embedding.shape == (2, 16)


def test_peak_preprocessing_preserves_single_impulse():
    baseline = peak_map(np.zeros(72_000, dtype=np.float32), 512)
    impulse = np.zeros(72_000, dtype=np.float32)
    impulse[36_001] = 100.0
    transformed = peak_map(impulse, 512)
    assert transformed.shape == (3, 512)
    assert float(transformed[0].max()) > float(baseline[0].max()) + 1.0
    assert float(transformed[1].max()) > float(baseline[1].max()) + 1.0


def test_optimized_models_and_fusion_shapes():
    temporal = OptimizedDualResolution1DCNN(embedding_dim=32, dropout=0.0)
    temporal_logits, temporal_embedding = temporal(
        torch.rand(2, 2, 512), torch.rand(2, 3, 64)
    )
    assert temporal_logits.shape == (2, 7)
    assert temporal_embedding.shape == (2, 32)
    cwt = OptimizedSingleCWT2DCNN(embedding_dim=32, dropout=0.0)
    cwt_logits, cwt_embedding = cwt(torch.rand(2, 1, 64, 512))
    assert cwt_logits.shape == (2, 7)
    assert cwt_embedding.shape == (2, 32)
    rng = np.random.default_rng(7)
    probabilities = []
    for _ in range(3):
        values = rng.uniform(size=(2, 7))
        probabilities.append(values / values.sum(axis=1, keepdims=True))
    logits_features, full_features = _feature_blocks(
        probabilities[0],
        temporal_embedding.detach().numpy(),
        probabilities[1],
        cwt_embedding.detach().numpy(),
        probabilities[2],
        rng.normal(size=(2, 26)),
    )
    assert logits_features.shape == (2, 21)
    assert full_features.shape == (2, 104)
    (temporal_logits.mean() + cwt_logits.mean()).backward()
    assert any(parameter.grad is not None for parameter in temporal.parameters())
    assert any(parameter.grad is not None for parameter in cwt.parameters())


def test_stacking_features_are_27_dimensional_and_sensor_free():
    rng = np.random.default_rng(3)
    blocks = []
    for _ in range(3):
        raw = rng.uniform(size=(11, 7))
        blocks.append(raw / raw.sum(axis=1, keepdims=True))
    features = stacking_features(*blocks)
    assert features.shape == (11, 27)
    assert np.isfinite(features).all()
    assert len(STACKING_FEATURE_NAMES) == 27
    assert all("sensor" not in name for name in STACKING_FEATURE_NAMES)


def test_single_stack_cpu_end_to_end(tmp_path: Path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "output"
    generate_standardized_dataset(data_dir, n_hours=14, samples_per_hour=128)
    config = load_config(Path(__file__).parents[1] / "configs" / "single_stack_smoke.yaml")
    dataset = open_dataset(
        data_dir,
        sample_rate_hz=config.sample_rate_hz,
        samples_per_hour=config.samples_per_hour,
        expected_hours=config.expected_hours,
        expected_sensors=config.expected_sensors,
    )
    result = run_single_cwt_stacking(dataset, config, output_dir)
    assert result["status"] == "completed"
    assert result["test_loaded"] is True
    assert set(result["models"]) == set(
        (
            "stats_xgb",
            "temporal_1dcnn",
            "single_cwt_2dcnn",
            "fixed_probability_mean",
            "oof_xgb_stacking",
        )
    )
    for relative in (
        "split_assignments.csv",
        "oof_assignments.csv",
        "oof_probabilities.npz",
        "complementarity_analysis.csv",
        "model_comparison.csv",
        "class_metrics.csv",
        "predictions.csv",
        "stacking_feature_importance.csv",
        "bootstrap_comparison.csv",
        "metrics_summary.json",
        "EXPERIMENT_RESULT.md",
        "figures/training_temporal_1dcnn.png",
        "figures/training_single_cwt_2dcnn.png",
        "figures/training_oof_xgb_stacking.png",
        "figures/confusion_oof_xgb_stacking.png",
        "figures/reliability_diagram.png",
        "models/temporal_1dcnn.pt",
        "models/single_cwt_2dcnn.pt",
        "models/oof_xgb_stacking.json",
    ):
        assert (output_dir / relative).exists(), relative

    split = pd.read_csv(output_dir / "split_assignments.csv")
    oof = pd.read_csv(output_dir / "oof_assignments.csv")
    train_indices = set(split.loc[split["partition"] == "train", "index"])
    test_indices = set(split.loc[split["partition"] == "test", "index"])
    assert set(oof["index"]) == train_indices
    assert oof["index"].is_unique
    assert not (set(oof["index"]) & test_indices)
    assert all(split.groupby("hour_index")["partition"].nunique() == 1)

    importance = pd.read_csv(output_dir / "stacking_feature_importance.csv")
    assert importance.shape[0] == 27
    assert not importance["feature"].str.contains("sensor", case=False).any()
    bootstrap = pd.read_csv(output_dir / "bootstrap_comparison.csv")
    assert set(bootstrap["candidate"]) == {"oof_xgb_stacking", "fixed_probability_mean"}

    feature_output = tmp_path / "feature_output"
    feature_result = run_feature_xgb(dataset, config, output_dir, feature_output, cache_dir=output_dir / "cache")
    assert feature_result["status"] == "completed_exploratory_test_reuse"
    assert feature_result["feature_dimensions"] == {
        "cnn_embedding_xgb": 2 * config.single_stacking.embedding_dim,
        "cnn_stats_embedding_xgb": 2 * config.single_stacking.embedding_dim + 26,
    }
    for relative in (
        "model_comparison.csv",
        "class_metrics.csv",
        "predictions.csv",
        "bootstrap_comparison.csv",
        "feature_fusion_split.csv",
        "cnn_embedding_xgb_feature_importance.csv",
        "cnn_stats_embedding_xgb_feature_importance.csv",
        "figures/confusion_cnn_embedding_xgb.png",
        "figures/confusion_cnn_stats_embedding_xgb.png",
        "figures/training_cnn_embedding_xgb.png",
        "figures/training_cnn_stats_embedding_xgb.png",
        "models/cnn_embedding_xgb.json",
        "models/cnn_stats_embedding_xgb.json",
        "metrics_summary.json",
        "EXPERIMENT_RESULT.md",
    ):
        assert (feature_output / relative).exists(), relative
    importance = pd.read_csv(feature_output / "cnn_stats_embedding_xgb_feature_importance.csv")
    assert not importance["feature"].str.contains("sensor", case=False).any()


def test_optimized_single_cwt_cpu_end_to_end(tmp_path: Path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "optimized_output"
    generate_standardized_dataset(data_dir, n_hours=14, samples_per_hour=128)
    config = load_config(Path(__file__).parents[1] / "configs" / "optimized_single_cwt_smoke.yaml")
    dataset = open_dataset(
        data_dir,
        sample_rate_hz=config.sample_rate_hz,
        samples_per_hour=config.samples_per_hour,
        expected_hours=config.expected_hours,
        expected_sensors=config.expected_sensors,
    )
    result = run_optimized_single_cwt_xgb(dataset, config, output_dir)
    assert result["status"] == "completed_exploratory_test_reuse"
    assert result["feature_dimensions"] == {
        "logits_xgb_fusion": 21,
        "cnn_embedding_stats_xgb": 104,
    }
    assert result["cwt_shape"] == [1, 16, 64]
    for relative in (
        "model_comparison.csv",
        "class_metrics.csv",
        "predictions.csv",
        "bootstrap_comparison.csv",
        "metrics_summary.json",
        "EXPERIMENT_RESULT.md",
        "figures/training_optimized_1dcnn.png",
        "figures/training_single_cwt_64x512_2dcnn.png",
        "figures/training_cnn_embedding_stats_xgb.png",
        "figures/confusion_cnn_embedding_stats_xgb.png",
        "models/optimized_1dcnn.pt",
        "models/single_cwt_64x512_2dcnn.pt",
        "models/cnn_embedding_stats_xgb.json",
    ):
        assert (output_dir / relative).exists(), relative
    importance = pd.read_csv(output_dir / "cnn_embedding_stats_xgb_feature_importance.csv")
    assert importance.shape[0] == 104
    assert not importance["feature"].str.contains("sensor", case=False).any()
