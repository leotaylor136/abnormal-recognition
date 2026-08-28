from pathlib import Path

import numpy as np
import torch

from shm_anomaly.bam_v2 import run_bam_v2_holdout
from shm_anomaly.bam_v2_models import (
    V2_AUX_FEATURE_NAMES,
    BAMCWTNetV2,
    peak_map,
    slow_map,
)
from shm_anomaly.config import load_config
from shm_anomaly.data import open_dataset
from shm_anomaly.features import fine_low_cwt_scalogram
from shm_anomaly.synthetic import generate_standardized_dataset


def test_v2_preprocessing_shapes_and_peak_preservation():
    config = load_config(Path(__file__).parents[1] / "configs" / "bam_v2_smoke.yaml")
    time = np.arange(512, dtype=np.float64) / 20.0
    signal = np.sin(2 * np.pi * 0.1 * time)
    low = fine_low_cwt_scalogram(signal, 20.0, config.bam_v2)
    assert low.shape == (1, 8, 16)

    clean = np.zeros(512, dtype=np.float64)
    impulse = clean.copy()
    impulse[257] = 100.0
    clean_map = peak_map(clean, 16)
    impulse_map = peak_map(impulse, 16)
    assert clean_map.shape == (3, 16)
    assert impulse_map.shape == (3, 16)
    assert float(impulse_map[0].max()) > float(clean_map[0].max()) + 1.0
    assert float(impulse_map[1].max()) > float(clean_map[1].max()) + 1.0


def test_slow_map_preserves_signed_baseline_offset():
    upward = np.linspace(0.0, 2.0, 512)
    downward = np.linspace(0.0, -2.0, 512)
    up_map = slow_map(upward, 32, (0.0, 1.0))
    down_map = slow_map(downward, 32, (0.0, 1.0))
    assert up_map.shape == (2, 32)
    assert down_map.shape == (2, 32)
    assert up_map[1, -1] > up_map[1, 0]
    assert down_map[1, -1] < down_map[1, 0]


def test_bam_v2_model_shapes_and_gates():
    config = load_config(Path(__file__).parents[1] / "configs" / "bam_v2_smoke.yaml")
    model = BAMCWTNetV2(len(V2_AUX_FEATURE_NAMES), config.bam_v2)
    logits, embedding, gates = model(
        torch.rand(2, 1, 8, 16),
        torch.rand(2, 1, 8, 16),
        torch.rand(2, 1, 8, 16),
        torch.rand(2, 3, 16),
        torch.rand(2, 2, 32),
        torch.rand(2, len(V2_AUX_FEATURE_NAMES)),
    )
    assert logits.shape == (2, 7)
    assert embedding.shape == (2, config.bam_v2.fusion_embedding_dim)
    assert gates.shape == (2, 5)
    assert torch.allclose(gates[:, :3].sum(dim=1), torch.ones(2), atol=1e-6)
    assert torch.all((gates[:, 3:] >= 0.0) & (gates[:, 3:] <= 1.0))


def test_bam_v2_cpu_end_to_end(tmp_path: Path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "output"
    generate_standardized_dataset(data_dir, n_hours=14, samples_per_hour=512)
    config = load_config(Path(__file__).parents[1] / "configs" / "bam_v2_smoke.yaml")
    dataset = open_dataset(
        data_dir,
        sample_rate_hz=config.sample_rate_hz,
        samples_per_hour=config.samples_per_hour,
        expected_hours=config.expected_hours,
        expected_sensors=config.expected_sensors,
    )
    result = run_bam_v2_holdout(dataset, config, output_dir)
    assert result["status"] == "completed"
    assert result["split"]["train_samples"] == 56
    assert result["split"]["validation_samples"] == 21
    assert result["split"]["test_samples"] == 21
    assert set(result["models"]) == {
        "bam_v1_retrained",
        "bam_v2_network",
        "stats_xgb",
        "bam_v2_fusion",
    }
    for relative in (
        "metrics_summary.json",
        "EXPERIMENT_RESULT.md",
        "model_comparison.csv",
        "class_metrics.csv",
        "predictions.csv",
        "branch_gate_summary.csv",
        "bootstrap_comparison.csv",
        "figures/training_bam_v2_network.png",
        "figures/confusion_bam_v2_fusion.png",
        "models/bam_v2_network.pt",
        "models/bam_v2_fusion.json",
    ):
        assert (output_dir / relative).exists()
    assert not (output_dir / "ablation_results.csv").exists()
