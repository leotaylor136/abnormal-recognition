from pathlib import Path

import torch

from shm_anomaly.bam import run_bam_holdout
from shm_anomaly.bam_models import AUX_FEATURE_NAMES, BAMCWTNet
from shm_anomaly.config import load_config
from shm_anomaly.data import open_dataset
from shm_anomaly.synthetic import generate_standardized_dataset


def test_bam_model_shapes():
    config = load_config(Path(__file__).parents[1] / "configs" / "bam_smoke.yaml")
    model = BAMCWTNet(len(AUX_FEATURE_NAMES), config.bam)
    logits, embedding, gates = model(
        torch.rand(2, 3, 8, 16),
        torch.rand(2, 1, 64),
        torch.rand(2, len(AUX_FEATURE_NAMES)),
    )
    assert logits.shape == (2, 7)
    assert embedding.shape == (2, config.bam.fusion_embedding_dim)
    assert gates.shape == (2, 3)
    assert torch.allclose(gates.sum(dim=1), torch.ones(2), atol=1e-6)


def test_bam_cpu_end_to_end(tmp_path: Path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "output"
    generate_standardized_dataset(data_dir, n_hours=14, samples_per_hour=512)
    config = load_config(Path(__file__).parents[1] / "configs" / "bam_smoke.yaml")
    dataset = open_dataset(
        data_dir,
        sample_rate_hz=config.sample_rate_hz,
        samples_per_hour=config.samples_per_hour,
        expected_hours=config.expected_hours,
        expected_sensors=config.expected_sensors,
    )
    result = run_bam_holdout(dataset, config, output_dir)
    assert result["status"] == "completed"
    assert result["split"]["train_samples"] == 56
    assert result["split"]["validation_samples"] == 21
    assert result["split"]["test_samples"] == 21
    for relative in (
        "metrics_summary.json",
        "EXPERIMENT_RESULT.md",
        "class_metrics.csv",
        "predictions.csv",
        "band_gate_summary.csv",
        "figures/training_bam_cwtnet.png",
        "figures/confusion_bam_cwtnet.png",
        "models/bam_cwtnet.pt",
    ):
        assert (output_dir / relative).exists()
