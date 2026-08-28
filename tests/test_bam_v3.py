from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from shm_anomaly.bam_v2_models import V2_AUX_FEATURE_NAMES
from shm_anomaly.bam_v3 import run_bam_v3_fusion
from shm_anomaly.bam_v3_models import (
    EXPERT_NAMES,
    BAMCWTNetV3,
    FullEpochRandomSampler,
    FusionInputs,
    ReliabilityResidualFusion,
)
from shm_anomaly.config import load_config
from shm_anomaly.data import open_dataset
from shm_anomaly.splits import proportional_hour_split, validation_hour_subsplit
from shm_anomaly.synthetic import generate_standardized_dataset


def _random_v3_batch(batch: int = 2):
    return (
        torch.rand(batch, 1, 8, 16),
        torch.rand(batch, 1, 8, 16),
        torch.rand(batch, 1, 8, 16),
        torch.rand(batch, 3, 16),
        torch.rand(batch, 2, 32),
        torch.rand(batch, len(V2_AUX_FEATURE_NAMES)),
    )


def test_full_epoch_sampler_visits_every_index_once():
    sampler = FullEpochRandomSampler(101, 123)
    first = list(iter(sampler))
    sampler.set_epoch(1)
    second = list(iter(sampler))
    assert sorted(first) == list(range(101))
    assert sorted(second) == list(range(101))
    assert len(set(first)) == 101
    assert first != second


def test_v3_shapes_reliability_attention_and_gradients():
    config = load_config(Path(__file__).parents[1] / "configs" / "bam_v3_smoke.yaml")
    model = BAMCWTNetV3(len(V2_AUX_FEATURE_NAMES), config.bam_v2, config.bam_v3)
    output = model(*_random_v3_batch())
    assert output["logits"].shape == (2, 7)
    assert output["embedding"].shape == (2, config.bam_v3.token_dim)
    assert output["reliability"].shape == (2, 6)
    assert output["attention"].shape == (2, 7, 6)
    assert output["cwt_logits"].shape == (2, 3, 7)
    assert output["peak_logits"].shape == (2, 2)
    assert output["slow_logits"].shape == (2, 3)
    assert torch.all((output["reliability"] >= 0.5) & (output["reliability"] <= 1.5))
    assert torch.allclose(output["attention"].sum(dim=-1), torch.ones(2, 7), atol=1e-5)
    loss = sum(value.mean() for key, value in output.items() if key.endswith("logits"))
    loss.backward()
    for name in ("low_encoder", "mid_encoder", "high_encoder", "peak_encoder", "slow_encoder"):
        module = getattr(model, name)
        assert any(parameter.grad is not None for parameter in module.parameters())


def test_reliability_fusion_gate_and_specialist_scope():
    batch = 5
    model = ReliabilityResidualFusion()
    inputs = FusionInputs(
        stats_logits=torch.randn(batch, 7),
        network_logits=torch.randn(batch, 7),
        peak_logits=torch.randn(batch, 2),
        slow_logits=torch.randn(batch, 3),
        attention=torch.softmax(torch.randn(batch, 7, len(EXPERT_NAMES)), dim=-1),
    )
    with torch.no_grad():
        model.specialist_strength.copy_(torch.tensor([0.2, -0.1, 0.3]))
    output = model(inputs)
    assert output["gates"].shape == (batch, 7)
    assert torch.all((output["gates"] >= 0.1) & (output["gates"] <= 0.9))
    forbidden = output["correction"][:, [0, 1, 2, 4]]
    assert torch.count_nonzero(forbidden) == 0
    assert torch.count_nonzero(output["correction"][:, [3, 5, 6]]) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_v3_cuda_small_training_step():
    config = load_config(Path(__file__).parents[1] / "configs" / "bam_v3_smoke.yaml")
    model = BAMCWTNetV3(len(V2_AUX_FEATURE_NAMES), config.bam_v2, config.bam_v3).cuda()
    batch = tuple(value.cuda() for value in _random_v3_batch())
    target = torch.tensor([0, 3], device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    output = model(*batch)
    loss = torch.nn.functional.cross_entropy(output["logits"], target)
    loss = loss + 0.05 * sum(
        torch.nn.functional.cross_entropy(output["cwt_logits"][:, index], target)
        for index in range(3)
    )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)


def test_v3_split_has_four_disjoint_hour_sets(tmp_path: Path):
    data_dir = tmp_path / "data"
    generate_standardized_dataset(data_dir, n_hours=14, samples_per_hour=512)
    config = load_config(Path(__file__).parents[1] / "configs" / "bam_v3_smoke.yaml")
    dataset = open_dataset(
        data_dir,
        sample_rate_hz=config.sample_rate_hz,
        samples_per_hour=config.samples_per_hour,
        expected_hours=config.expected_hours,
        expected_sensors=config.expected_sensors,
    )
    split = proportional_hour_split(
        dataset.records,
        seed=config.split.seed,
        search_iterations=config.bam_v3.split_search_iterations,
        balance_sensor_classes=True,
    )
    validation = validation_hour_subsplit(
        split.validation_indices,
        dataset.records,
        base_hours=2,
        seed=config.bam_v3.validation_split_seed,
        search_iterations=config.bam_v3.validation_split_search_iterations,
    )
    hour_sets = [
        set(split.train_hours),
        set(validation.base_select_hours),
        set(validation.fusion_fit_hours),
        set(split.test_hours),
    ]
    for left in range(4):
        for right in range(left + 1, 4):
            assert not (hour_sets[left] & hour_sets[right])


def test_v3_cpu_end_to_end(tmp_path: Path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "output"
    generate_standardized_dataset(data_dir, n_hours=14, samples_per_hour=512)
    config = load_config(Path(__file__).parents[1] / "configs" / "bam_v3_smoke.yaml")
    dataset = open_dataset(
        data_dir,
        sample_rate_hz=config.sample_rate_hz,
        samples_per_hour=config.samples_per_hour,
        expected_hours=config.expected_hours,
        expected_sensors=config.expected_sensors,
    )
    result = run_bam_v3_fusion(dataset, config, output_dir)
    assert result["status"] == "completed"
    assert result["split"]["train_samples"] == 56
    assert result["split"]["base_select_samples"] == 14
    assert result["split"]["fusion_fit_samples"] == 7
    assert result["split"]["test_samples"] == 21
    assert set(result["models"]) == set(
        (
            "bam_v2_retrained",
            "stats_xgb",
            "bam_v3_network",
            "fixed_mean_fusion",
            "bam_v3_reliability_fusion",
        )
    )
    for relative in (
        "metrics_summary.json",
        "EXPERIMENT_RESULT.md",
        "split_assignments.csv",
        "model_comparison.csv",
        "class_metrics.csv",
        "predictions.csv",
        "class_branch_attention.csv",
        "fusion_gate_summary.csv",
        "calibration_metrics.csv",
        "bootstrap_comparison.csv",
        "figures/training_bam_v2_retrained.png",
        "figures/training_bam_v3_network.png",
        "figures/training_reliability_fusion.png",
        "figures/confusion_bam_v3_reliability_fusion.png",
        "figures/reliability_diagram.png",
        "models/bam_v3_network.pt",
        "models/reliability_fusion.pt",
    ):
        assert (output_dir / relative).exists()
    assert not (output_dir / "ablation_results.csv").exists()
    split_frame = pd.read_csv(output_dir / "split_assignments.csv")
    assert "sensor_id" in split_frame.columns
    assert "sensor_id" not in V2_AUX_FEATURE_NAMES
    checkpoint = torch.load(output_dir / "models" / "reliability_fusion.pt", weights_only=False)
    fusion_indices = set(split_frame.loc[split_frame["validation_role"] == "fusion_fit", "index"])
    test_indices = set(split_frame.loc[split_frame["partition"] == "test", "index"])
    assert set(checkpoint["fusion_fit_indices"].tolist()) == fusion_indices
    assert not (set(checkpoint["fusion_fit_indices"].tolist()) & test_indices)
