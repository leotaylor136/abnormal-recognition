from pathlib import Path

import numpy as np

from shm_anomaly.config import CWTChannelConfig, ThreeChannelCWTConfig, load_config
from shm_anomaly.data import NpzSignalDataset, open_dataset
from shm_anomaly.features import ThreeChannelCWTScaler, three_channel_cwt_scalogram
from shm_anomaly.holdout import run_holdout
from shm_anomaly.splits import proportional_hour_split
from shm_anomaly.synthetic import generate_standardized_dataset


def test_proportional_hour_split_is_grouped_and_complete(tmp_path: Path):
    generate_standardized_dataset(tmp_path, n_hours=14, samples_per_hour=64)
    dataset = NpzSignalDataset(tmp_path / "standardized.npz")
    split = proportional_hour_split(dataset.records, seed=20260825)
    assert (split.train_hours.size, split.validation_hours.size, split.test_hours.size) == (8, 3, 3)
    assert set(split.train_hours).isdisjoint(split.validation_hours)
    assert set(split.train_hours).isdisjoint(split.test_hours)
    assert set(split.validation_hours).isdisjoint(split.test_hours)
    for indices in (split.train_indices, split.validation_indices, split.test_indices):
        assert set(dataset.records[int(index)].label for index in indices) == set(range(7))
    assert sum(map(len, (split.train_indices, split.validation_indices, split.test_indices))) == len(dataset.records)


def test_three_channel_cwt_shape_scaling_and_nyquist():
    signal = np.sin(np.linspace(0, 30, 512)).astype(np.float32)
    config = ThreeChannelCWTConfig(
        output_width=16,
        scales_per_channel=8,
        channels=(
            CWTChannelConfig("low", (0.04, 0.2), 64),
            CWTChannelConfig("mid", (0.2, 1.0), 128),
            CWTChannelConfig("high", (1.0, 4.0), 256),
        ),
    )
    image = three_channel_cwt_scalogram(signal, 20.0, config)
    assert image.shape == (3, 8, 16)
    assert np.isfinite(image).all()
    scaler = ThreeChannelCWTScaler.fit([image], 0.01, 0.99, seed=1)
    normalized = scaler.transform(image)
    assert normalized.shape == image.shape
    assert normalized.dtype == np.float32
    assert 0.0 <= normalized.min() <= normalized.max() <= 1.0

    invalid = ThreeChannelCWTConfig(
        output_width=16,
        scales_per_channel=8,
        channels=(
            CWTChannelConfig("low", (0.04, 0.2), 64),
            CWTChannelConfig("mid", (0.2, 1.0), 128),
            CWTChannelConfig("high", (1.0, 6.0), 256),
        ),
    )
    try:
        three_channel_cwt_scalogram(signal, 20.0, invalid)
    except ValueError as error:
        assert "Nyquist" in str(error)
    else:
        raise AssertionError("Expected an invalid high-frequency channel to fail")


def test_holdout_cpu_end_to_end(tmp_path: Path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "outputs"
    generate_standardized_dataset(data_dir, n_hours=14, samples_per_hour=512)
    config_path = Path(__file__).parents[1] / "configs" / "holdout_smoke.yaml"
    config = load_config(config_path)
    dataset = open_dataset(
        data_dir,
        sample_rate_hz=config.sample_rate_hz,
        samples_per_hour=config.samples_per_hour,
        expected_hours=config.expected_hours,
        expected_sensors=config.expected_sensors,
    )
    result = run_holdout(dataset, config, output_dir)
    assert result["split"] == {
        "train_hours": 8,
        "validation_hours": 3,
        "test_hours": 3,
        "train_samples": 56,
        "validation_samples": 21,
        "test_samples": 21,
    }
    for name in (
        "split_assignments.csv",
        "model_comparison.csv",
        "ablation_results.csv",
        "class_metrics.csv",
        "predictions.csv",
        "metrics_summary.json",
        "EXPERIMENT_RESULT.md",
    ):
        assert (output_dir / name).exists()
    assert (output_dir / "figures" / "three_channel_cwt_example.png").exists()
    assert (output_dir / "figures" / "confusion_fusion.png").exists()
