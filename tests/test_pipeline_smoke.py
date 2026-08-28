from pathlib import Path

import numpy as np
import torch

from shm_anomaly.config import load_config
from shm_anomaly.data import open_dataset
from shm_anomaly.features import CWTCache, CWTScaler
from shm_anomaly.models import CWTMapDataset, RawSignalCache
from shm_anomaly.pipeline import run_all
from shm_anomaly.synthetic import generate_standardized_dataset


def test_cpu_end_to_end_smoke(tmp_path: Path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "outputs"
    generate_standardized_dataset(data_dir, n_hours=14, samples_per_hour=512)
    config_path = Path(__file__).parents[1] / "configs" / "smoke.yaml"
    config = load_config(config_path)
    dataset = open_dataset(
        data_dir,
        sample_rate_hz=config.sample_rate_hz,
        samples_per_hour=config.samples_per_hour,
        expected_hours=config.expected_hours,
        expected_sensors=config.expected_sensors,
    )
    result = run_all(dataset, config, output_dir)
    assert "temporal" in result
    assert (output_dir / "temporal" / "metrics_summary.json").exists()
    assert (output_dir / "temporal" / "predictions.csv").exists()


def test_raw_signal_cache_is_finite_and_reusable(tmp_path: Path):
    data_dir = tmp_path / "data"
    generate_standardized_dataset(data_dir, n_hours=4, samples_per_hour=128)
    config_path = Path(__file__).parents[1] / "configs" / "smoke.yaml"
    config = load_config(config_path)
    dataset = open_dataset(
        data_dir,
        sample_rate_hz=config.sample_rate_hz,
        samples_per_hour=config.samples_per_hour,
        expected_hours=config.expected_hours,
        expected_sensors=config.expected_sensors,
    )
    cache = RawSignalCache(tmp_path / "cache", target_length=64)
    first = cache.get(dataset, 0)
    second = cache.get(dataset, 0)
    assert first.shape == (1, 64)
    assert np.isfinite(first).all()
    assert np.allclose(first, second, rtol=2e-3, atol=2e-3)
    assert len(list(cache.root.glob("*.npy"))) == 1


def test_per_image_normalization_stays_float32(tmp_path: Path):
    data_dir = tmp_path / "data"
    generate_standardized_dataset(data_dir, n_hours=4, samples_per_hour=128)
    config_path = Path(__file__).parents[1] / "configs" / "smoke.yaml"
    config = load_config(config_path)
    dataset = open_dataset(
        data_dir,
        sample_rate_hz=config.sample_rate_hz,
        samples_per_hour=config.samples_per_hour,
        expected_hours=config.expected_hours,
        expected_sensors=config.expected_sensors,
    )
    cache = CWTCache(tmp_path / "cache", config.cwt)
    image = cache.get(dataset, 0)
    scaler = CWTScaler.fit([image], 0.01, 0.99)
    maps = CWTMapDataset(dataset, np.asarray([0]), cache, scaler, per_image_normalization=True)
    tensor, _ = maps[0]
    assert tensor.dtype == torch.float32
