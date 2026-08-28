from pathlib import Path

import numpy as np

from shm_anomaly.config import CWTConfig
from shm_anomaly.data import NpzSignalDataset
from shm_anomaly.features import (
    STAT_FEATURE_NAMES,
    BaselineFeatureTransformer,
    cwt_scalogram,
    extract_stat_features,
)
from shm_anomaly.synthetic import generate_standardized_dataset


def test_stat_features_are_finite_and_sensitive():
    normal = np.sin(np.linspace(0, 20, 512)).astype(np.float32)
    missing = np.zeros(512, dtype=np.float32)
    outlier = normal.copy()
    outlier[100] = 100.0
    normal_features = extract_stat_features(normal, 20.0)
    missing_features = extract_stat_features(missing, 20.0)
    outlier_features = extract_stat_features(outlier, 20.0)
    assert normal_features.shape == (len(STAT_FEATURE_NAMES),)
    assert np.isfinite(normal_features).all()
    assert missing_features[STAT_FEATURE_NAMES.index("zero_rate")] > 0.99
    assert outlier_features[STAT_FEATURE_NAMES.index("max_abs_difference")] > normal_features[STAT_FEATURE_NAMES.index("max_abs_difference")]


def test_cwt_shape_and_no_per_image_normalization():
    x = np.sin(np.linspace(0, 30, 512)).astype(np.float32)
    config = CWTConfig(target_length=256, n_scales=8, output_width=32)
    image = cwt_scalogram(x, 20.0, config)
    assert image.shape == (8, 32)
    assert np.isfinite(image).all()
    assert not np.isclose(image.min(), 0.0) or not np.isclose(image.max(), 1.0)


def test_transformer_excludes_sensor_id(tmp_path: Path):
    generate_standardized_dataset(tmp_path, n_hours=4, samples_per_hour=128)
    dataset = NpzSignalDataset(tmp_path / "standardized.npz")
    indices = np.arange(len(dataset.records))
    matrix = np.stack([extract_stat_features(dataset.load_signal(int(i)), 20.0) for i in indices])
    transformer = BaselineFeatureTransformer.fit(matrix, indices, dataset)
    assert all("sensor_id" not in name for name in transformer.output_feature_names)

