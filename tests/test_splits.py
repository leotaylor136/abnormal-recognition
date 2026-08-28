from pathlib import Path

import numpy as np

from shm_anomaly.data import NpzSignalDataset
from shm_anomaly.splits import sensor_stress_folds, temporal_block_folds
from shm_anomaly.synthetic import generate_standardized_dataset


def test_group_splits_have_no_leakage(tmp_path: Path):
    generate_standardized_dataset(tmp_path, n_hours=14, samples_per_hour=64)
    dataset = NpzSignalDataset(tmp_path / "standardized.npz")
    for fold in temporal_block_folds(dataset.records, 2):
        train_days = {dataset.records[int(i)].day_index for i in fold.train_indices}
        test_days = {dataset.records[int(i)].day_index for i in fold.test_indices}
        assert train_days.isdisjoint(test_days)
    for fold in sensor_stress_folds(dataset.records, 2):
        train_sensors = {dataset.records[int(i)].sensor_id for i in fold.train_indices}
        test_sensors = {dataset.records[int(i)].sensor_id for i in fold.test_indices}
        assert train_sensors.isdisjoint(test_sensors)


def test_same_hour_never_crosses_temporal_fold(tmp_path: Path):
    generate_standardized_dataset(tmp_path, n_hours=10, samples_per_hour=64)
    dataset = NpzSignalDataset(tmp_path / "standardized.npz")
    for fold in temporal_block_folds(dataset.records, 2):
        train_hours = {dataset.records[int(i)].hour_index for i in fold.train_indices}
        test_hours = {dataset.records[int(i)].hour_index for i in fold.test_indices}
        assert train_hours.isdisjoint(test_hours)

