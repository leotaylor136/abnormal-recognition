from pathlib import Path

import h5py
import numpy as np
from scipy.io import savemat

from shm_anomaly.constants import sensor_direction
from shm_anomaly.data import open_dataset


def _arrays(samples_per_hour: int = 32):
    labels = (np.arange(2 * 38).reshape(2, 38) % 7) + 1
    signals = np.arange(2 * samples_per_hour * 38, dtype=np.float32).reshape(2 * samples_per_hour, 38)
    return labels, signals


def test_v7_mat_loading(tmp_path: Path):
    labels, signals = _arrays()
    savemat(tmp_path / "label.mat", {"label": labels})
    savemat(tmp_path / "day01.mat", {"acceleration": signals})
    dataset = open_dataset(
        tmp_path,
        sample_rate_hz=20.0,
        samples_per_hour=32,
        expected_hours=2,
        expected_sensors=38,
    )
    assert len(dataset.records) == 76
    assert dataset.records[0].label == 0
    np.testing.assert_array_equal(dataset.load_signal(0), signals[:32, 0])
    np.testing.assert_array_equal(dataset.load_signal(38), signals[32:, 0])


def test_v73_hdf5_loading(tmp_path: Path):
    labels, signals = _arrays()
    with h5py.File(tmp_path / "label.mat", "w") as handle:
        handle.create_dataset("label", data=labels)
    with h5py.File(tmp_path / "signals.mat", "w") as handle:
        handle.create_dataset("data", data=signals)
    dataset = open_dataset(
        tmp_path,
        sample_rate_hz=20.0,
        samples_per_hour=32,
        expected_hours=2,
        expected_sensors=38,
    )
    np.testing.assert_array_equal(dataset.load_signal(1), signals[:32, 1])


def test_v73_nested_manual_label_references(tmp_path: Path):
    labels, signals = _arrays()
    with h5py.File(tmp_path / "label.mat", "w") as handle:
        refs = handle.create_group("#refs#")
        manual = handle.create_dataset("info/label/manual", shape=(38, 1), dtype=h5py.ref_dtype)
        for sensor in range(38):
            target = refs.create_dataset(f"sensor_{sensor:02d}", data=labels[:, sensor].reshape(2, 1))
            manual[sensor, 0] = target.ref
    savemat(tmp_path / "signals.mat", {"data": signals})
    dataset = open_dataset(
        tmp_path,
        sample_rate_hz=20.0,
        samples_per_hour=32,
        expected_hours=2,
        expected_sensors=38,
    )
    assert [dataset.records[i].label for i in range(4)] == [0, 1, 2, 3]
    np.testing.assert_array_equal(dataset.load_signal(37), signals[:32, 37])


def test_sensor_directions():
    assert sensor_direction(2) == "x"
    assert sensor_direction(1) == "y"
    assert sensor_direction(30) == "z"
