from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import h5py
import numpy as np
from scipy.io import loadmat, whosmat

from .constants import CLASS_NAMES, N_CLASSES, sensor_direction


@dataclass(frozen=True)
class SampleRecord:
    index: int
    hour_index: int
    day_index: int
    hour_of_day: int
    sensor_id: int
    direction: str
    label: int
    source_file: str
    source_key: str
    source_layout: str
    source_hour: int


class SignalDataset(Protocol):
    records: list[SampleRecord]
    sample_rate_hz: float
    samples_per_hour: int

    def load_signal(self, index: int) -> np.ndarray: ...


def _natural_key(path: Path) -> list[object]:
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def _numeric_arrays_from_mat(path: Path) -> dict[str, np.ndarray]:
    try:
        raw = loadmat(path, squeeze_me=False, struct_as_record=False)
        return {
            key: np.asarray(value)
            for key, value in raw.items()
            if not key.startswith("__") and isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number)
        }
    except (NotImplementedError, ValueError, OSError):
        result: dict[str, np.ndarray] = {}
        with h5py.File(path, "r") as handle:
            def visitor(name: str, obj: object) -> None:
                if isinstance(obj, h5py.Dataset) and np.issubdtype(obj.dtype, np.number):
                    result[name] = np.asarray(obj)

            handle.visititems(visitor)
        return result


def _numeric_array_shapes(path: Path) -> dict[str, tuple[int, ...]]:
    try:
        return {name: tuple(shape) for name, shape, _dtype in whosmat(path)}
    except (NotImplementedError, ValueError, OSError):
        result: dict[str, tuple[int, ...]] = {}
        with h5py.File(path, "r") as handle:
            def visitor(name: str, obj: object) -> None:
                if isinstance(obj, h5py.Dataset) and np.issubdtype(obj.dtype, np.number):
                    result[name] = tuple(obj.shape)

            handle.visititems(visitor)
        return result


def _find_label_matrix(path: Path, expected_hours: int, expected_sensors: int) -> np.ndarray:
    try:
        with h5py.File(path, "r") as handle:
            manual_key = "info/label/manual"
            if manual_key in handle:
                manual = handle[manual_key]
                references = np.asarray(manual).reshape(-1)
                if references.size == expected_sensors and h5py.check_dtype(ref=manual.dtype) is not None:
                    columns: list[np.ndarray] = []
                    for reference in references:
                        values = np.asarray(handle[reference]).reshape(-1)
                        if values.size != expected_hours:
                            raise ValueError(
                                f"Referenced manual-label vector has {values.size} values; expected {expected_hours}"
                            )
                        columns.append(values)
                    labels = np.stack(columns, axis=1)
                    return _normalize_labels(labels)
    except (OSError, ValueError):
        pass
    arrays = _numeric_arrays_from_mat(path)
    candidates: list[tuple[int, str, np.ndarray]] = []
    for key, arr in arrays.items():
        squeezed = np.squeeze(arr)
        if squeezed.ndim != 2:
            continue
        score = 0
        if squeezed.shape == (expected_hours, expected_sensors):
            score += 100
        if squeezed.shape == (expected_sensors, expected_hours):
            score += 90
        if expected_sensors in squeezed.shape:
            score += 10
        if "label" in key.lower():
            score += 20
        candidates.append((score, key, squeezed))
    if not candidates:
        raise ValueError(f"No numeric 2-D label matrix found in {path}")
    score, key, labels = max(candidates, key=lambda item: item[0])
    if score < 10:
        raise ValueError(f"No label candidate with {expected_sensors} sensors found in {path}")
    if labels.shape[1] != expected_sensors and labels.shape[0] == expected_sensors:
        labels = labels.T
    if labels.shape[1] != expected_sensors:
        raise ValueError(f"Label matrix {key!r} has shape {labels.shape}; expected (*, {expected_sensors})")
    return _normalize_labels(labels)


def _normalize_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    unique = set(np.unique(labels).tolist())
    if unique <= set(range(1, N_CLASSES + 1)):
        labels = labels - 1
    elif not unique <= set(range(N_CLASSES)):
        raise ValueError(f"Unsupported labels {sorted(unique)}; expected 0..6 or 1..7")
    return labels


@dataclass(frozen=True)
class _FileBlock:
    path: Path
    key: str
    layout: str
    hours: int


def _signal_blocks(path: Path, samples_per_hour: int, n_sensors: int) -> list[_FileBlock]:
    arrays = _numeric_array_shapes(path)
    blocks: list[_FileBlock] = []
    for key, raw_shape in arrays.items():
        shape = tuple(dimension for dimension in raw_shape if dimension != 1)
        if len(shape) != 2:
            continue
        if shape[1] == n_sensors and shape[0] % samples_per_hour == 0:
            blocks.append(_FileBlock(path, key, "time_sensor", shape[0] // samples_per_hour))
        elif shape[0] == n_sensors and shape[1] % samples_per_hour == 0:
            blocks.append(_FileBlock(path, key, "sensor_time", shape[1] // samples_per_hour))
    if len(blocks) > 1:
        exact_named = [block for block in blocks if any(token in block.key.lower() for token in ("data", "acc", "signal"))]
        if len(exact_named) == 1:
            return exact_named
        raise ValueError(f"Ambiguous signal arrays in {path}: {[b.key for b in blocks]}")
    return blocks


@lru_cache(maxsize=2)
def _load_v7_array(path: str, key: str) -> np.ndarray:
    return np.asarray(loadmat(path, variable_names=[key])[key])


class MatProject2Dataset:
    def __init__(
        self,
        records: list[SampleRecord],
        *,
        sample_rate_hz: float,
        samples_per_hour: int,
    ) -> None:
        self.records = records
        self.sample_rate_hz = sample_rate_hz
        self.samples_per_hour = samples_per_hour

    def _slice_hdf5(self, rec: SampleRecord) -> np.ndarray:
        start = rec.source_hour * self.samples_per_hour
        stop = start + self.samples_per_hour
        with h5py.File(rec.source_file, "r") as handle:
            data = handle[rec.source_key]
            if rec.source_layout == "time_sensor":
                signal = data[start:stop, rec.sensor_id - 1]
            else:
                signal = data[rec.sensor_id - 1, start:stop]
            return np.asarray(signal, dtype=np.float32).reshape(-1)

    def load_signal(self, index: int) -> np.ndarray:
        rec = self.records[index]
        start = rec.source_hour * self.samples_per_hour
        stop = start + self.samples_per_hour
        try:
            arr = _load_v7_array(rec.source_file, rec.source_key)
            if rec.source_layout == "time_sensor":
                signal = arr[start:stop, rec.sensor_id - 1]
            else:
                signal = arr[rec.sensor_id - 1, start:stop]
            result = np.asarray(signal, dtype=np.float32).reshape(-1)
        except (NotImplementedError, ValueError, OSError, KeyError):
            result = self._slice_hdf5(rec)
        if result.size != self.samples_per_hour:
            raise ValueError(f"Sample {index} has {result.size} values, expected {self.samples_per_hour}")
        return result


class NpzSignalDataset:
    """Standardized compact format used by tests and synthetic smoke runs."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._data = np.load(self.path, mmap_mode="r", allow_pickle=False)
        self.signals = self._data["signals"]
        labels = np.asarray(self._data["labels"], dtype=np.int64)
        hours = np.asarray(self._data["hour_index"], dtype=np.int64)
        sensors = np.asarray(self._data["sensor_id"], dtype=np.int64)
        self.sample_rate_hz = float(np.asarray(self._data["sample_rate_hz"]).item())
        self.samples_per_hour = int(self.signals.shape[1])
        if self.signals.shape[0] != labels.size or labels.size != hours.size or hours.size != sensors.size:
            raise ValueError("Standardized NPZ arrays have inconsistent first dimensions")
        self.records = [
            SampleRecord(
                index=i,
                hour_index=int(hours[i]),
                day_index=int(hours[i] // 24),
                hour_of_day=int(hours[i] % 24),
                sensor_id=int(sensors[i]),
                direction=sensor_direction(int(sensors[i])),
                label=int(labels[i]),
                source_file=str(self.path),
                source_key="signals",
                source_layout="sample_time",
                source_hour=i,
            )
            for i in range(labels.size)
        ]

    def load_signal(self, index: int) -> np.ndarray:
        return np.asarray(self.signals[index], dtype=np.float32).copy()


def open_dataset(
    data_dir: str | Path,
    *,
    sample_rate_hz: float,
    samples_per_hour: int,
    expected_hours: int,
    expected_sensors: int,
) -> SignalDataset:
    data_dir = Path(data_dir)
    standardized = data_dir / "standardized.npz"
    if standardized.exists():
        return NpzSignalDataset(standardized)
    label_path = data_dir / "label.mat"
    if not label_path.exists():
        raise FileNotFoundError(
            f"Missing {label_path}. Place the official Project 2 label.mat and signal .mat files in {data_dir}."
        )
    labels = _find_label_matrix(label_path, expected_hours, expected_sensors)
    files = sorted((p for p in data_dir.rglob("*.mat") if p.resolve() != label_path.resolve()), key=_natural_key)
    blocks: list[_FileBlock] = []
    for path in files:
        blocks.extend(_signal_blocks(path, samples_per_hour, expected_sensors))
    total_hours = sum(block.hours for block in blocks)
    if total_hours != labels.shape[0]:
        raise ValueError(
            f"Signal files describe {total_hours} hours but label.mat describes {labels.shape[0]}. "
            "Check file completeness and array orientation."
        )
    records: list[SampleRecord] = []
    global_hour = 0
    for block in blocks:
        for source_hour in range(block.hours):
            for sensor_index in range(expected_sensors):
                sensor_id = sensor_index + 1
                records.append(
                    SampleRecord(
                        index=len(records),
                        hour_index=global_hour,
                        day_index=global_hour // 24,
                        hour_of_day=global_hour % 24,
                        sensor_id=sensor_id,
                        direction=sensor_direction(sensor_id),
                        label=int(labels[global_hour, sensor_index]),
                        source_file=str(block.path),
                        source_key=block.key,
                        source_layout=block.layout,
                        source_hour=source_hour,
                    )
                )
            global_hour += 1
    return MatProject2Dataset(records, sample_rate_hz=sample_rate_hz, samples_per_hour=samples_per_hour)


def audit_dataset(dataset: SignalDataset, *, inspect_signals: bool = True) -> dict[str, object]:
    records = dataset.records
    labels = Counter(rec.label for rec in records)
    sensors = Counter(rec.sensor_id for rec in records)
    days = Counter(rec.day_index for rec in records)
    report: dict[str, object] = {
        "material_passport": {
            "origin_skill": "academic-research-suite/experiment-agent",
            "origin_mode": "run",
            "verification_status": "UNVERIFIED",
            "version_label": "data_audit_v1",
        },
        "n_samples": len(records),
        "n_hours": len({rec.hour_index for rec in records}),
        "n_sensors": len(sensors),
        "sample_rate_hz": dataset.sample_rate_hz,
        "samples_per_hour": dataset.samples_per_hour,
        "class_counts": {CLASS_NAMES[i]: labels.get(i, 0) for i in range(N_CLASSES)},
        "sensor_counts": dict(sorted(sensors.items())),
        "day_counts": dict(sorted(days.items())),
        "warnings": [],
    }
    if inspect_signals:
        nonfinite = 0
        wrong_length = 0
        probe_indices = sorted(set((0, len(records) // 2, len(records) - 1))) if records else []
        for index in probe_indices:
            signal = dataset.load_signal(index)
            nonfinite += int(np.count_nonzero(~np.isfinite(signal)))
            wrong_length += int(signal.size != dataset.samples_per_hour)
        report["signal_probe"] = {
            "indices": probe_indices,
            "nonfinite_values": nonfinite,
            "wrong_length_samples": wrong_length,
        }
    if any(labels.get(i, 0) == 0 for i in range(N_CLASSES)):
        report["warnings"].append("At least one of the seven classes is absent.")
    return report


def write_audit(report: dict[str, object], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def records_as_dicts(dataset: SignalDataset) -> list[dict[str, object]]:
    return [asdict(record) for record in dataset.records]
