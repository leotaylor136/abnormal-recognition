from __future__ import annotations

from pathlib import Path

import numpy as np


def _make_signal(label: int, length: int, fs: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(length, dtype=np.float64) / fs
    base = 0.25 * np.sin(2 * np.pi * 0.7 * t) + 0.08 * np.sin(2 * np.pi * 2.1 * t)
    base += rng.normal(0.0, 0.04, length)
    if label == 0:
        signal = base
    elif label == 1:
        signal = np.zeros(length)
        if length > 20:
            signal[: length // 20] = base[: length // 20]
    elif label == 2:
        signal = base * 0.04
    elif label == 3:
        signal = base.copy()
        positions = rng.choice(length, size=max(1, length // 200), replace=False)
        signal[positions] += rng.choice((-1.0, 1.0), size=positions.size) * rng.uniform(4.0, 8.0, positions.size)
    elif label == 4:
        signal = 0.8 * np.sign(np.sin(2 * np.pi * 0.08 * t)) + rng.normal(0.0, 0.03, length)
    elif label == 5:
        signal = base + np.linspace(-1.0, 1.0, length)
    elif label == 6:
        signal = base + np.cumsum(rng.normal(0.0, 0.015, length))
    else:
        raise ValueError(label)
    return signal.astype(np.float32)


def generate_standardized_dataset(
    output_dir: str | Path,
    *,
    n_hours: int = 14,
    sensor_ids: tuple[int, ...] = (1, 2, 3, 4, 30, 32, 34),
    samples_per_hour: int = 512,
    sample_rate_hz: float = 20.0,
    seed: int = 20260824,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    signals: list[np.ndarray] = []
    labels: list[int] = []
    hours: list[int] = []
    sensors: list[int] = []
    for day in range(n_hours):
        for sensor_position, sensor_id in enumerate(sensor_ids):
            label = (day + sensor_position) % 7
            signals.append(_make_signal(label, samples_per_hour, sample_rate_hz, rng))
            labels.append(label)
            hours.append(day * 24)
            sensors.append(sensor_id)
    path = output_dir / "standardized.npz"
    np.savez_compressed(
        path,
        signals=np.stack(signals),
        labels=np.asarray(labels, dtype=np.int64),
        hour_index=np.asarray(hours, dtype=np.int64),
        sensor_id=np.asarray(sensors, dtype=np.int64),
        sample_rate_hz=np.asarray(sample_rate_hz, dtype=np.float64),
    )
    return path
