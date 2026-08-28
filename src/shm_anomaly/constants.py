from __future__ import annotations

CLASS_NAMES = (
    "normal",
    "missing",
    "minor",
    "outlier",
    "square",
    "trend",
    "drift",
)
N_CLASSES = len(CLASS_NAMES)
N_SENSORS = 38
N_HOURS = 744
SAMPLE_RATE_HZ = 20.0
SAMPLES_PER_HOUR = 72_000

X_SENSORS = frozenset((2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 29, 31, 33, 36))
Y_SENSORS = frozenset((1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 35, 38))
Z_SENSORS = frozenset((30, 32, 34, 37))


def sensor_direction(sensor_id: int) -> str:
    if sensor_id in X_SENSORS:
        return "x"
    if sensor_id in Y_SENSORS:
        return "y"
    if sensor_id in Z_SENSORS:
        return "z"
    raise ValueError(f"Unknown IPC-SHM sensor id: {sensor_id}")

