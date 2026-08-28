from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import N_CLASSES
from .data import SampleRecord


@dataclass(frozen=True)
class Fold:
    name: str
    train_indices: np.ndarray
    test_indices: np.ndarray


@dataclass(frozen=True)
class HoldoutSplit:
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray
    train_hours: np.ndarray
    validation_hours: np.ndarray
    test_hours: np.ndarray


@dataclass(frozen=True)
class ValidationSubsplit:
    base_select_indices: np.ndarray
    fusion_fit_indices: np.ndarray
    base_select_hours: np.ndarray
    fusion_fit_hours: np.ndarray


def _largest_remainder_counts(total: int, fractions: tuple[float, ...]) -> np.ndarray:
    raw = np.asarray(fractions, dtype=np.float64) * total
    counts = np.floor(raw).astype(np.int64)
    remainder = total - int(counts.sum())
    if remainder:
        order = np.argsort(-(raw - counts), kind="stable")
        counts[order[:remainder]] += 1
    return counts


def proportional_hour_split(
    records: list[SampleRecord],
    *,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
    test_fraction: float = 0.20,
    seed: int = 20260825,
    stratified: bool = True,
    search_iterations: int = 512,
    balance_sensor_classes: bool = False,
    sensor_balance_weight: float = 1.0,
    target_class_counts: np.ndarray | None = None,
) -> HoldoutSplit:
    """Create one deterministic grouped holdout split without splitting an hour."""
    fractions = (train_fraction, validation_fraction, test_fraction)
    if not np.isclose(sum(fractions), 1.0) or any(value <= 0 for value in fractions):
        raise ValueError("train/validation/test fractions must be positive and sum to 1")
    hours = np.asarray([record.hour_index for record in records], dtype=np.int64)
    labels = np.asarray([record.label for record in records], dtype=np.int64)
    unique_hours = np.unique(hours)
    if unique_hours.size < 3:
        raise ValueError("Need at least three unique hours for a holdout split")
    target_sizes = _largest_remainder_counts(unique_hours.size, fractions)
    if np.any(target_sizes == 0):
        raise ValueError("Every holdout partition must contain at least one hour")

    group_counts = np.stack(
        [np.bincount(labels[hours == hour], minlength=N_CLASSES) for hour in unique_hours]
    ).astype(np.int64)
    total_counts = group_counts.sum(axis=0)
    sensor_ids = np.asarray([record.sensor_id for record in records], dtype=np.int64)
    unique_sensors = np.unique(sensor_ids)
    sensor_group_counts = None
    sensor_totals = None
    if balance_sensor_classes:
        hour_position = {int(value): index for index, value in enumerate(unique_hours)}
        sensor_position = {int(value): index for index, value in enumerate(unique_sensors)}
        sensor_group_counts = np.zeros(
            (unique_hours.size, unique_sensors.size, N_CLASSES), dtype=np.int64
        )
        for hour, sensor, label in zip(hours, sensor_ids, labels):
            sensor_group_counts[hour_position[int(hour)], sensor_position[int(sensor)], int(label)] += 1
        sensor_totals = sensor_group_counts.sum(axis=0)
    rng = np.random.default_rng(seed)
    best: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    best_score = np.inf
    iterations = search_iterations if stratified else 1
    boundaries = np.cumsum(target_sizes)
    if target_class_counts is not None:
        target_class_counts = np.asarray(target_class_counts, dtype=np.int64)
        if target_class_counts.shape != (3, N_CLASSES):
            raise ValueError("target_class_counts must have shape (3, 7)")
        if not np.array_equal(target_class_counts.sum(axis=0), total_counts):
            raise ValueError("target_class_counts do not sum to the dataset class counts")
    for _ in range(iterations):
        permutation = rng.permutation(unique_hours.size)
        parts = np.split(permutation, boundaries[:-1])
        class_counts = [group_counts[part].sum(axis=0) for part in parts]
        if any(np.any(counts == 0) for counts in class_counts):
            continue
        if stratified:
            overall = total_counts / max(total_counts.sum(), 1)
            if target_class_counts is not None:
                target_error = float(
                    np.abs(np.stack(class_counts) - target_class_counts).sum()
                )
                score = target_error * 1_000_000.0
            else:
                score = sum(
                    float(np.abs(counts / max(counts.sum(), 1) - overall).sum())
                    for counts in class_counts
                )
            if balance_sensor_classes and sensor_group_counts is not None and sensor_totals is not None:
                expected = np.asarray(fractions, dtype=np.float64)[:, None, None] * sensor_totals[None, :, :]
                actual = np.stack([sensor_group_counts[part].sum(axis=0) for part in parts])
                scale = np.sqrt(sensor_totals.astype(np.float64) + 1.0)[None, :, :]
                sensor_score = float(np.mean(np.abs(actual - expected) / scale))
                score += float(sensor_balance_weight) * sensor_score
        else:
            score = 0.0
        if score < best_score:
            best_score = score
            best = tuple(unique_hours[part] for part in parts)  # type: ignore[assignment]
    if best is None:
        raise ValueError("Unable to create grouped 60/20/20 partitions containing all seven classes")

    train_hours, validation_hours, test_hours = best
    train_indices = np.flatnonzero(np.isin(hours, train_hours))
    validation_indices = np.flatnonzero(np.isin(hours, validation_hours))
    test_indices = np.flatnonzero(np.isin(hours, test_hours))
    hour_sets = [set(values.tolist()) for values in best]
    if hour_sets[0] & hour_sets[1] or hour_sets[0] & hour_sets[2] or hour_sets[1] & hour_sets[2]:
        raise AssertionError("Hour leakage detected in proportional holdout split")
    return HoldoutSplit(
        train_indices,
        validation_indices,
        test_indices,
        np.asarray(train_hours, dtype=np.int64),
        np.asarray(validation_hours, dtype=np.int64),
        np.asarray(test_hours, dtype=np.int64),
    )


def validation_hour_subsplit(
    validation_indices: np.ndarray,
    records: list[SampleRecord],
    *,
    base_hours: int,
    seed: int,
    search_iterations: int,
    balance_sensor_classes: bool = True,
    target_base_counts: np.ndarray | None = None,
    hour_order: np.ndarray | None = None,
) -> ValidationSubsplit:
    """Split a locked validation partition into disjoint grouped selection/fusion sets."""
    validation_indices = np.asarray(validation_indices, dtype=np.int64)
    hours = np.asarray([records[int(index)].hour_index for index in validation_indices], dtype=np.int64)
    labels = np.asarray([records[int(index)].label for index in validation_indices], dtype=np.int64)
    sensors = np.asarray([records[int(index)].sensor_id for index in validation_indices], dtype=np.int64)
    if hour_order is None:
        unique_hours = np.unique(hours)
    else:
        unique_hours = np.asarray(hour_order, dtype=np.int64)
        if unique_hours.size != np.unique(unique_hours).size or set(unique_hours.tolist()) != set(hours.tolist()):
            raise ValueError("hour_order must contain each validation hour exactly once")
    if not 0 < base_hours < unique_hours.size:
        raise ValueError("base_hours must leave at least one fusion-fit hour")
    group_counts = np.stack(
        [np.bincount(labels[hours == hour], minlength=N_CLASSES) for hour in unique_hours]
    )
    total = group_counts.sum(axis=0)
    unique_sensors = np.unique(sensors)
    hour_position = {int(value): index for index, value in enumerate(unique_hours)}
    sensor_position = {int(value): index for index, value in enumerate(unique_sensors)}
    sensor_groups = np.zeros((unique_hours.size, unique_sensors.size, N_CLASSES), dtype=np.int64)
    for hour, sensor, label in zip(hours, sensors, labels):
        sensor_groups[hour_position[int(hour)], sensor_position[int(sensor)], int(label)] += 1
    sensor_total = sensor_groups.sum(axis=0)
    fraction = base_hours / unique_hours.size
    rng = np.random.default_rng(seed)
    best_parts: tuple[np.ndarray, np.ndarray] | None = None
    best_score = np.inf
    if target_base_counts is not None:
        target_base_counts = np.asarray(target_base_counts, dtype=np.int64)
        if target_base_counts.shape != (N_CLASSES,):
            raise ValueError("target_base_counts must have shape (7,)")
        if np.any(target_base_counts <= 0) or np.any(total - target_base_counts <= 0):
            raise ValueError("Both validation subsets must contain every class")
    for _ in range(search_iterations):
        order = rng.permutation(unique_hours.size)
        parts = (order[:base_hours], order[base_hours:])
        counts = (group_counts[parts[0]].sum(axis=0), group_counts[parts[1]].sum(axis=0))
        if np.any(counts[0] == 0) or np.any(counts[1] == 0):
            continue
        if target_base_counts is not None:
            score = float(np.abs(counts[0] - target_base_counts).sum()) * 1_000_000.0
        else:
            score = float(
                np.abs(counts[0] / counts[0].sum() - total / total.sum()).sum()
                + np.abs(counts[1] / counts[1].sum() - total / total.sum()).sum()
            )
        if balance_sensor_classes:
            expected = np.stack((fraction * sensor_total, (1.0 - fraction) * sensor_total))
            actual = np.stack((sensor_groups[parts[0]].sum(axis=0), sensor_groups[parts[1]].sum(axis=0)))
            score += float(np.mean(np.abs(actual - expected) / np.sqrt(sensor_total[None, :, :] + 1.0)))
        if score < best_score:
            best_score = score
            best_parts = parts
    if best_parts is None:
        raise ValueError("Unable to create validation base-select/fusion-fit subsets containing all classes")
    base_hours_array = np.sort(unique_hours[best_parts[0]])
    fusion_hours_array = np.sort(unique_hours[best_parts[1]])
    base_indices = validation_indices[np.isin(hours, base_hours_array)]
    fusion_indices = validation_indices[np.isin(hours, fusion_hours_array)]
    if set(base_hours_array.tolist()) & set(fusion_hours_array.tolist()):
        raise AssertionError("Hour leakage in validation subsplit")
    return ValidationSubsplit(
        base_indices,
        fusion_indices,
        base_hours_array,
        fusion_hours_array,
    )


def temporal_block_folds(records: list[SampleRecord], n_splits: int = 5) -> list[Fold]:
    days = np.asarray([rec.day_index for rec in records], dtype=np.int64)
    unique_days = np.unique(days)
    if unique_days.size < n_splits:
        raise ValueError(f"Need at least {n_splits} days, found {unique_days.size}")
    result: list[Fold] = []
    for fold_id, test_days in enumerate(np.array_split(unique_days, n_splits)):
        test_mask = np.isin(days, test_days)
        result.append(
            Fold(
                name=f"temporal_{fold_id}",
                train_indices=np.flatnonzero(~test_mask),
                test_indices=np.flatnonzero(test_mask),
            )
        )
    validate_no_group_leakage(result, days)
    return result


def sensor_stress_folds(records: list[SampleRecord], n_splits: int = 4) -> list[Fold]:
    sensor_ids = np.asarray([rec.sensor_id for rec in records], dtype=np.int64)
    by_direction: dict[str, list[int]] = {"x": [], "y": [], "z": []}
    for rec in records:
        if rec.sensor_id not in by_direction[rec.direction]:
            by_direction[rec.direction].append(rec.sensor_id)
    buckets: list[list[int]] = [[] for _ in range(n_splits)]
    for direction in ("z", "x", "y"):
        for position, sensor_id in enumerate(sorted(by_direction[direction])):
            buckets[position % n_splits].append(sensor_id)
    folds: list[Fold] = []
    for fold_id, held_out in enumerate(buckets):
        mask = np.isin(sensor_ids, held_out)
        folds.append(
            Fold(
                name=f"sensor_{fold_id}",
                train_indices=np.flatnonzero(~mask),
                test_indices=np.flatnonzero(mask),
            )
        )
    validate_no_group_leakage(folds, sensor_ids)
    return folds


def validation_split(
    train_indices: np.ndarray,
    records: list[SampleRecord],
    fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0 < fraction < 0.5:
        raise ValueError("validation fraction must be between 0 and 0.5")
    days = np.asarray([records[i].day_index for i in train_indices], dtype=np.int64)
    unique_days = np.unique(days)
    n_val = max(1, int(round(unique_days.size * fraction)))
    val_days = unique_days[-n_val:]
    is_val = np.isin(days, val_days)
    fit = train_indices[~is_val]
    val = train_indices[is_val]
    if fit.size == 0 or val.size == 0:
        raise ValueError("Unable to create non-empty fit/validation partitions")
    return fit, val


def validate_no_group_leakage(folds: list[Fold], groups: np.ndarray) -> None:
    for fold in folds:
        overlap = set(groups[fold.train_indices].tolist()) & set(groups[fold.test_indices].tolist())
        if overlap:
            raise AssertionError(f"Group leakage in {fold.name}: {sorted(overlap)[:5]}")
