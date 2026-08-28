from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from scipy import signal as scipy_signal
from torch import nn
from torch.utils.data import Dataset

from .config import BAMV2Config
from .constants import N_CLASSES
from .data import SignalDataset
from .features import FineLowCWTCache, STAT_FEATURE_NAMES, ThreeChannelCWTCache


CWT_AMP_FEATURE_NAMES = tuple(
    f"{band}_{stat}"
    for band in ("low", "mid", "high")
    for stat in ("q50", "q90", "q99", "maximum")
)
TRANSFORMED_STAT_FEATURE_NAMES = STAT_FEATURE_NAMES + (
    "rms_ratio_to_baseline",
    "rms_robust_z_to_baseline",
    "direction_x",
    "direction_y",
    "direction_z",
)
V2_AUX_FEATURE_NAMES = CWT_AMP_FEATURE_NAMES + TRANSFORMED_STAT_FEATURE_NAMES


@dataclass
class NamedRobustScaler:
    feature_names: tuple[str, ...]
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, matrix: np.ndarray, feature_names: tuple[str, ...]) -> "NamedRobustScaler":
        values = np.asarray(matrix, dtype=np.float64)
        center = np.median(values, axis=0)
        q25, q75 = np.quantile(values, (0.25, 0.75), axis=0)
        scale = q75 - q25
        scale[scale < 1e-8] = 1.0
        return cls(feature_names, center.astype(np.float32), scale.astype(np.float32))

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        values = (np.asarray(matrix, dtype=np.float32) - self.center) / self.scale
        return np.clip(values, -8.0, 8.0).astype(np.float32)

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_names": list(self.feature_names),
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
        }


def extract_cwt_amplitude_features(
    dataset: SignalDataset,
    indices: np.ndarray,
    low_cache: FineLowCWTCache,
    three_cache: ThreeChannelCWTCache,
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    matrix = np.empty((len(indices), len(CWT_AMP_FEATURE_NAMES)), dtype=np.float32)
    for row, raw_index in enumerate(indices):
        index = int(raw_index)
        low = low_cache.get(dataset, index)[0]
        old = three_cache.get(dataset, index).astype(np.float32)
        features: list[float] = []
        for band in (low, old[1], old[2]):
            features.extend(float(value) for value in np.quantile(band, (0.50, 0.90, 0.99)))
            features.append(float(np.max(band)))
        matrix[row] = np.asarray(features, dtype=np.float32)
        if progress is not None and (row + 1) % 500 == 0:
            progress(row + 1, len(indices))
    return matrix


def peak_map(values: np.ndarray, segments: int) -> np.ndarray:
    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = np.isfinite(raw)
    fill = float(np.nanmedian(raw[finite])) if np.any(finite) else 0.0
    raw = np.where(finite, raw, fill)
    if raw.size < segments:
        raw = scipy_signal.resample(raw, segments)
    median = float(np.median(raw))
    mad = float(np.median(np.abs(raw - median)))
    scale = max(1.4826 * mad, float(np.std(raw)) * 0.1, 1e-8)
    robust = (raw - median) / scale
    differences = np.r_[0.0, np.diff(raw) / scale]
    robust_parts = np.array_split(robust, segments)
    difference_parts = np.array_split(differences, segments)
    result = np.empty((3, segments), dtype=np.float32)
    for position, (part, diff_part) in enumerate(zip(robust_parts, difference_parts)):
        result[0, position] = float(np.max(np.abs(part)))
        result[1, position] = float(np.max(np.abs(diff_part)))
        result[2, position] = float(np.sqrt(np.mean(np.square(part))))
    return np.clip(np.log1p(result), 0.0, np.log1p(1e6)).astype(np.float32)


class PeakMapCache:
    def __init__(self, root: str | Path, segments: int) -> None:
        payload = {"segments": int(segments), "channels": ("max_robust_z", "max_diff", "rms")}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
        self.root = Path(root) / f"bam-v2-peak-{digest}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.segments = int(segments)

    def get(self, dataset: SignalDataset, index: int) -> np.ndarray:
        path = self.root / f"{index:06d}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False).astype(np.float32)
        result = peak_map(dataset.load_signal(index), self.segments)
        np.save(path, result.astype(np.float32))
        return result


@dataclass
class SlowBaseline:
    sensor: dict[int, tuple[float, float]]
    direction: dict[str, tuple[float, float]]
    global_value: tuple[float, float]

    @classmethod
    def fit(cls, dataset: SignalDataset, train_indices: np.ndarray) -> "SlowBaseline":
        rows: list[tuple[int, str, float, float]] = []
        for raw_index in train_indices:
            index = int(raw_index)
            record = dataset.records[index]
            if record.label != 0:
                continue
            raw = dataset.load_signal(index).astype(np.float64)
            finite = np.isfinite(raw)
            fill = float(np.nanmedian(raw[finite])) if np.any(finite) else 0.0
            raw = np.where(finite, raw, fill)
            center = float(np.median(raw))
            scale = max(float(1.4826 * np.median(np.abs(raw - center))), 1e-8)
            rows.append((record.sensor_id, record.direction, center, scale))
        if not rows:
            raise ValueError("Cannot fit slow baseline without normal training signals")

        def aggregate(selected: list[tuple[int, str, float, float]]) -> tuple[float, float]:
            return (
                float(np.median([row[2] for row in selected])),
                float(max(np.median([row[3] for row in selected]), 1e-8)),
            )

        sensor: dict[int, tuple[float, float]] = {}
        for sensor_id in sorted({row[0] for row in rows}):
            sensor[sensor_id] = aggregate([row for row in rows if row[0] == sensor_id])
        direction: dict[str, tuple[float, float]] = {}
        for direction_name in ("x", "y", "z"):
            selected = [row for row in rows if row[1] == direction_name]
            if selected:
                direction[direction_name] = aggregate(selected)
        return cls(sensor, direction, aggregate(rows))

    def lookup(self, sensor_id: int, direction: str) -> tuple[float, float]:
        return self.sensor.get(sensor_id, self.direction.get(direction, self.global_value))

    def to_dict(self) -> dict[str, object]:
        return {
            "sensor": {str(key): list(value) for key, value in self.sensor.items()},
            "direction": {key: list(value) for key, value in self.direction.items()},
            "global": list(self.global_value),
        }


def slow_map(
    values: np.ndarray,
    target_length: int,
    baseline: tuple[float, float],
) -> np.ndarray:
    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = np.isfinite(raw)
    fill = float(np.nanmedian(raw[finite])) if np.any(finite) else 0.0
    raw = np.where(finite, raw, fill)
    divisor = np.gcd(raw.size, target_length)
    reduced = scipy_signal.resample_poly(raw, target_length // divisor, raw.size // divisor)
    if reduced.size != target_length:
        reduced = scipy_signal.resample(reduced, target_length)
    center = float(np.median(reduced))
    scale = max(float(1.4826 * np.median(np.abs(reduced - center))), 1e-8)
    shape = (reduced - center) / scale
    baseline_relative = (reduced - baseline[0]) / max(baseline[1], 1e-8)
    return np.clip(np.stack((shape, baseline_relative)), -20.0, 20.0).astype(np.float32)


class SlowMapCache:
    def __init__(self, root: str | Path, target_length: int, baseline: SlowBaseline) -> None:
        payload = {"target_length": int(target_length), "baseline": baseline.to_dict()}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
        self.root = Path(root) / f"bam-v2-slow-{digest}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.target_length = int(target_length)
        self.baseline = baseline

    def get(self, dataset: SignalDataset, index: int) -> np.ndarray:
        path = self.root / f"{index:06d}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False).astype(np.float32)
        record = dataset.records[index]
        result = slow_map(
            dataset.load_signal(index),
            self.target_length,
            self.baseline.lookup(record.sensor_id, record.direction),
        )
        np.save(path, result.astype(np.float32))
        return result


def _normalize_image(image: np.ndarray) -> np.ndarray:
    low, high = np.quantile(image, (0.01, 0.99))
    high = max(float(high), float(low) + 1e-8)
    return np.clip((image.astype(np.float32) - low) / (high - low), 0.0, 1.0).astype(np.float32)


class BAMV2Dataset(Dataset[tuple[torch.Tensor, ...]]):
    def __init__(
        self,
        dataset: SignalDataset,
        indices: np.ndarray,
        low_cache: FineLowCWTCache,
        three_cache: ThreeChannelCWTCache,
        peak_cache: PeakMapCache,
        slow_cache: SlowMapCache,
        auxiliary: np.ndarray,
    ) -> None:
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.low_cache = low_cache
        self.three_cache = three_cache
        self.peak_cache = peak_cache
        self.slow_cache = slow_cache
        self.auxiliary = np.asarray(auxiliary, dtype=np.float32)
        if self.auxiliary.shape != (self.indices.size, len(V2_AUX_FEATURE_NAMES)):
            raise ValueError("Unexpected BAM V2 auxiliary feature shape")

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, ...]:
        index = int(self.indices[position])
        low = _normalize_image(self.low_cache.get(self.dataset, index)[0])[None, :, :]
        old = self.three_cache.get(self.dataset, index).astype(np.float32)
        mid = _normalize_image(old[1])[None, :, :]
        high = _normalize_image(old[2])[None, :, :]
        return (
            torch.from_numpy(low),
            torch.from_numpy(mid),
            torch.from_numpy(high),
            torch.from_numpy(self.peak_cache.get(self.dataset, index)),
            torch.from_numpy(self.slow_cache.get(self.dataset, index)),
            torch.from_numpy(self.auxiliary[position]),
            torch.tensor(self.dataset.records[index].label, dtype=torch.long),
        )


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ConvGNAct2d(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )


class BandEncoderV2(nn.Module):
    def __init__(self, embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            ConvGNAct2d(1, 16),
            nn.MaxPool2d((1, 2)),
            ConvGNAct2d(16, 32),
            nn.MaxPool2d((2, 2)),
            ConvGNAct2d(32, 64),
        )
        self.avg = nn.AdaptiveAvgPool2d((2, 4))
        self.maximum = nn.AdaptiveMaxPool2d((2, 4))
        self.project = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 2 * 4 * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return self.project(torch.cat((self.avg(features), self.maximum(features)), dim=1))


class SequenceEncoder(nn.Module):
    def __init__(self, in_channels: int, embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, 7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv1d(64, 64, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.avg = nn.AdaptiveAvgPool1d(1)
        self.maximum = nn.AdaptiveMaxPool1d(1)
        self.project = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return self.project(torch.cat((self.avg(features), self.maximum(features)), dim=1))


class DilatedResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, 5, padding=2 * dilation, dilation=dilation, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(8, channels),
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.block(x))


class SlowEncoder(nn.Module):
    def __init__(self, embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.Conv1d(2, 32, 9, stride=2, padding=4, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*(DilatedResidualBlock(32, dilation) for dilation in (1, 2, 4, 8)))
        self.output = nn.Sequential(
            nn.Conv1d(32, 64, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.avg = nn.AdaptiveAvgPool1d(1)
        self.maximum = nn.AdaptiveMaxPool1d(1)
        self.project = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.output(self.blocks(self.input(x)))
        return self.project(torch.cat((self.avg(features), self.maximum(features)), dim=1))


class BAMCWTNetV2(nn.Module):
    def __init__(self, aux_dim: int, config: BAMV2Config) -> None:
        super().__init__()
        dim = config.branch_embedding_dim
        self.low_encoder = BandEncoderV2(dim, config.dropout)
        self.mid_encoder = BandEncoderV2(dim, config.dropout)
        self.high_encoder = BandEncoderV2(dim, config.dropout)
        self.peak_encoder = SequenceEncoder(3, config.peak_embedding_dim, config.dropout)
        self.slow_encoder = SlowEncoder(config.slow_embedding_dim, config.dropout)
        self.band_gate = nn.Sequential(
            nn.Linear(3 * dim + aux_dim, 96),
            nn.GELU(),
            nn.Linear(96, 3),
        )
        self.modality_gate = nn.Sequential(
            nn.Linear(config.peak_embedding_dim + config.slow_embedding_dim + aux_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        fusion_input = 3 * dim + config.peak_embedding_dim + config.slow_embedding_dim + aux_dim
        hidden = config.fusion_hidden_dim
        self.fusion_input = nn.Sequential(
            nn.Linear(fusion_input, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.fusion_residual = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, hidden),
        )
        self.fusion_norm = nn.LayerNorm(hidden)
        self.embedding = nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden, config.fusion_embedding_dim),
            nn.LayerNorm(config.fusion_embedding_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.classifier = nn.Linear(config.fusion_embedding_dim, N_CLASSES)

    def forward(
        self,
        low: torch.Tensor,
        mid: torch.Tensor,
        high: torch.Tensor,
        peak: torch.Tensor,
        slow: torch.Tensor,
        auxiliary: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bands = (self.low_encoder(low), self.mid_encoder(mid), self.high_encoder(high))
        peak_embedding = self.peak_encoder(peak)
        slow_embedding = self.slow_encoder(slow)
        band_gates = torch.softmax(self.band_gate(torch.cat((*bands, auxiliary), dim=1)), dim=1)
        modality_gates = torch.sigmoid(
            self.modality_gate(torch.cat((peak_embedding, slow_embedding, auxiliary), dim=1))
        )
        gated_bands = [band * (1.0 + band_gates[:, index : index + 1]) for index, band in enumerate(bands)]
        gated_peak = peak_embedding * (1.0 + modality_gates[:, 0:1])
        gated_slow = slow_embedding * (1.0 + modality_gates[:, 1:2])
        fused_input = torch.cat((*gated_bands, gated_peak, gated_slow, auxiliary), dim=1)
        hidden = self.fusion_input(fused_input)
        hidden = self.fusion_norm(hidden + self.fusion_residual(hidden))
        embedding = self.embedding(hidden)
        gates = torch.cat((band_gates, modality_gates), dim=1)
        return self.classifier(embedding), embedding, gates


class FocalLoss(nn.Module):
    def __init__(self, gamma: float) -> None:
        super().__init__()
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cross_entropy = nn.functional.cross_entropy(logits, target, reduction="none")
        probability = torch.exp(-cross_entropy)
        return torch.mean(torch.pow(1.0 - probability, self.gamma) * cross_entropy)


def tempered_sample_weights(labels: np.ndarray, power: float) -> torch.Tensor:
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=N_CLASSES).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("Every class must be present for tempered sampling")
    weights = np.power(counts[labels], -float(power))
    return torch.as_tensor(weights, dtype=torch.double)
