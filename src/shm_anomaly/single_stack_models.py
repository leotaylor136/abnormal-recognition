from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import optimize
from scipy import signal as scipy_signal
from torch import nn
from torch.utils.data import Dataset

from .bam_v2_models import PeakMapCache
from .constants import N_CLASSES
from .data import SignalDataset


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class TemporalRawCache:
    """Cache fold-independent anti-aliased temporal resampling only."""

    def __init__(self, root: str | Path, target_length: int) -> None:
        payload = {"target_length": int(target_length), "method": "resample_poly_f32_v1"}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
        self.root = Path(root) / f"single-stack-temporal-{digest}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.target_length = int(target_length)

    def get(self, dataset: SignalDataset, index: int) -> np.ndarray:
        path = self.root / f"{index:06d}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False).astype(np.float32)
        raw = np.asarray(dataset.load_signal(index), dtype=np.float64).reshape(-1)
        finite = np.isfinite(raw)
        fill = float(np.nanmedian(raw[finite])) if np.any(finite) else 0.0
        raw = np.where(finite, raw, fill)
        divisor = np.gcd(raw.size, self.target_length)
        reduced = scipy_signal.resample_poly(
            raw,
            self.target_length // divisor,
            raw.size // divisor,
        )
        if reduced.size != self.target_length:
            reduced = scipy_signal.resample(reduced, self.target_length)
        result = np.nan_to_num(reduced, nan=0.0, posinf=1e12, neginf=-1e12).astype(np.float32)
        np.save(path, result)
        return result


@dataclass(frozen=True)
class TemporalGlobalScaler:
    center: float
    scale: float
    fit_indices: tuple[int, ...]

    @classmethod
    def fit(
        cls,
        dataset: SignalDataset,
        indices: np.ndarray,
        cache: TemporalRawCache,
        *,
        max_signals: int,
        seed: int,
    ) -> "TemporalGlobalScaler":
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            raise ValueError("Cannot fit temporal scaler without training samples")
        rng = np.random.default_rng(seed)
        selected = indices if indices.size <= max_signals else np.sort(rng.choice(indices, max_signals, replace=False))
        sampled: list[np.ndarray] = []
        for index in selected:
            values = cache.get(dataset, int(index)).reshape(-1)
            count = min(2048, values.size)
            sampled.append(values[rng.choice(values.size, count, replace=False)])
        merged = np.concatenate(sampled).astype(np.float64)
        center = float(np.median(merged))
        q25, q75 = np.quantile(merged, (0.25, 0.75))
        scale = max(float(q75 - q25), 1e-8)
        return cls(center, scale, tuple(int(value) for value in selected))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.clip((values.astype(np.float32) - self.center) / self.scale, -20.0, 20.0)

    def to_dict(self) -> dict[str, object]:
        return {"center": self.center, "scale": self.scale, "fit_indices": list(self.fit_indices)}


class DualResolutionTemporalDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        dataset: SignalDataset,
        indices: np.ndarray,
        raw_cache: TemporalRawCache,
        peak_cache: PeakMapCache,
        scaler: TemporalGlobalScaler,
    ) -> None:
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.raw_cache = raw_cache
        self.peak_cache = peak_cache
        self.scaler = scaler

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        index = int(self.indices[position])
        raw = self.raw_cache.get(self.dataset, index).reshape(-1)
        global_channel = self.scaler.transform(raw)
        median = float(np.median(raw))
        mad = float(np.median(np.abs(raw - median)))
        robust_scale = max(1.4826 * mad, float(np.std(raw)) * 0.1, 1e-8)
        shape_channel = np.clip((raw - median) / robust_scale, -20.0, 20.0).astype(np.float32)
        shape = np.stack((global_channel, shape_channel)).astype(np.float32)
        peak = self.peak_cache.get(self.dataset, index).astype(np.float32)
        label = torch.tensor(self.dataset.records[index].label, dtype=torch.long)
        return torch.from_numpy(shape), torch.from_numpy(peak), label


class MultiScaleResidual1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dilation: int) -> None:
        super().__init__()
        branch = max(out_channels // 3, 8)
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels,
                    branch,
                    kernel_size=kernel,
                    padding=(kernel // 2) * dilation,
                    dilation=dilation,
                    bias=False,
                )
                for kernel in (3, 7, 15)
            ]
        )
        self.merge = nn.Sequential(
            nn.Conv1d(branch * 3, out_channels, 1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
        )
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.activation = nn.GELU()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        merged = self.merge(torch.cat([branch(values) for branch in self.branches], dim=1))
        return self.activation(merged + self.skip(values))


class TemporalEncoder(nn.Module):
    def __init__(self, in_channels: int, widths: tuple[int, int, int], dropout: float) -> None:
        super().__init__()
        first, second, third = widths
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, first, kernel_size=15, stride=2, padding=7, bias=False),
            nn.GroupNorm(_group_count(first), first),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            MultiScaleResidual1D(first, first, 1),
            nn.AvgPool1d(2),
            MultiScaleResidual1D(first, second, 2),
            nn.AvgPool1d(2),
            MultiScaleResidual1D(second, third, 4),
            nn.AvgPool1d(2),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        encoded = self.blocks(self.stem(values))
        pooled = torch.cat((encoded.mean(dim=-1), encoded.amax(dim=-1)), dim=1)
        return self.dropout(pooled)


class DualResolution1DCNN(nn.Module):
    def __init__(self, embedding_dim: int = 96, dropout: float = 0.25) -> None:
        super().__init__()
        self.shape_encoder = TemporalEncoder(2, (24, 48, 72), dropout)
        self.peak_encoder = TemporalEncoder(3, (16, 32, 48), dropout)
        self.embedding = nn.Sequential(
            nn.Linear(2 * 72 + 2 * 48, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embedding_dim, N_CLASSES)

    def forward(self, shape: torch.Tensor, peak: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.embedding(torch.cat((self.shape_encoder(shape), self.peak_encoder(peak)), dim=1))
        return self.classifier(embedding), embedding


class Residual2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
        )
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.activation = nn.GELU()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.activation(self.main(values) + self.skip(values))


class FrequencyPreservingCWT2DCNN(nn.Module):
    def __init__(self, embedding_dim: int = 96, dropout: float = 0.25) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(24), 24),
            nn.GELU(),
            Residual2D(24, 24),
            nn.MaxPool2d((1, 2)),
            Residual2D(24, 48),
            nn.MaxPool2d((1, 2)),
            Residual2D(48, 72),
            nn.MaxPool2d((2, 2)),
            Residual2D(72, 96),
            nn.MaxPool2d((2, 2)),
        )
        self.embedding = nn.Sequential(
            nn.Linear(192, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embedding_dim, N_CLASSES)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(image)
        pooled = torch.cat((features.mean(dim=(-2, -1)), features.amax(dim=(-2, -1))), dim=1)
        embedding = self.embedding(pooled)
        return self.classifier(embedding), embedding


class OrderedPool1D(nn.Module):
    """Compress channels while retaining a coarse, ordered time grid."""

    def __init__(self, in_channels: int, bins: int = 8) -> None:
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv1d(in_channels, 16, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
        )
        self.average = nn.AdaptiveAvgPool1d(bins)
        self.maximum = nn.AdaptiveMaxPool1d(bins)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        reduced = self.reduce(values)
        return torch.cat((self.average(reduced), self.maximum(reduced)), dim=1).flatten(1)


class OptimizedTemporalEncoder(nn.Module):
    """Long-receptive-field encoder for 16,384-point temporal inputs."""

    def __init__(self, in_channels: int, widths: tuple[int, int, int, int], dropout: float) -> None:
        super().__init__()
        first, second, third, fourth = widths
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, first, kernel_size=31, stride=4, padding=15, bias=False),
            nn.GroupNorm(_group_count(first), first),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            MultiScaleResidual1D(first, first, 1),
            nn.AvgPool1d(2),
            MultiScaleResidual1D(first, second, 2),
            nn.AvgPool1d(2),
            MultiScaleResidual1D(second, third, 4),
            nn.AvgPool1d(2),
            MultiScaleResidual1D(third, fourth, 8),
        )
        self.pool = OrderedPool1D(fourth, bins=8)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.pool(self.blocks(self.stem(values))))


class OptimizedDualResolution1DCNN(nn.Module):
    """Multi-resolution 1D CNN with ordered pooling and a compact embedding."""

    def __init__(self, embedding_dim: int = 32, dropout: float = 0.25) -> None:
        super().__init__()
        self.shape_encoder = OptimizedTemporalEncoder(2, (32, 56, 80, 96), dropout)
        self.peak_encoder = OptimizedTemporalEncoder(3, (24, 40, 56, 72), dropout)
        self.embedding = nn.Sequential(
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )
        self.classifier = nn.Linear(embedding_dim, N_CLASSES)

    def forward(self, shape: torch.Tensor, peak: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.embedding(torch.cat((self.shape_encoder(shape), self.peak_encoder(peak)), dim=1))
        return self.classifier(embedding), embedding


class OptimizedSingleCWT2DCNN(nn.Module):
    """Anisotropic single-channel CWT CNN for 64x512 scalograms."""

    def __init__(self, embedding_dim: int = 32, dropout: float = 0.25) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=(3, 7), stride=(1, 2), padding=(1, 3), bias=False),
            nn.GroupNorm(_group_count(24), 24),
            nn.GELU(),
            Residual2D(24, 24),
            nn.MaxPool2d((1, 2)),
            Residual2D(24, 48),
            nn.MaxPool2d((1, 2)),
            Residual2D(48, 72),
            nn.MaxPool2d((2, 2)),
            Residual2D(72, 96),
            nn.MaxPool2d((2, 2)),
        )
        self.reduce = nn.Sequential(
            nn.Conv2d(96, 16, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
        )
        self.average = nn.AdaptiveAvgPool2d((4, 8))
        self.maximum = nn.AdaptiveMaxPool2d((4, 8))
        self.embedding = nn.Sequential(
            nn.Linear(1024, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )
        self.classifier = nn.Linear(embedding_dim, N_CLASSES)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.reduce(self.encoder(image))
        pooled = torch.cat((self.average(features), self.maximum(features)), dim=1).flatten(1)
        embedding = self.embedding(pooled)
        return self.classifier(embedding), embedding


def probabilities_to_logits(probabilities: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-7, 1.0)
    values /= values.sum(axis=1, keepdims=True)
    logits = np.log(values)
    return (logits - logits.mean(axis=1, keepdims=True)).astype(np.float32)


def fit_temperature(probabilities: np.ndarray, labels: np.ndarray) -> float:
    logits = probabilities_to_logits(probabilities).astype(np.float64)
    labels = np.asarray(labels, dtype=np.int64)

    def objective(log_temperature: float) -> float:
        scaled = logits / np.exp(log_temperature)
        scaled -= scaled.max(axis=1, keepdims=True)
        log_normalizer = np.log(np.exp(scaled).sum(axis=1))
        return float(np.mean(log_normalizer - scaled[np.arange(labels.size), labels]))

    result = optimize.minimize_scalar(
        objective,
        bounds=(float(np.log(0.25)), float(np.log(4.0))),
        method="bounded",
        options={"xatol": 1e-6},
    )
    return float(np.exp(result.x))


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    logits = probabilities_to_logits(probabilities).astype(np.float64) / max(float(temperature), 1e-6)
    logits -= logits.max(axis=1, keepdims=True)
    values = np.exp(logits)
    return (values / values.sum(axis=1, keepdims=True)).astype(np.float32)


def stacking_features(*probability_blocks: np.ndarray) -> np.ndarray:
    if len(probability_blocks) != 3:
        raise ValueError("Stacking requires statistics, temporal, and CWT probability blocks")
    rows = {np.asarray(block).shape[0] for block in probability_blocks}
    if len(rows) != 1 or any(np.asarray(block).shape[1] != N_CLASSES for block in probability_blocks):
        raise ValueError("All stacking probability blocks must have shape (n, 7)")
    logits = [probabilities_to_logits(block) for block in probability_blocks]
    summaries: list[np.ndarray] = []
    for block in probability_blocks:
        values = np.clip(np.asarray(block, dtype=np.float64), 1e-7, 1.0)
        entropy = -np.sum(values * np.log(values), axis=1) / np.log(N_CLASSES)
        ordered = np.sort(values, axis=1)
        margin = ordered[:, -1] - ordered[:, -2]
        summaries.extend((entropy[:, None], margin[:, None]))
    result = np.concatenate((*logits, *summaries), axis=1).astype(np.float32)
    if result.shape[1] != 27 or not np.isfinite(result).all():
        raise AssertionError(f"Unexpected stacking feature shape or values: {result.shape}")
    return result


STACKING_FEATURE_NAMES = tuple(
    [f"{model}_logit_{class_index}" for model in ("stats", "temporal", "cwt") for class_index in range(N_CLASSES)]
    + [f"{model}_{summary}" for model in ("stats", "temporal", "cwt") for summary in ("entropy", "margin")]
)
