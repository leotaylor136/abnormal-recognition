from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy import signal as scipy_signal
from torch import nn
from torch.utils.data import Dataset

from .config import BAMConfig
from .constants import N_CLASSES
from .data import SignalDataset
from .features import ThreeChannelCWTCache
from .models import RawSignalCache


AUX_FEATURE_NAMES = tuple(
    f"{band}_{stat}"
    for band in ("low", "mid", "high")
    for stat in ("q50", "q90", "q99", "maximum")
) + (
    "raw_log_rms",
    "raw_log_mad",
    "raw_log_max_abs",
    "raw_zero_fraction",
    "direction_x",
    "direction_y",
    "direction_z",
)


class RobustAuxScaler:
    def __init__(self, center: np.ndarray, scale: np.ndarray) -> None:
        self.center = np.asarray(center, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)

    @classmethod
    def fit(cls, matrix: np.ndarray) -> "RobustAuxScaler":
        values = np.asarray(matrix, dtype=np.float64)
        center = np.median(values, axis=0)
        q25, q75 = np.quantile(values, (0.25, 0.75), axis=0)
        scale = q75 - q25
        scale[scale < 1e-8] = 1.0
        return cls(center, scale)

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        values = (np.asarray(matrix, dtype=np.float32) - self.center) / self.scale
        return np.clip(values, -8.0, 8.0).astype(np.float32)

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_names": list(AUX_FEATURE_NAMES),
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
        }


def extract_aux_features(
    dataset: SignalDataset,
    indices: np.ndarray,
    cwt_cache: ThreeChannelCWTCache,
) -> np.ndarray:
    matrix = np.empty((len(indices), len(AUX_FEATURE_NAMES)), dtype=np.float32)
    direction_index = {"x": 0, "y": 1, "z": 2}
    for row, raw_index in enumerate(indices):
        index = int(raw_index)
        image = cwt_cache.get(dataset, index).astype(np.float32)
        features: list[float] = []
        for channel in range(3):
            band = image[channel]
            features.extend(float(value) for value in np.quantile(band, (0.50, 0.90, 0.99)))
            features.append(float(np.max(band)))
        raw = dataset.load_signal(index).astype(np.float32)
        finite = np.isfinite(raw)
        fill = float(np.nanmedian(raw[finite])) if np.any(finite) else 0.0
        raw = np.where(finite, raw, fill)
        median = float(np.median(raw))
        mad = float(np.median(np.abs(raw - median)))
        rms = float(np.sqrt(np.mean(np.square(raw, dtype=np.float64))))
        features.extend(
            (
                float(np.log1p(rms)),
                float(np.log1p(mad)),
                float(np.log1p(np.max(np.abs(raw)))),
                float(np.mean(np.isclose(raw, 0.0, atol=1e-12))),
            )
        )
        direction = np.zeros(3, dtype=np.float32)
        direction[direction_index[dataset.records[index].direction]] = 1.0
        features.extend(direction.tolist())
        matrix[row] = np.asarray(features, dtype=np.float32)
    return matrix


class TrendSignalCache:
    def __init__(self, root: str | Path, raw_cache: RawSignalCache, target_length: int) -> None:
        self.root = Path(root) / f"bam-trend-robust-f32-{target_length}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.raw_cache = raw_cache
        self.target_length = int(target_length)

    def get(self, dataset: SignalDataset, index: int) -> np.ndarray:
        path = self.root / f"{index:06d}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False)
        raw = self.raw_cache.get(dataset, index).astype(np.float32).reshape(-1)
        divisor = np.gcd(raw.size, self.target_length)
        trend = scipy_signal.resample_poly(
            raw,
            self.target_length // divisor,
            raw.size // divisor,
        ).astype(np.float32)
        if trend.size != self.target_length:
            trend = scipy_signal.resample(trend, self.target_length).astype(np.float32)
        median = float(np.median(trend))
        mad = float(np.median(np.abs(trend - median)))
        trend = (trend - median) / max(mad, 1e-6)
        trend = np.clip(trend, -20.0, 20.0).astype(np.float32)
        np.save(path, trend)
        return trend


class BAMDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        dataset: SignalDataset,
        indices: np.ndarray,
        cwt_cache: ThreeChannelCWTCache,
        trend_cache: TrendSignalCache,
        aux_features: np.ndarray,
    ) -> None:
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.cwt_cache = cwt_cache
        self.trend_cache = trend_cache
        self.aux_features = np.asarray(aux_features, dtype=np.float32)
        if self.aux_features.shape[0] != self.indices.size:
            raise ValueError("Auxiliary features and indices must contain the same number of samples")

    def __len__(self) -> int:
        return self.indices.size

    def __getitem__(self, position: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        index = int(self.indices[position])
        image = self.cwt_cache.get(self.dataset, index).astype(np.float32)
        normalized = np.empty_like(image, dtype=np.float32)
        for channel in range(3):
            low, high = np.quantile(image[channel], (0.01, 0.99))
            high = max(float(high), float(low) + 1e-8)
            normalized[channel] = np.clip((image[channel] - low) / (high - low), 0.0, 1.0)
        trend = self.trend_cache.get(self.dataset, index)[None, :]
        label = self.dataset.records[index].label
        return (
            torch.from_numpy(normalized),
            torch.from_numpy(trend),
            torch.from_numpy(self.aux_features[position]),
            torch.tensor(label, dtype=torch.long),
        )


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class _ConvGNReLU2d(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.ReLU(inplace=True),
        )


class BandEncoder(nn.Module):
    def __init__(self, embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            _ConvGNReLU2d(1, 16),
            nn.MaxPool2d((1, 2)),
            _ConvGNReLU2d(16, 32),
            nn.MaxPool2d((2, 2)),
            _ConvGNReLU2d(32, 64),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((2, 4))
        self.max_pool = nn.AdaptiveMaxPool2d((2, 4))
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 2 * 4 * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.encoder(image)
        pooled = torch.cat((self.avg_pool(features), self.max_pool(features)), dim=1)
        return self.projection(pooled)


class TrendEncoder(nn.Module):
    def __init__(self, embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=9, stride=2, padding=4, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        features = self.encoder(signal)
        return self.projection(torch.cat((self.avg_pool(features), self.max_pool(features)), dim=1))


class BAMCWTNet(nn.Module):
    def __init__(self, aux_dim: int, config: BAMConfig) -> None:
        super().__init__()
        self.band_encoders = nn.ModuleList(
            BandEncoder(config.branch_embedding_dim, config.dropout) for _ in range(3)
        )
        self.trend_encoder = TrendEncoder(config.trend_embedding_dim, config.dropout)
        self.gate = nn.Sequential(
            nn.Linear(aux_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 3),
        )
        fusion_input = 3 * config.branch_embedding_dim + config.trend_embedding_dim + aux_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input, config.fusion_embedding_dim),
            nn.LayerNorm(config.fusion_embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
        )
        self.classifier = nn.Linear(config.fusion_embedding_dim, N_CLASSES)

    def forward(
        self,
        image: torch.Tensor,
        trend: torch.Tensor,
        auxiliary: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        band_embeddings = [
            encoder(image[:, channel : channel + 1])
            for channel, encoder in enumerate(self.band_encoders)
        ]
        gates = torch.softmax(self.gate(auxiliary), dim=1)
        weighted = [embedding * gates[:, channel : channel + 1] for channel, embedding in enumerate(band_embeddings)]
        trend_embedding = self.trend_encoder(trend)
        fused = self.fusion(torch.cat((*weighted, trend_embedding, auxiliary), dim=1))
        return self.classifier(fused), fused, gates


def sqrt_class_weights(
    labels: np.ndarray,
    device: torch.device,
    minimum: float,
    maximum: float,
) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=N_CLASSES).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("Every class must be present when fitting BAM-CWTNet weights")
    weights = np.sqrt(labels.size / (N_CLASSES * counts))
    weights = np.clip(weights, minimum, maximum).astype(np.float32)
    return torch.as_tensor(weights, device=device)
