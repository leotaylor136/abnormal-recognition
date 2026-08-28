from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sklearn.utils.class_weight import compute_sample_weight
from torch import nn
from torch.utils.data import Dataset
from xgboost import XGBClassifier

from .config import CWTConfig, XGBConfig
from .constants import N_CLASSES
from .data import SignalDataset
from .features import CWTCache, CWTScaler, ThreeChannelCWTCache, ThreeChannelCWTScaler


class CWTMapDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        dataset: SignalDataset,
        indices: np.ndarray,
        cache: CWTCache,
        scaler: CWTScaler,
        *,
        per_image_normalization: bool = False,
    ) -> None:
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.cache = cache
        self.scaler = scaler
        self.per_image_normalization = per_image_normalization

    def __len__(self) -> int:
        return self.indices.size

    def __getitem__(self, position: int) -> tuple[torch.Tensor, torch.Tensor]:
        index = int(self.indices[position])
        image = self.cache.get(self.dataset, index).astype(np.float32)
        if self.per_image_normalization:
            low, high = np.quantile(image, (0.01, 0.99))
            high = max(high, low + 1e-8)
            normalized = np.clip((image - low) / (high - low), 0.0, 1.0).astype(np.float32)[None]
        else:
            normalized = self.scaler.transform(image)
        label = self.dataset.records[index].label
        return torch.from_numpy(normalized), torch.tensor(label, dtype=torch.long)


class ThreeChannelCWTMapDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        dataset: SignalDataset,
        indices: np.ndarray,
        cache: ThreeChannelCWTCache,
        scaler: ThreeChannelCWTScaler,
        *,
        per_image_normalization: bool = False,
    ) -> None:
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.cache = cache
        self.scaler = scaler
        self.per_image_normalization = per_image_normalization

    def __len__(self) -> int:
        return self.indices.size

    def __getitem__(self, position: int) -> tuple[torch.Tensor, torch.Tensor]:
        index = int(self.indices[position])
        image = self.cache.get(self.dataset, index).astype(np.float32)
        if self.per_image_normalization:
            normalized = np.empty_like(image, dtype=np.float32)
            for channel in range(image.shape[0]):
                low, high = np.quantile(image[channel], (0.01, 0.99))
                high = max(high, low + 1e-8)
                normalized[channel] = np.clip((image[channel] - low) / (high - low), 0.0, 1.0)
        else:
            normalized = self.scaler.transform(image)
        return torch.from_numpy(normalized), torch.tensor(
            self.dataset.records[index].label,
            dtype=torch.long,
        )


class RawSignalCache:
    """Disk cache for deterministic 1D-CNN preprocessing.

    Reading, interpolating, and robustly scaling every 72,000-point signal on
    every epoch is both needlessly expensive and unstable for multi-hour runs
    on Windows.  Cache the fold-independent preprocessing only; labels and all
    learned transforms remain fold-local.
    """

    def __init__(self, root: str | Path, target_length: int = 8192) -> None:
        self.root = Path(root) / f"raw-linear-mad-f32-{target_length}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.target_length = target_length

    def get(self, dataset: SignalDataset, index: int) -> np.ndarray:
        path = self.root / f"{index:06d}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False).astype(np.float32)
        x = dataset.load_signal(index).astype(np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        tensor = torch.from_numpy(x)[None, None, :]
        tensor = torch.nn.functional.interpolate(
            tensor, size=self.target_length, mode="linear", align_corners=False
        )[0]
        median = tensor.median()
        scale = torch.quantile(torch.abs(tensor - median), 0.5).clamp_min(1e-6)
        normalized = torch.nan_to_num((tensor - median) / scale, nan=0.0, posinf=1e12, neginf=-1e12)
        result = normalized.numpy().astype(np.float32)
        np.save(path, result)
        return result


class RawSignalDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        dataset: SignalDataset,
        indices: np.ndarray,
        target_length: int = 8192,
        cache: RawSignalCache | None = None,
    ) -> None:
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.target_length = target_length
        self.cache = cache

    def __len__(self) -> int:
        return self.indices.size

    def __getitem__(self, position: int) -> tuple[torch.Tensor, torch.Tensor]:
        index = int(self.indices[position])
        if self.cache is not None:
            tensor = torch.from_numpy(self.cache.get(self.dataset, index))
            return tensor, torch.tensor(self.dataset.records[index].label, dtype=torch.long)
        x = self.dataset.load_signal(index).astype(np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        tensor = torch.from_numpy(x)[None, None, :]
        tensor = torch.nn.functional.interpolate(tensor, size=self.target_length, mode="linear", align_corners=False)[0]
        median = tensor.median()
        scale = torch.quantile(torch.abs(tensor - median), 0.5).clamp_min(1e-6)
        tensor = (tensor - median) / scale
        return tensor, torch.tensor(self.dataset.records[index].label, dtype=torch.long)


class CWT2DCNN(nn.Module):
    def __init__(self, embedding_dim: int = 64, dropout: float = 0.3, input_channels: int = 1) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = input_channels
        for out_channels in (16, 32, 64):
            layers.extend(
                (
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                )
            )
            in_channels = out_channels
        self.encoder = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.embedding = nn.Sequential(nn.Flatten(), nn.Linear(64, embedding_dim), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(embedding_dim, N_CLASSES)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.pool(self.encoder(x))
        embedding = self.embedding(features)
        return self.classifier(embedding), embedding


class Signal1DCNN(nn.Module):
    def __init__(self, embedding_dim: int = 64, dropout: float = 0.3) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = 1
        for out_channels, kernel, stride in ((16, 15, 4), (32, 9, 3), (64, 7, 2), (96, 5, 2)):
            layers.extend(
                (
                    nn.Conv1d(in_channels, out_channels, kernel_size=kernel, stride=stride, padding=kernel // 2, bias=False),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool1d(2),
                )
            )
            in_channels = out_channels
        self.encoder = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.embedding = nn.Sequential(nn.Flatten(), nn.Linear(96, embedding_dim), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(embedding_dim, N_CLASSES)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.embedding(self.pool(self.encoder(x)))
        return self.classifier(embedding), embedding


def class_weight_tensor(labels: np.ndarray, device: torch.device, weighted: bool = True) -> torch.Tensor | None:
    if not weighted:
        return None
    counts = np.bincount(labels, minlength=N_CLASSES).astype(np.float64)
    present = counts > 0
    weights = np.zeros(N_CLASSES, dtype=np.float32)
    weights[present] = labels.size / (N_CLASSES * counts[present])
    return torch.as_tensor(weights, device=device)


def build_xgb(config: XGBConfig, *, use_gpu: bool, seed: int) -> XGBClassifier:
    params = asdict(config)
    params.pop("early_stopping_rounds", None)
    return XGBClassifier(
        **params,
        objective="multi:softprob",
        num_class=N_CLASSES,
        eval_metric="mlogloss",
        tree_method="hist",
        device="cuda" if use_gpu else "cpu",
        random_state=seed,
        n_jobs=-1,
    )


def fit_xgb(
    features: np.ndarray,
    labels: np.ndarray,
    config: XGBConfig,
    *,
    use_gpu: bool,
    weighted: bool,
    seed: int,
    validation_features: np.ndarray | None = None,
    validation_labels: np.ndarray | None = None,
) -> XGBClassifier:
    model = build_xgb(config, use_gpu=use_gpu, seed=seed)
    if validation_features is not None and validation_labels is not None:
        model.set_params(early_stopping_rounds=config.early_stopping_rounds)
    sample_weight = compute_sample_weight("balanced", labels) if weighted else None
    eval_set = None
    if validation_features is not None and validation_labels is not None:
        eval_set = [(features, labels), (validation_features, validation_labels)]
    model.fit(
        features,
        labels,
        sample_weight=sample_weight,
        eval_set=eval_set,
        verbose=False,
    )
    return model


def save_xgb(model: XGBClassifier, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(path)
