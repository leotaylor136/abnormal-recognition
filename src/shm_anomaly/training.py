from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import CNNConfig
from .models import class_weight_tensor


@dataclass
class TorchTrainingResult:
    model: nn.Module
    best_epoch: int
    best_macro_f1: float
    duration_seconds: float


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _append_jsonl(path: Path, item: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


@torch.no_grad()
def predict_torch(
    model: nn.Module,
    dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
    *,
    batch_size: int,
    device: torch.device,
    num_workers: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    probabilities: list[np.ndarray] = []
    embeddings: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for inputs, target in loader:
        logits, embedding = model(inputs.to(device))
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
        embeddings.append(embedding.cpu().numpy())
        labels.append(target.numpy())
    return np.concatenate(probabilities), np.concatenate(embeddings), np.concatenate(labels)


def train_torch_classifier(
    model: nn.Module,
    train_dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
    validation_dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
    train_labels: np.ndarray,
    config: CNNConfig,
    *,
    device: torch.device,
    metrics_path: str | Path,
    checkpoint_path: str | Path,
    weighted: bool = True,
    seed: int = 0,
) -> TorchTrainingResult:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = model.to(device)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
    )
    criterion = nn.CrossEntropyLoss(weight=class_weight_tensor(train_labels, device, weighted))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    metrics_path = Path(metrics_path)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_state = copy.deepcopy(model.state_dict())
    best_score = -np.inf
    best_epoch = 0
    stale = 0
    started = time.monotonic()
    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        count = 0
        for inputs, target in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(inputs)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * target.size(0)
            count += target.size(0)
        probabilities, _, labels = predict_torch(
            model,
            validation_dataset,
            batch_size=config.batch_size,
            device=device,
            num_workers=config.num_workers,
        )
        score = f1_score(labels, probabilities.argmax(axis=1), average="macro", zero_division=0)
        _append_jsonl(
            metrics_path,
            {
                "event": "epoch",
                "epoch": epoch,
                "train_loss": running_loss / max(count, 1),
                "validation_macro_f1": score,
                "elapsed_seconds": time.monotonic() - started,
            },
        )
        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    model.load_state_dict(best_state)
    torch.save(
        {
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "best_macro_f1": float(best_score),
        },
        checkpoint_path,
    )
    return TorchTrainingResult(model, best_epoch, float(best_score), time.monotonic() - started)

