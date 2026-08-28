from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score

from .constants import CLASS_NAMES, N_CLASSES


def classification_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, object]:
    report = classification_report(
        labels,
        predictions,
        labels=np.arange(N_CLASSES),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=np.arange(N_CLASSES), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, labels=np.arange(N_CLASSES), average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "per_class": {name: report[name] for name in CLASS_NAMES},
        "confusion_matrix": confusion_matrix(labels, predictions, labels=np.arange(N_CLASSES)).tolist(),
    }


def save_confusion_matrix(labels: np.ndarray, predictions: np.ndarray, output_stem: str | Path) -> None:
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(labels, predictions, labels=np.arange(N_CLASSES))
    pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(stem.with_suffix(".csv"))
    row_totals = matrix.sum(axis=1, keepdims=True)
    percentages = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_totals != 0,
    ) * 100.0
    pd.DataFrame(percentages, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        stem.with_name(f"{stem.name}_percent").with_suffix(".csv"),
        float_format="%.6f",
    )
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(percentages, cmap="Blues", vmin=0.0, vmax=100.0)
    ax.set_xticks(np.arange(N_CLASSES), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(np.arange(N_CLASSES), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Row-normalized confusion matrix (%)")
    for row in range(N_CLASSES):
        for col in range(N_CLASSES):
            value = percentages[row, col]
            ax.text(
                col,
                row,
                f"{value:.1f}%",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value >= 50.0 else "black",
            )
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def grouped_bootstrap_delta(
    labels: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    groups: np.ndarray,
    *,
    iterations: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    deltas: list[float] = []
    for _ in range(iterations):
        selected = rng.choice(unique_groups, size=unique_groups.size, replace=True)
        indices = np.concatenate([np.flatnonzero(groups == group) for group in selected])
        candidate_score = f1_score(labels[indices], candidate[indices], labels=np.arange(N_CLASSES), average="macro", zero_division=0)
        baseline_score = f1_score(labels[indices], baseline[indices], labels=np.arange(N_CLASSES), average="macro", zero_division=0)
        deltas.append(float(candidate_score - baseline_score))
    low, high = np.quantile(deltas, (0.025, 0.975))
    return {"mean_delta": float(np.mean(deltas)), "ci_low": float(low), "ci_high": float(high)}


def write_metrics(metrics: dict[str, object], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
