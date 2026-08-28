"""Plot aggregate CNN training curves from the IPC-SHM experiment logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd


MODEL_LOGS = {
    "CWT-2D-CNN (weighted, global)": "cnn_weighted_global_metrics.jsonl",
    "1D-CNN": "cnn_1d_metrics.jsonl",
    "CWT-2D-CNN (unweighted)": "cnn_unweighted_global_metrics.jsonl",
    "CWT-2D-CNN (weighted, per-image)": "cnn_weighted_per_image_metrics.jsonl",
}

SCHEMES = {
    "temporal": {
        "folds": 5,
        "run_prefix": "temporal",
        "title": "Temporal Block Cross-Validation: CNN Training Curves",
        "filename": "temporal_training_curves",
    },
    "sensor_stress": {
        "folds": 4,
        "run_prefix": "sensor",
        "title": "Sensor-Stress Cross-Validation: CNN Training Curves",
        "filename": "sensor_stress_training_curves",
    },
}


def read_epoch_log(path: Path) -> pd.DataFrame:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("event") == "epoch":
                rows.append(record)
    if not rows:
        raise ValueError(f"No epoch records found in {path}")
    return pd.DataFrame(rows).sort_values("epoch").reset_index(drop=True)


def fold_dir(output_dir: Path, scheme: str, fold: int) -> Path:
    prefix = str(SCHEMES[scheme]["run_prefix"])
    return output_dir / "parts" / scheme / f"fold_{fold}" / f"{prefix}_{fold}"


def plot_scheme(output_dir: Path, plot_dir: Path, scheme: str) -> list[dict]:
    config = SCHEMES[scheme]
    fold_count = int(config["folds"])
    colors = plt.get_cmap("tab10").colors[:fold_count]
    fig, axes = plt.subplots(4, 2, figsize=(14.5, 16.5), squeeze=False)
    summary: list[dict] = []

    for row_index, (model_name, log_name) in enumerate(MODEL_LOGS.items()):
        loss_ax, f1_ax = axes[row_index]
        for fold in range(fold_count):
            log_path = fold_dir(output_dir, scheme, fold) / log_name
            history = read_epoch_log(log_path)
            color = colors[fold]
            label = f"Fold {fold + 1}"

            loss_ax.plot(
                history["epoch"], history["train_loss"],
                color=color, linewidth=1.8, alpha=0.9, label=label,
            )
            f1_ax.plot(
                history["epoch"], history["validation_macro_f1"],
                color=color, linewidth=1.8, alpha=0.9, label=label,
            )

            best_index = history["validation_macro_f1"].idxmax()
            best = history.loc[best_index]
            f1_ax.scatter(
                [best["epoch"]], [best["validation_macro_f1"]],
                color=color, marker="o", s=30, edgecolor="white",
                linewidth=0.7, zorder=3,
            )
            summary.append(
                {
                    "scheme": scheme,
                    "fold": fold + 1,
                    "model": model_name,
                    "epochs_run": int(len(history)),
                    "best_epoch": int(best["epoch"]),
                    "best_validation_macro_f1": float(best["validation_macro_f1"]),
                    "final_train_loss": float(history.iloc[-1]["train_loss"]),
                    "duration_seconds": float(history.iloc[-1]["elapsed_seconds"]),
                }
            )

        loss_ax.set_title(f"{model_name} — Training loss ↓", fontsize=11.5)
        f1_ax.set_title(f"{model_name} — Validation macro-F1 ↑", fontsize=11.5)
        for ax in (loss_ax, f1_ax):
            ax.set_xlabel("Epoch")
            ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.4)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.spines[["top", "right"]].set_visible(False)
        loss_ax.set_ylabel("Weighted cross-entropy loss")
        f1_ax.set_ylabel("Macro-F1")
        f1_ax.set_ylim(0.0, 1.02)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(str(config["title"]), fontsize=17, fontweight="bold", y=0.995)
    fig.legend(
        handles, labels, loc="upper center", ncol=fold_count,
        frameon=False, bbox_to_anchor=(0.5, 0.97), fontsize=10.5,
    )
    fig.subplots_adjust(top=0.935, bottom=0.055, left=0.075, right=0.98, hspace=0.38, wspace=0.23)

    base = plot_dir / str(config["filename"])
    fig.savefig(base.with_suffix(".png"), dpi=240, bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plot-dir", type=Path)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    plot_dir = (args.plot_dir or output_dir / "training_curves").resolve()
    plot_dir.mkdir(parents=True, exist_ok=True)

    summary: list[dict] = []
    for scheme in SCHEMES:
        summary.extend(plot_scheme(output_dir, plot_dir, scheme))

    frame = pd.DataFrame(summary)
    frame.to_csv(plot_dir / "training_curve_summary.csv", index=False, float_format="%.6f")
    print(f"Wrote {len(frame)} fold-model summaries to {plot_dir}")


if __name__ == "__main__":
    main()
