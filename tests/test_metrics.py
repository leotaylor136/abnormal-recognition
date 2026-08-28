from pathlib import Path

import numpy as np
import pandas as pd

from shm_anomaly.metrics import save_confusion_matrix


def test_confusion_matrix_image_uses_row_percentages(tmp_path: Path):
    labels = np.asarray([0, 0, 1, 1, 1], dtype=np.int64)
    predictions = np.asarray([0, 1, 0, 1, 1], dtype=np.int64)
    stem = tmp_path / "confusion"

    save_confusion_matrix(labels, predictions, stem)

    percentages = pd.read_csv(tmp_path / "confusion_percent.csv", index_col=0)
    assert percentages.loc["normal", "normal"] == 50.0
    assert percentages.loc["normal", "missing"] == 50.0
    assert np.isclose(percentages.loc["missing"].sum(), 100.0)
    assert percentages.loc["minor"].sum() == 0.0
    assert (tmp_path / "confusion.csv").exists()
    assert (tmp_path / "confusion.png").exists()
