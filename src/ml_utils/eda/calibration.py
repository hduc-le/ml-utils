from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ml_utils.metrics.classification import (
    compute_expected_calibration_error,
    plot_calibration_curve_with_count,
)


def expected_calibration_error(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error over ``n_bins`` uniform probability bins."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    edges = np.linspace(0.0, 1.0, n_bins + 1).tolist()
    return compute_expected_calibration_error(y_true, y_pred, bin_edges=edges)


__all__ = [
    "expected_calibration_error",
    "plot_calibration_curve_with_count",
]
