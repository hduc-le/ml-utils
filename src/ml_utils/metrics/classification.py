from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_BIN_EDGES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def compute_expected_calibration_error(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
    bin_edges: Sequence[float] | None = None,
    bin_labels: Sequence[int] | None = None,
) -> float:
    """Compute the Expected Calibration Error (ECE) over probability bins."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    if y_true_arr.size == 0 or y_pred_arr.size == 0:
        raise ValueError("y_true and y_pred must be non-empty.")
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"y_true shape {y_true_arr.shape} does not match "
            f"y_pred shape {y_pred_arr.shape}."
        )

    edges = list(DEFAULT_BIN_EDGES if bin_edges is None else bin_edges)
    if len(edges) < 2:
        raise ValueError("bin_edges must contain at least 2 values.")
    labels = list(range(1, len(edges))) if bin_labels is None else list(bin_labels)
    if len(labels) != len(edges) - 1:
        raise ValueError("len(bin_labels) must equal len(bin_edges) - 1.")
    if np.isnan(y_true_arr).any() or np.isnan(y_pred_arr).any():
        raise ValueError("y_true and y_pred must not contain NaN values.")
    if ((y_pred_arr < edges[0]) | (y_pred_arr > edges[-1])).any():
        raise ValueError(f"y_pred values must lie within [{edges[0]}, {edges[-1]}].")

    df = pd.DataFrame({"label": y_true_arr, "prob": y_pred_arr})
    df["bin"] = pd.cut(df["prob"], bins=edges, labels=labels, include_lowest=True)
    grouped = df.groupby("bin", observed=True).agg(
        acc=("label", "mean"),
        conf=("prob", "mean"),
        count=("label", "size"),
    )
    if grouped.empty:
        return 0.0
    weighted_error = (grouped["acc"] - grouped["conf"]).abs() * grouped["count"]
    return float(weighted_error.sum() / len(df))


def compute_metrics(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
    prefix: str = "",
) -> dict[str, float]:
    """Compute standard binary classification metrics (AUC, log loss, PR-AUC, ECE)."""
    from sklearn.metrics import (
        average_precision_score,
        log_loss,
        roc_auc_score,
    )

    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    key_prefix = f"{prefix}_" if prefix else ""
    return {
        f"{key_prefix}auc": float(roc_auc_score(y_true_arr, y_pred_arr)),
        f"{key_prefix}log_loss": float(log_loss(y_true_arr, y_pred_arr)),
        f"{key_prefix}auc_pr": float(average_precision_score(y_true_arr, y_pred_arr)),
        f"{key_prefix}ece": compute_expected_calibration_error(y_true_arr, y_pred_arr),
    }


def plot_roc_curve(fpr: Sequence[float], tpr: Sequence[float], auc_score: float) -> Any:
    """Build an interactive Plotly ROC curve figure."""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(fpr),
            y=list(tpr),
            line_color="darkorange",
            line_width=2,
            name=f"ROC Curve (AUC = {auc_score:.2f})",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            line_color="navy",
            line_width=2,
            line_dash="dash",
            name="Diagonal",
        )
    )
    fig.update_layout(
        title="Receiver Operating Characteristic",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1.05],
        legend_title="",
        legend_orientation="h",
        legend_x=0.5,
        legend_y=1.1,
        width=600,
        height=600,
    )
    return fig


def plot_calibration_curve_with_count(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
    n_bin: int = 10,
) -> Any:
    """Build a Plotly calibration curve overlaid with per-bin sample counts."""
    if n_bin < 1:
        raise ValueError(f"n_bin must be >= 1, got {n_bin}.")

    import plotly.graph_objects as go
    from sklearn.calibration import calibration_curve

    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    prob_true, prob_pred = calibration_curve(
        y_true_arr, y_pred_arr, n_bins=n_bin, strategy="uniform"
    )
    edges = np.linspace(0.0, 1.0, n_bin + 1)
    # Match sklearn's searchsorted binning (right-closed interior edges).
    binids = np.searchsorted(edges[1:-1], y_pred_arr)
    raw_counts = np.bincount(binids, minlength=n_bin)
    bin_counts = raw_counts[raw_counts > 0].tolist()

    fig = go.Figure(
        data=[
            go.Scatter(
                x=prob_pred,
                y=prob_true,
                mode="lines+markers",
                marker_symbol="circle",
                name="Calibration Curve",
                yaxis="y",
                offsetgroup=1,
            ),
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                line_dash="dash",
                name="Diagonal",
                yaxis="y",
                offsetgroup=1,
            ),
            go.Bar(
                x=prob_pred,
                y=bin_counts,
                name="Sample Count",
                yaxis="y2",
                offsetgroup=2,
                opacity=0.5,
            ),
        ],
        layout={
            "yaxis": {"title": "True Probability"},
            "yaxis2": {
                "title": "Sample Count",
                "overlaying": "y",
                "side": "right",
            },
        },
    )
    fig.update_layout(
        title="Calibration Curve",
        xaxis_title="Predicted Probability",
        yaxis_title="True Probability in Each Bin",
        legend_x=0.5,
        legend_y=1.2,
        width=600,
        height=600,
    )
    return fig
