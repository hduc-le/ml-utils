from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .stats import DEFAULT_NBINS_HISTOGRAM, calculate_bin

_MAIN_COLOR = "#636EFA"
_KDE_DEFAULT_NPOINTS = 100


def make_kde(
    hist_data: pd.Series | np.ndarray,
    name: str = "kernel density",
    n_points: int = _KDE_DEFAULT_NPOINTS,
) -> Any:
    """Build a Plotly scatter trace of a Gaussian KDE over ``hist_data``."""
    import plotly.graph_objects as go
    from scipy import stats as scipy_stats

    raw = np.asarray(pd.to_numeric(pd.Series(hist_data), errors="coerce"), dtype=float)
    clean = raw[np.isfinite(raw)]
    if clean.size < 2 or float(np.min(clean)) == float(np.max(clean)):
        raise ValueError("hist_data must contain at least 2 distinct finite values.")

    curve_x = np.linspace(float(np.min(clean)), float(np.max(clean)), n_points)
    curve_y = scipy_stats.gaussian_kde(clean)(curve_x)
    return go.Scatter(x=curve_x, y=curve_y, mode="lines", name=name)


def get_box_trace(
    series: pd.Series,
    color: str = _MAIN_COLOR,
    orientation: str = "v",
) -> Any:
    """Build a precomputed Plotly Box trace from ``series``."""
    import plotly.graph_objects as go

    if orientation not in ("v", "h"):
        raise ValueError(f"orientation must be 'v' or 'h', got '{orientation}'.")

    numeric = pd.to_numeric(series, errors="coerce")
    clean = numeric[np.isfinite(numeric)]
    if clean.empty:
        raise ValueError("series must contain at least one finite numeric value.")
    q1, median, q3 = clean.quantile([0.25, 0.5, 0.75])
    kwargs: dict[str, Any] = {
        "q1": [float(q1)],
        "median": [float(median)],
        "q3": [float(q3)],
        "lowerfence": [float(clean.min())],
        "upperfence": [float(clean.max())],
        "mean": [float(clean.mean())],
        "marker": {"color": color},
        "boxpoints": False,
        "orientation": orientation,
    }
    axis_key = "x" if orientation == "v" else "y"
    kwargs[axis_key] = [series.name]
    return go.Box(**kwargs)


def describe_1d_numeric_plot(
    df: pd.DataFrame,
    col: str,
    show_density: bool = True,
    show_box: bool = True,
    nbins: int = DEFAULT_NBINS_HISTOGRAM,
    plot_kwargs: dict[str, Any] | None = None,
    binsize: float | None = None,
    is_trim: bool = False,
    kde_npoints: int = _KDE_DEFAULT_NPOINTS,
) -> Any:
    """Build a combined Plotly histogram, KDE, and boxplot figure for ``df[col]``."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    bin_edges, bin_values, bin_centers, resolved_binsize = calculate_bin(
        df[col], nbins=nbins, binsize=binsize
    )
    hover_text = [
        f"{col}={left}-{right}"
        for left, right in zip(bin_edges[:-1], bin_edges[1:], strict=True)
    ]

    fig = make_subplots(rows=1, cols=1, specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=bin_centers,
            y=bin_values,
            name="count",
            hovertext=hover_text,
            hovertemplate="%{hovertext}<br>count=%{y:.0f}",
        )
    )
    if resolved_binsize > 0:
        fig.update_xaxes(
            tick0=bin_edges[0],
            dtick=resolved_binsize * max(1, math.ceil(len(bin_edges) / 10)),
        )
    fig.update_layout(bargap=0.01, width=620, height=480)

    numeric = pd.to_numeric(df[col], errors="coerce")
    clean = numeric[np.isfinite(numeric)]
    kde_added = False
    if show_density and clean.nunique() > 1:
        kde_trace = make_kde(clean, n_points=kde_npoints)
        kde_trace.hovertemplate = f"{col}=%{{x:.2f}}<br>kde=%{{y:.4f}}"
        fig.add_trace(kde_trace, secondary_y=True)
        kde_added = True

    if show_box and not clean.empty:
        box_trace = get_box_trace(clean.rename(col), color=_MAIN_COLOR, orientation="h")
        box_trace.update(xaxis="x3", yaxis="y3", name="", showlegend=False)
        fig.add_trace(box_trace)

    fig.update_xaxes(anchor="y", domain=[0.0, 1.0], title={"text": col})
    fig.layout.xaxis3 = {
        "anchor": "y3",
        "domain": [0.0, 1.0],
        "matches": "x",
        "showticklabels": False,
    }
    fig.layout.yaxis = {
        "anchor": "x",
        "domain": [0.0, 0.8316],
        "title": {"text": "count"},
    }
    fig.layout.yaxis3 = {
        "anchor": "x3",
        "domain": [0.8416, 1.0],
        "matches": "y3",
        "showline": False,
        "showticklabels": False,
        "ticks": "",
    }

    title = f"Trimmed distribution of {col}" if is_trim else f"Distribution of {col}"
    layout_cfg: dict[str, Any] = {
        "title": title,
        "xaxis_title": col,
        "yaxis_title": "count",
        "width": 570,
        "height": 480,
        "legend": {
            "title": "",
            "orientation": "h",
            "yanchor": "top",
            "y": 1.12,
            "xanchor": "right",
            "x": 0.95,
        },
    }
    if plot_kwargs:
        layout_cfg.update(plot_kwargs)
    fig.update_layout(**layout_cfg)

    if kde_added and fig.layout.yaxis2 is not None:
        fig.layout.yaxis2.update(title_text="density")
    return fig


def plotly_ts_box_plot(
    pdf: pd.DataFrame,
    col_datetime: str,
    col_target: str,
    title: str = "",
    lower_bound: float | None = None,
    upper_bound: float | None = None,
) -> Any:
    """Build a Plotly box plot of ``col_target`` over ``col_datetime``."""
    import plotly.graph_objects as go

    target = pdf[col_target]
    mask = pd.Series(True, index=pdf.index)
    if lower_bound is not None:
        mask &= target >= target.quantile(lower_bound)
    if upper_bound is not None:
        mask &= target <= target.quantile(upper_bound)
    filtered = pdf[mask]

    fig = go.Figure()
    fig.add_trace(
        go.Box(x=filtered[col_datetime], y=filtered[col_target], name=col_target)
    )
    fig.update_layout(title=title)
    return fig


def _plot_1d_over_time(
    df: pd.DataFrame,
    time_column: str,
    value_column: str,
    agg: str,
    title: str = "",
    **kwargs: Any,
) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    grouped = (
        df.groupby(time_column)[value_column]
        .agg(agg)
        .reset_index()
        .sort_values([time_column])
    )
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Table", "Figure"),
        specs=[[{"type": "table"}, {"type": "xy"}]],
    )
    fig.add_trace(
        go.Table(
            header={
                "values": list(grouped.columns),
                "fill_color": "paleturquoise",
                "align": "left",
            },
            cells={
                "values": [grouped[time_column], grouped[value_column]],
                "fill_color": "lavender",
                "align": "left",
            },
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=grouped[time_column], y=grouped[value_column], mode="lines"),
        row=1,
        col=2,
    )
    layout_kwargs = dict(kwargs)
    if title and "title" not in layout_kwargs:
        layout_kwargs["title"] = title
    fig.update_layout(**layout_kwargs)
    return fig


def plot_1d_distinct_values_over_time(
    df: pd.DataFrame,
    time_column: str,
    value_column: str,
    title: str = "",
    **kwargs: Any,
) -> Any:
    """Plot distinct counts of ``value_column`` over ``time_column`` with a table."""
    return _plot_1d_over_time(
        df, time_column, value_column, agg="nunique", title=title, **kwargs
    )


def plot_1d_sum_values_over_time(
    df: pd.DataFrame,
    time_column: str,
    value_column: str,
    title: str = "",
    **kwargs: Any,
) -> Any:
    """Plot summed values of ``value_column`` over ``time_column`` with a table."""
    return _plot_1d_over_time(
        df, time_column, value_column, agg="sum", title=title, **kwargs
    )


def plot_2d_distinct_values_over_time(
    df: pd.DataFrame,
    time_column: str,
    value_column: str,
    breakdown_column: str,
    **kwargs: Any,
) -> Any:
    """Plot distinct counts over ``time_column`` stacked by ``breakdown_column``."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    distinct_counts = (
        df.groupby([time_column, breakdown_column])[value_column]
        .nunique()
        .reset_index()
    )
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Table", "Figure"),
        specs=[[{"type": "table"}, {"type": "xy"}]],
    )
    fig.add_trace(
        go.Table(
            header={
                "values": list(distinct_counts.columns),
                "fill_color": "paleturquoise",
                "align": "left",
            },
            cells={
                "values": [
                    distinct_counts[time_column],
                    distinct_counts[breakdown_column],
                    distinct_counts[value_column],
                ],
                "fill_color": "lavender",
                "align": "left",
            },
        ),
        row=1,
        col=1,
    )
    for breakdown_val in distinct_counts[breakdown_column].unique():
        sub = distinct_counts[distinct_counts[breakdown_column] == breakdown_val]
        fig.add_trace(
            go.Bar(x=sub[time_column], y=sub[value_column], name=str(breakdown_val)),
            row=1,
            col=2,
        )
    fig.update_layout(barmode="stack", **kwargs)
    return fig


def compare_distribution(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    cname_target: str,
    nbins: int = 100,
) -> Any:
    """Build a 3-row Plotly histogram comparing ``cname_target`` across splits."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=3, cols=1)
    for row_idx, (df, name) in enumerate(
        ((df_train, "Train"), (df_val, "Validation"), (df_test, "Test")),
        start=1,
    ):
        fig.add_trace(
            go.Histogram(x=df[cname_target], nbinsx=nbins, name=name),
            row=row_idx,
            col=1,
        )
    fig.update_layout(
        height=600, width=800, title_text="Distribution of Target Variable"
    )
    return fig


def _within_tolerance(
    actual: pd.Series, predicted: pd.Series, pct_tolerance: int
) -> pd.Series:
    ratio = pct_tolerance / 100.0
    lower = (1.0 - ratio) * actual
    upper = (1.0 + ratio) * actual
    lo = np.minimum(lower, upper)
    hi = np.maximum(lower, upper)
    return ((predicted >= lo) & (predicted <= hi)).astype(int)


def evaluate_predictions(
    pdf_train: pd.DataFrame,
    pdf_val: pd.DataFrame,
    pdf_test: pd.DataFrame,
    cname_target: str,
    predicted_col: str = "predicted_values",
    thresholds: Sequence[int] = tuple(range(5, 55, 5)),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute hit counts and percentage accuracy within relative tolerance bands."""
    df_records = pd.DataFrame(index=["Train", "Val", "Test"])
    df_accuracy = pd.DataFrame(index=["Train", "Val", "Test"])

    for pct in thresholds:
        col_label = f"{pct}%"
        for df, df_name in (
            (pdf_train, "Train"),
            (pdf_val, "Val"),
            (pdf_test, "Test"),
        ):
            hits = _within_tolerance(df[cname_target], df[predicted_col], pct)
            df_records.loc[df_name, col_label] = int(hits.sum())
            df_accuracy.loc[df_name, col_label] = (
                float(100.0 * hits.mean()) if len(hits) > 0 else 0.0
            )
    return df_records, df_accuracy


def accuracy_over_breakdown_col(
    pdf: pd.DataFrame,
    cname_target: str,
    col_breakdown: str = "etl_date",
    predicted_col: str = "predicted_values",
    thresholds: Sequence[int] = tuple(range(5, 55, 5)),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute relative-tolerance accuracy grouped by ``col_breakdown``."""
    df_accuracy = pd.DataFrame()
    for pct in thresholds:
        hits = _within_tolerance(pdf[cname_target], pdf[predicted_col], pct)
        df_accuracy[f"{pct}%"] = 100.0 * hits.groupby(pdf[col_breakdown]).mean()
    df_sample = pdf.groupby(col_breakdown).size().to_frame(name="count")
    return df_accuracy, df_sample


def describe_sns_2d_numeric_with_label(
    df: pd.DataFrame,
    feature_name: str,
    label_name: str = "label",
    figsize: tuple[float, float] = (32, 5),
) -> tuple[Any, Any]:
    """Plot KDE and stacked histogram of ``feature_name`` split by ``label_name``."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(1, 2, figsize=figsize)
    label_values = list(df[label_name].dropna().unique())
    sns.kdeplot(
        x=df[feature_name],
        hue=df[label_name],
        hue_order=label_values,
        common_norm=False,
        ax=ax[0],
    )
    discrete = df[feature_name].nunique() <= 1000
    sns.histplot(
        x=df[feature_name],
        hue=df[label_name],
        hue_order=label_values,
        discrete=discrete,
        multiple="stack",
        ax=ax[1],
        element="poly",
    )
    return fig, ax


def plot_correlation(
    plot_df: pd.DataFrame,
    tshold: float = 0.9,
    title: str = "",
    figsize: tuple[float, float] = (24, 24),
) -> tuple[Any, Any]:
    """Plot a lower-triangular correlation heatmap filtered above ``tshold``."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    corr = plot_df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        corr[corr > tshold],
        mask=mask,
        vmin=-1,
        vmax=1,
        center=0,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        annot_kws={"fontsize": 10, "fontweight": "bold"},
        cbar=False,
        ax=ax,
    )
    ax.tick_params(left=False, bottom=False)
    ax.set_xticklabels(
        ax.get_xticklabels(), rotation=45, horizontalalignment="right", fontsize=12
    )
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=12)
    ax.set_title(title, fontsize=16)
    return fig, ax


def plot_confusion_matrix_with_details(
    y_true: Sequence[Any] | np.ndarray,
    y_pred: Sequence[Any] | np.ndarray,
    labels: Sequence[Any],
    figsize: tuple[float, float] = (15, 15),
) -> tuple[Any, Any]:
    """Plot a confusion matrix annotated with counts, row percentages, and precision."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, precision_score

    label_list = list(labels)
    cm = confusion_matrix(y_true, y_pred, labels=label_list)
    precision = precision_score(
        y_true, y_pred, labels=label_list, average=None, zero_division=0
    )
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_percentage = np.divide(
        cm * 100.0, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0
    )

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor("white")
    ax.matshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(label_list)))
    ax.set_yticks(np.arange(len(label_list)))
    ax.set_xticklabels(label_list, color="black")
    ax.set_yticklabels(label_list, color="black")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "black" if i == j else "red"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({cm_percentage[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=color,
            )
        ax.text(
            cm.shape[1],
            i,
            f"Precision: {precision[i]:.2f}",
            va="center",
            color="black",
        )

    ax.set_title("Confusion Matrix", color="black")
    ax.set_xlabel("Predicted label", color="black")
    ax.set_ylabel("True label", color="black")
    return fig, ax
