from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from pandas.io.formats.style import Styler

DEFAULT_PERCENTILES: tuple[float, ...] = (
    0.01,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    0.99,
)
DEFAULT_NBINS_HISTOGRAM = 20

_HISTFUNC_MAP: dict[str, Callable[[np.ndarray], Any]] = {
    "count": lambda arr: int(len(arr)),
    "sum": lambda arr: float(np.sum(arr)) if len(arr) else 0.0,
    "min": lambda arr: float(np.min(arr)) if len(arr) else float("nan"),
    "max": lambda arr: float(np.max(arr)) if len(arr) else float("nan"),
    "avg": lambda arr: float(np.mean(arr)) if len(arr) else float("nan"),
}


def get_mode_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return mode value, count, and share per column in ``df``."""
    n_rows = len(df)
    rows: list[list[Any]] = []
    for col in df.columns:
        if n_rows == 0:
            rows.append([col, None, 0])
            continue
        counts = df[col].value_counts(dropna=False)
        rows.append([col, counts.idxmax(), int(counts.max())])

    mode_df = pd.DataFrame(rows, columns=["column", "mode", "mode_count"]).set_index(
        "column"
    )
    mode_df["mode_perc"] = mode_df["mode_count"] / n_rows if n_rows > 0 else 0.0
    return mode_df


def data_overview(df: pd.DataFrame, verbose: bool = False) -> Styler:
    """Return a color-coded Styler summarizing column quality metrics for ``df``."""
    if df.empty:
        raise ValueError("Cannot compute data_overview on an empty DataFrame.")

    def highlight(row: pd.Series) -> list[str]:
        styles = ["" for _ in row.index]
        if row["dtype"].name == "object":
            styles[row.index.get_loc("dtype")] = "color: red; font-weight: bold"

        if (row["unique_perc"] <= 0.05) and (row["unique_count"] <= 100):
            styles[row.index.get_loc("unique_count")] = "color: blue; font-weight: bold"
        if row["unique_perc"] <= 0.1:
            styles[row.index.get_loc("unique_perc")] = "color: blue"

        for count_col, perc_col in (
            ("null_count", "null_perc"),
            ("zero_count", "zero_perc"),
            ("blank_count", "blank_perc"),
        ):
            if row[perc_col] >= 0.2:
                styles[row.index.get_loc(count_col)] = "color: red; font-weight: bold"
                styles[row.index.get_loc(perc_col)] = "color: red; font-weight: bold"
            elif row[perc_col] >= 0.1:
                styles[row.index.get_loc(count_col)] = "color: red"
                styles[row.index.get_loc(perc_col)] = "color: red"

        if row["unique_count"] <= 1:
            styles[row.index.get_loc("unique_count")] = "background-color: yellow"

        if row["dup_perc"] <= 0.2:
            styles[row.index.get_loc("dup_count")] = "color: blue; font-weight: bold"
            styles[row.index.get_loc("dup_perc")] = "color: blue; font-weight: bold"

        if row["hit_rate"] <= 0.5:
            styles[row.index.get_loc("hit_rate")] = "color: red; font-weight: bold"
        elif row["hit_rate"] <= 0.6:
            styles[row.index.get_loc("hit_rate")] = "color: red"
        return styles

    n_rows = len(df)
    data_type = df.dtypes
    working = df.copy()
    object_cols = [col for col in working.columns if working[col].dtype == "object"]
    if object_cols:
        working[object_cols] = working[object_cols].astype("string")

    unique_count = working.nunique()
    null_count = working.isna().sum()
    zero_count = working.isin([0, "0"]).sum()
    blank_count = working.isin(["", "{}", "[]"]).sum()

    unique_perc = unique_count / n_rows
    null_perc = null_count / n_rows
    zero_perc = zero_count / n_rows
    blank_perc = blank_count / n_rows
    dup_count = [
        int(working.duplicated(subset=[col], keep="first").sum())
        for col in working.columns
    ]
    dup_perc = [count / n_rows for count in dup_count]
    hit_rate = 1.0 - null_perc

    overview = pd.DataFrame(
        {
            "total": n_rows,
            "dtype": data_type,
            "unique_count": unique_count,
            "unique_perc": unique_perc,
            "dup_count": dup_count,
            "dup_perc": dup_perc,
            "blank_count": blank_count,
            "zero_count": zero_count,
            "null_count": null_count,
            "blank_perc": blank_perc,
            "zero_perc": zero_perc,
            "null_perc": null_perc,
            "hit_rate": hit_rate,
        }
    )
    overview.insert(0, "#", np.arange(1, 1 + len(overview)))

    if verbose:
        overview = pd.concat([overview, get_mode_table(working)], axis=1)

    border_props = [
        ("border-left-color", "black"),
        ("border-left-style", "dotted"),
        ("border-left-width", "thin"),
    ]
    styler = (
        overview.style.format(
            {
                "blank_count": lambda x: x if x > 0 else "-",
                "zero_count": lambda x: x if x > 0 else "-",
                "null_count": lambda x: x if x > 0 else "-",
                "dup_count": lambda x: x if x > 0 else "-",
                "unique_perc": lambda x: f"{x:.2%}" if x >= 0.1 else "-",
                "blank_perc": lambda x: f"{x:.2%}" if x >= 0.01 else "-",
                "zero_perc": lambda x: f"{x:.2%}" if x >= 0.01 else "-",
                "null_perc": lambda x: f"{x:.2%}" if x >= 0.01 else "-",
                "dup_perc": lambda x: f"{x:.2%}" if x >= 0.01 else "-",
                "hit_rate": lambda x: f"{x:.2%}" if x >= 0.01 else "-",
            }
        )
        .apply(highlight, axis=1)
        .set_properties(**{"text-align": "center"})
        .set_properties(
            **dict(border_props),
            subset=["unique_count", "dup_count", "blank_count", "blank_perc"],
        )
    )
    if verbose:
        styler = (
            styler.format(
                {"mode_perc": lambda x: f"{x:.2%}" if x >= 0.01 else "-"},
                subset=["mode_perc"],
            )
            .set_properties(**dict(border_props), subset=["mode"])
            .set_properties(
                **{
                    "max-width": "200px",
                    "overflow": "hidden",
                    "text-overflow": "ellipsis",
                },
                subset=["mode"],
            )
        )
    return styler


def _format_percentile_label(p: float) -> str:
    pct = p * 100.0
    if float(pct).is_integer():
        return f"{int(pct)}%"
    return f"{pct:g}%"


def series_get_percentiles(
    series: pd.Series, percentiles: Sequence[float] | None = None
) -> pd.Series:
    """Return requested quantiles of a numeric Series."""
    pcts = list(DEFAULT_PERCENTILES if percentiles is None else percentiles)
    numeric = pd.to_numeric(series, errors="coerce")
    quantiles = numeric.quantile(pcts)
    quantiles.index = [_format_percentile_label(p) for p in pcts]
    return quantiles


def describe_percentiles(
    df: pd.DataFrame,
    col: str,
    percentiles: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Return univariate statistics (count, null rate, skew, kurt, percentiles)."""
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found in DataFrame.")
    if df.empty:
        raise ValueError("Cannot describe percentiles of an empty DataFrame.")

    pcts = sorted(DEFAULT_PERCENTILES if percentiles is None else percentiles)
    numeric = pd.to_numeric(df[col], errors="coerce")
    rows: dict[str, float] = {
        "count": float(numeric.count()),
        "nan": float(numeric.isna().mean()),
        "mean": float(numeric.mean()),
        "std": float(numeric.std()),
        "skew": float(numeric.skew()),
        "kurt": float(numeric.kurtosis()),
        "min": float(numeric.min()),
    }
    quantiles = numeric.quantile(pcts)
    for p, val in zip(pcts, quantiles, strict=True):
        rows[_format_percentile_label(p)] = float(val)
    rows["max"] = float(numeric.max())
    return pd.DataFrame({"value": rows})


def describe_percentiles_shortened(
    df: pd.DataFrame,
    col: str,
    percentiles: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Return extended univariate statistics including trimmed mean, mode, MAD, IQR."""
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found in DataFrame.")
    if df.empty:
        raise ValueError("Cannot describe percentiles of an empty DataFrame.")

    pcts = sorted(DEFAULT_PERCENTILES if percentiles is None else percentiles)
    numeric = pd.to_numeric(df[col], errors="coerce")
    q_extra = numeric.quantile([0.01, 0.25, 0.75, 0.99])
    min_val = float(numeric.min())
    max_val = float(numeric.max())
    mean_val = numeric.mean()
    mode_series = numeric.mode(dropna=True)

    v1 = float(q_extra.loc[0.01])
    v99 = float(q_extra.loc[0.99])
    trimmed = numeric[(numeric >= v1) & (numeric <= v99)]

    rows: dict[str, float] = {
        "count": float(len(df)),
        "null": float(numeric.isna().mean()),
        "mean": float(mean_val),
        "tr_mean": float(trimmed.mean()) if not trimmed.empty else float("nan"),
        "std": float(numeric.std()),
        "skew": float(numeric.skew()),
        "kurt": float(numeric.kurtosis()),
        "min": min_val,
        "mode": float(mode_series.iloc[0]) if not mode_series.empty else float("nan"),
        "mad": (
            float((numeric - mean_val).abs().mean())
            if pd.notna(mean_val)
            else float("nan")
        ),
        "range": max_val - min_val,
        "IQR": float(q_extra.loc[0.75] - q_extra.loc[0.25]),
    }
    quantiles = numeric.quantile(pcts)
    for p, val in zip(pcts, quantiles, strict=True):
        rows[_format_percentile_label(p)] = float(val)
    rows["max"] = max_val
    return pd.DataFrame({"value": rows})


def style_describe_percentiles(percentile_df: pd.DataFrame) -> Styler:
    """Apply clean numeric/percentage formatting to a ``describe_percentiles`` table."""
    styler = percentile_df.style.format("{:.2f}")
    pct_rows = [k for k in ("nan", "null") if k in percentile_df.index]
    if pct_rows:
        styler = styler.format("{:.2%}", subset=pd.IndexSlice[pct_rows, :])
    non_special = [
        idx
        for idx in percentile_df.index
        if idx not in {"skew", "kurt", "nan", "null", "std"}
    ]
    if non_special:
        styler = styler.format("{:.1f}", subset=pd.IndexSlice[non_special, :])
    return styler


def describe_numeric_with_label(
    df: pd.DataFrame, column_name: str, label: str = "label"
) -> pd.DataFrame:
    """Compare percentile distributions of ``column_name`` across ``label`` classes."""
    if column_name not in df.columns or label not in df.columns:
        raise KeyError(
            f"Columns '{column_name}' and '{label}' must exist in DataFrame."
        )
    pcts = [0.01, *(i * 0.1 for i in range(1, 10)), 0.99]
    merged: pd.DataFrame | None = None
    for value in df[label].dropna().unique():
        stats = (
            pd.to_numeric(df.loc[df[label] == value, column_name], errors="coerce")
            .describe(percentiles=pcts)
            .reset_index()
        )
        stats.columns = ["Describe", f"Label_{value}"]
        merged = stats if merged is None else pd.merge(merged, stats, on="Describe")
    return pd.DataFrame(columns=["Describe"]) if merged is None else merged


def describe_2d_category_data_extend(
    df_input: pd.DataFrame,
    cate_col1: str,
    cate_col2: str,
    dropna: bool = True,
    threshold_cate_1: int | None = 9,
    threshold_cate_2: int | None = 9,
) -> pd.DataFrame:
    """Cross-tabulate two categorical columns with row % and column % breakdowns."""
    if cate_col1 not in df_input.columns or cate_col2 not in df_input.columns:
        raise KeyError(f"Columns '{cate_col1}' and '{cate_col2}' must exist.")

    working = df_input[[cate_col1, cate_col2]].copy()
    if dropna:
        working = working.dropna(subset=[cate_col1, cate_col2])
    if working.empty:
        return pd.DataFrame(columns=[f"{cate_col1} / {cate_col2}", "Total", "%Total"])

    for col, limit in ((cate_col1, threshold_cate_1), (cate_col2, threshold_cate_2)):
        if isinstance(working[col].dtype, pd.CategoricalDtype):
            working[col] = working[col].astype("object")
        if limit is not None and limit > 0 and working[col].nunique() > limit:
            top_vals = set(working[col].value_counts().head(limit).index)
            working[col] = working[col].astype("object")
            keep = working[col].isin(top_vals) | working[col].isna()
            working[col] = working[col].where(keep, "Others")

    df_count = (
        working.groupby([cate_col1, cate_col2], dropna=dropna)
        .size()
        .unstack(fill_value=0)
    )
    col_names = list(df_count.columns)
    col_totals = df_count.sum(axis=0)
    grand_total = float(col_totals.sum())

    df_count.loc["Total"] = col_totals
    row_totals_with_total = df_count.sum(axis=1)

    df_pct = pd.DataFrame(index=df_count.index)
    for col_val in col_names:
        denom = row_totals_with_total.replace(0, np.nan)
        df_pct[f"percentile_hor_{col_val}"] = (
            (df_count[col_val] / denom * 100.0).fillna(0.0).round(2)
        )
    for col_val in col_names:
        col_sum = float(col_totals[col_val])
        df_pct[f"percentile_ver_{col_val}"] = (
            (df_count[col_val] / col_sum * 100.0).round(2) if col_sum > 0 else 0.0
        )

    df_count["Total"] = row_totals_with_total
    df_count["%Total"] = (
        (df_count["Total"] / grand_total * 100.0).round(2) if grand_total > 0 else 0.0
    )

    out = df_count.join(df_pct).reset_index()
    out[cate_col1] = out[cate_col1].astype("string")
    return out.rename(columns={cate_col1: f"{cate_col1} / {cate_col2}"})


def describe_cate_with_label_style(
    pdf: pd.DataFrame,
    subset: Sequence[str] | None = None,
    with_gradient: bool = False,
) -> Styler:
    """Highlight max (red) and min (blue) cells across label breakdown columns."""
    default_subset = [
        c for c in ("percentile_ver_0", "percentile_ver_1", "Total") if c in pdf.columns
    ]
    target_cols = list(default_subset if subset is None else subset)

    def highlight_extreme(series: pd.Series, fn: Callable[..., Any], props: str) -> Any:
        body = series.iloc[:-1] if len(series) > 1 else series
        if body.isna().all():
            return [""] * len(series)
        target = fn(body.to_numpy(dtype=float))
        styles = np.where(series.to_numpy(dtype=float) == target, props, "").tolist()
        if len(series) > 1:
            styles[-1] = ""
        return styles

    styler = pdf.style
    if with_gradient and "Total" in pdf.columns:
        styler = styler.background_gradient(cmap="PuBu", subset=["Total"])
    if target_cols:
        styler = styler.apply(
            highlight_extreme,
            axis=0,
            fn=np.nanmax,
            props="color: red; font-weight: bold",
            subset=target_cols,
        ).apply(
            highlight_extreme,
            axis=0,
            fn=np.nanmin,
            props="color: blue",
            subset=target_cols,
        )
    return styler


def pearson(num1: pd.Series, num2: pd.Series) -> float:
    """Compute Pearson correlation, imputing NaNs with each series mean."""
    from scipy import stats as scipy_stats

    mean1 = num1.mean()
    mean2 = num2.mean()
    if pd.isna(mean1) or pd.isna(mean2):
        return 0.0
    s1 = num1.fillna(mean1)
    s2 = num2.fillna(mean2)
    if s1.nunique() < 2 or s2.nunique() < 2:
        return 0.0
    return float(scipy_stats.pearsonr(s1, s2).statistic)


def increment_numeric(x: float, delta: float) -> float:
    """Add ``delta`` to ``x`` while mitigating binary floating-point drift."""
    if not delta:
        return float(x)
    scale = 1.0 / abs(delta)
    newx = (scale * x + scale * delta) / scale if scale > 1.0 else x + delta
    if len(str(newx)) > 16 and len(str(newx)) >= len(str(x)) + len(str(delta)):
        newx = float(f"{newx:.12f}")
    return float(newx)


def round_bin_size(raw_binsize: float) -> float:
    """Round a positive finite raw bin width up to a clean 1/2/5 * 10^k step."""
    if not math.isfinite(raw_binsize) or raw_binsize <= 0:
        return 0.0
    multiplier = 1.0
    b = float(raw_binsize)
    while b < 1.0:
        b *= 10.0
        multiplier /= 10.0
    while b > 10.0:
        b /= 10.0
        multiplier *= 10.0

    for step in (1.0, 2.0, 5.0, 10.0):
        if step >= b:
            return step * multiplier
    return 10.0 * multiplier


def calculate_bin_number(
    series: pd.Series, max_nbins: int = DEFAULT_NBINS_HISTOGRAM
) -> int:
    """Choose a histogram bin count capped by ``max_nbins`` and unique values."""
    n_unique = int(series.dropna().nunique())
    if n_unique <= 0:
        return 0
    return min(max_nbins, n_unique)


def aggregate_value_by_bin(
    series: pd.Series,
    binsize: float,
    histfunc: str | Callable[[np.ndarray], Any] = "count",
) -> tuple[list[float], list[Any], list[float], float]:
    """Aggregate a numeric Series into half-open bins of width ``binsize``."""
    if isinstance(histfunc, str):
        if histfunc not in _HISTFUNC_MAP:
            supported = ", ".join(sorted(_HISTFUNC_MAP))
            raise ValueError(
                f"Invalid histfunc '{histfunc}'. Supported values: {supported}."
            )
        agg_fn = _HISTFUNC_MAP[histfunc]
    else:
        agg_fn = histfunc

    numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    values = numeric[np.isfinite(numeric)]
    if values.size == 0:
        return [0.0, 1.0], [agg_fn(values)], [0.5], 0.0
    if not math.isfinite(binsize) or binsize <= 0:
        center = float(values[0])
        return [center - 0.5, center + 0.5], [agg_fn(values)], [center], 0.0

    min_value = float(np.min(values))
    max_value = float(np.max(values))

    start_value = float(
        Decimal(math.floor(min_value / binsize)) * Decimal(str(binsize))
    )
    if start_value > min_value:
        stepped = increment_numeric(start_value, -binsize)
        start_value = stepped if stepped <= min_value else min_value
    bin_edges: list[float] = [float(start_value)]
    bin_values: list[Any] = []
    bin_centers: list[float] = []

    while bin_edges[-1] <= max_value:
        x0 = bin_edges[-1]
        x1 = increment_numeric(x0, binsize)
        if x1 <= x0:
            raise ValueError(
                f"binsize {binsize} is too small to advance from {x0} in float64."
            )
        center = increment_numeric(x0, binsize / 2.0)
        mask = (values >= x0) & (values < x1)
        bin_values.append(agg_fn(values[mask]))
        bin_edges.append(x1)
        bin_centers.append(center)
    return bin_edges, bin_values, bin_centers, float(binsize)


def calculate_bin(
    series: pd.Series,
    nbins: int | None = None,
    binsize: float | None = None,
) -> tuple[list[float], list[Any], list[float], float]:
    """Compute rounded bin edges, counts, centers, and width for ``series``."""
    if nbins is not None and nbins < 1:
        raise ValueError(f"nbins must be >= 1, got {nbins}.")
    if binsize is not None and (not math.isfinite(binsize) or binsize <= 0):
        raise ValueError(f"binsize must be positive and finite, got {binsize}.")

    numeric = pd.to_numeric(series, errors="coerce")
    clean = numeric[np.isfinite(numeric)]
    if clean.empty:
        return [0.0, 1.0], [0], [0.5], 0.0

    if binsize is not None:
        return aggregate_value_by_bin(clean, binsize)

    value_range = float(clean.max() - clean.min())
    target_nbins: float = float(DEFAULT_NBINS_HISTOGRAM if nbins is None else nbins)
    n_unique = int(clean.nunique())
    target_nbins = min(target_nbins, float(n_unique))
    raw_binsize = (
        value_range / target_nbins if target_nbins >= 1.0 and value_range > 0 else 0.0
    )
    rounded = round_bin_size(raw_binsize)
    return aggregate_value_by_bin(clean, rounded)


def transform_numeric_column(
    df: pd.DataFrame, col: str, dict_format: Mapping[Any, str]
) -> pd.Series:
    """Format each row of ``df[col]`` according to its index key in ``dict_format``."""
    formatted: dict[Any, str] = {}
    for idx in df.index:
        fmt = dict_format.get(idx, ".2f")
        val = df.loc[idx, col]
        formatted[idx] = "-" if pd.isna(val) else f"{float(val):{fmt}}"
    return pd.Series(formatted, name=col)


def describe_1d_numeric_table(
    df: pd.DataFrame,
    col: str,
    percentiles: Sequence[float] | None = None,
    fmt: str = ",.2f",
    is_2d: bool = False,
) -> pd.DataFrame:
    """Build a formatted 1-D or 2-D summary statistics table for ``df[col]``."""
    percentile_df = describe_percentiles_shortened(df, col, percentiles)
    dict_format: dict[str, str] = {
        "count": ",.0f",
        "mean": ",.2f",
        "tr_mean": ",.2f",
        "std": ",.2f",
        "null": ".2%",
        "skew": ".2f",
        "kurt": ".2f",
    }
    for stat in percentile_df.index:
        dict_format.setdefault(str(stat), fmt)
    percentile_df["value"] = transform_numeric_column(
        percentile_df, "value", dict_format
    )

    pcts = sorted(DEFAULT_PERCENTILES if percentiles is None else percentiles)
    pct_labels = [_format_percentile_label(p) for p in pcts]

    if is_2d:
        pct_keys = ["min", *pct_labels, "max"]
        desc_keys = ["count", "null", "mean", "tr_mean", "std", "skew", "kurt"]
        df_stat = (
            percentile_df.loc[desc_keys + pct_keys]
            .rename_axis("stat", axis="index")
            .reset_index()
        )
    else:
        quantiles_df = (
            percentile_df.loc[pct_labels]
            .rename_axis("percentile", axis="index")
            .reset_index()
        )
        desc_keys = [
            "count",
            "null",
            "min",
            "max",
            "mode",
            "mean",
            "tr_mean",
            "std",
            "mad",
            "range",
            "IQR",
            "skew",
            "kurt",
        ]
        descriptive_df = (
            percentile_df.loc[desc_keys].rename_axis("stat", axis="index").reset_index()
        )
        df_stat = pd.concat([descriptive_df, quantiles_df], axis=1)

    return df_stat.set_index("stat").rename_axis(None)
