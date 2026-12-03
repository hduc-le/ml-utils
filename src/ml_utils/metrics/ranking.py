from __future__ import annotations

import numpy as np
import pandas as pd


def flatten_multilevel_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with MultiIndex columns joined by underscores."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [
            "_".join(str(part) for part in col if str(part) != "").strip()
            for col in out.columns.to_flat_index()
        ]
    return out


def assign_tag(
    df: pd.DataFrame,
    score_col: str = "prob",
    tag_col: str = "tag",
    n: int = 10,
) -> pd.DataFrame:
    """Sort by descending ``score_col`` and assign equal-sized rank tags ``1..n``."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    if score_col not in df.columns:
        raise KeyError(f"Column '{score_col}' not found in DataFrame.")

    out = df.sort_values(by=score_col, ascending=False).reset_index(drop=True)
    if out.empty:
        out[tag_col] = pd.Series(dtype=np.int32)
        return out

    # Floor-scaled rank indexing avoids ZeroDivisionError when len(out) < n.
    ranks = np.arange(len(out), dtype=np.int64)
    out[tag_col] = (np.floor(ranks * n / len(out)).astype(np.int32)) + 1
    return out


def get_pr_rc_by_tag(
    df: pd.DataFrame,
    cname_target: str = "flag_bad",
    tag_col: str = "tag",
) -> pd.DataFrame:
    """Compute per-tag and cumulative precision/recall lift metrics."""
    if cname_target not in df.columns:
        raise KeyError(f"Target column '{cname_target}' not found in DataFrame.")
    if tag_col not in df.columns:
        raise KeyError(f"Tag column '{tag_col}' not found in DataFrame.")

    result = df.groupby(tag_col, sort=True).agg({cname_target: ["count", "sum"]})
    result = flatten_multilevel_columns(result).reset_index()
    result = result.rename(
        columns={
            f"{cname_target}_sum": "n_positives",
            f"{cname_target}_count": "n_samples",
        }
    )

    result["n_samples_cumsum"] = result["n_samples"].cumsum()
    result["n_positives_cumsum"] = result["n_positives"].cumsum()

    total_samples = float(result["n_samples"].sum())
    total_positives = float(result["n_positives"].sum())

    result["percentage_samples"] = (
        result["n_samples"] / total_samples * 100.0 if total_samples > 0 else 0.0
    )
    result["percentage_positives"] = (
        result["n_positives"] / total_positives * 100.0 if total_positives > 0 else 0.0
    )
    result["Precision (%)"] = np.where(
        result["n_samples"] > 0,
        result["n_positives"] / result["n_samples"] * 100.0,
        0.0,
    )
    result["Precision_acc (%)"] = np.where(
        result["n_samples_cumsum"] > 0,
        result["n_positives_cumsum"] / result["n_samples_cumsum"] * 100.0,
        0.0,
    )
    result["Recall (%)"] = (
        result["n_positives"] / total_positives * 100.0 if total_positives > 0 else 0.0
    )
    result["Recall_acc (%)"] = (
        result["n_positives_cumsum"] / total_positives * 100.0
        if total_positives > 0
        else 0.0
    )
    return result
