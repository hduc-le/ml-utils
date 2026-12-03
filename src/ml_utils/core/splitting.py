from __future__ import annotations

import pandas as pd


def train_test_split_out_of_time(
    df: pd.DataFrame,
    datetime_column: str,
    train_fraction: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into chronological train and test sets by timestamp.

    All rows sharing the split timestamp are placed in ``test_df`` to avoid
    temporal leakage across identical timestamps.
    """
    if datetime_column not in df.columns:
        raise KeyError(f"Column '{datetime_column}' not found in DataFrame.")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError(
            f"train_fraction must be strictly between 0 and 1, got {train_fraction}."
        )
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    if df[datetime_column].isna().any():
        raise ValueError(
            f"Column '{datetime_column}' contains null values; "
            "drop or impute them before splitting."
        )

    sorted_df = df.sort_values(by=datetime_column)
    date_counts = (
        sorted_df.groupby(datetime_column, sort=True).size().reset_index(name="count")
    )
    if len(date_counts) < 2:
        raise ValueError(
            f"Need at least 2 distinct values in '{datetime_column}' to perform "
            "an out-of-time split."
        )

    date_counts["cumulative_count"] = date_counts["count"].cumsum()
    train_size = max(1, int(len(sorted_df) * train_fraction))
    split_candidates = date_counts[date_counts["cumulative_count"] > train_size]
    if split_candidates.empty:
        split_date = date_counts[datetime_column].iloc[-1]
    else:
        split_date = split_candidates[datetime_column].iloc[0]
        if split_date == date_counts[datetime_column].iloc[0]:
            # Keep train_df non-empty if the first timestamp exceeds train_size.
            split_date = date_counts[datetime_column].iloc[1]

    train_df = sorted_df[sorted_df[datetime_column] < split_date]
    test_df = sorted_df[sorted_df[datetime_column] >= split_date]
    return train_df, test_df
