from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_scalar, is_string_dtype
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

UNKNOWN_STRATEGIES = ("nan", "mean")
MISSING_LEVEL = "nan"
N_BUCKETS = 20


def _validate_frame(X: Any, columns: Iterable[str]) -> pd.DataFrame:
    """Check that ``X`` is a DataFrame containing every one of ``columns``."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"X must be a pandas DataFrame, got {type(X).__name__}.")
    missing = [col for col in columns if col not in X.columns]
    if missing:
        raise ValueError(f"Columns not found in X: {missing}.")
    return X


def _validate_target(X: pd.DataFrame, y: Any) -> pd.Series:
    """Return ``y`` as a Series aligned positionally with the rows of ``X``."""
    if y is None:
        raise ValueError("y is required to fit a target encoder.")
    values = np.asarray(y)
    if values.ndim != 1:
        raise ValueError(f"y must be 1-dimensional, got shape {values.shape}.")
    if len(values) != len(X):
        raise ValueError(f"X has {len(X)} rows but y has {len(values)}.")
    return pd.Series(values, index=X.index, name="target")


def _unknown_value(handle_unknown: str, y: pd.Series) -> float:
    """Resolve the encoding assigned to keys without a fitted target mean."""
    if handle_unknown not in UNKNOWN_STRATEGIES:
        raise ValueError(
            f"handle_unknown must be one of {UNKNOWN_STRATEGIES}, "
            f"got '{handle_unknown}'."
        )
    return float(y.mean()) if handle_unknown == "mean" else float("nan")


def _target_means(y: pd.Series, keys: Any) -> pd.Series:
    """Return the mean of ``y`` per key, ignoring rows whose key is missing."""
    return y.groupby(keys, observed=True).mean()


def _bucket_codes(values: pd.Series, bin_edges: np.ndarray) -> pd.Series:
    """Return the bucket index of each value; out-of-range values are missing."""
    return pd.cut(values, bins=bin_edges, labels=False, include_lowest=True)


def _map_encoding(
    keys: pd.Series, encoding: pd.Series, unknown_value: float
) -> pd.Series:
    """Map keys to target means; unseen and missing keys get ``unknown_value``."""
    return keys.map(encoding).astype(float).fillna(unknown_value)


def _as_category(keys: pd.Series, categories: pd.Index) -> pd.Categorical:
    """Build a categorical with fixed categories; other values become missing."""
    return pd.Categorical.from_codes(
        categories.get_indexer(keys), categories=categories
    )


def _as_level(values: pd.Series) -> pd.Series:
    """Return values as strings, with missing values as the ``"nan"`` level."""
    return values.astype(object).where(values.notna(), MISSING_LEVEL).astype(str)


def _interaction_key(first: pd.Series, second: pd.Series) -> pd.Series:
    return _as_level(first) + "_" + _as_level(second)


def _as_list(value: Any) -> list[Any]:
    """Return a list-like cell as a list, treating missing cells as empty."""
    if is_scalar(value) and pd.isna(value):
        return []
    return list(value)


class StatelessTransformer(TransformerMixin, BaseEstimator):
    """Base class for transformers that learn nothing during ``fit``."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> StatelessTransformer:
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True


class ColumnListTypeFeatureGenerator(TransformerMixin, BaseEstimator):
    """Expand a list-type column into indicator features for its frequent IDs.

    Adds a binary ``{id_col}_{id}`` column for each of the ``top_n`` most common IDs
    seen during ``fit`` and an ``{id_col}_other`` column counting the remaining IDs.
    Missing cells are treated as empty lists.
    """

    def __init__(self, id_col: str, top_n: int = 30) -> None:
        self.id_col = id_col
        self.top_n = top_n

    def fit(self, X: pd.DataFrame, y: Any = None) -> ColumnListTypeFeatureGenerator:
        if self.top_n < 1:
            raise ValueError(f"top_n must be >= 1, got {self.top_n}.")
        X = _validate_frame(X, [self.id_col])
        id_counts = Counter(item for cell in X[self.id_col] for item in _as_list(cell))
        self.top_ids_: list[Hashable] = [
            item for item, _ in id_counts.most_common(self.top_n)
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        X = _validate_frame(X, [self.id_col])
        lists = X[self.id_col].map(_as_list)
        top_ids = set(self.top_ids_)

        X_transformed = X.copy()
        for top_id in self.top_ids_:
            X_transformed[f"{self.id_col}_{top_id}"] = [
                int(top_id in items) for items in lists
            ]
        X_transformed[f"{self.id_col}_other"] = [
            sum(item not in top_ids for item in items) for items in lists
        ]
        return X_transformed


class TargetEncoder(TransformerMixin, BaseEstimator):
    """Add ``target_{column}`` features holding the mean target of each category.

    ``columns`` defaults to every string column of the frame passed to ``fit``.
    Categories unseen during ``fit`` and missing values are encoded according to
    ``handle_unknown``: ``"nan"`` leaves them missing, ``"mean"`` uses the overall
    target mean.
    """

    output_prefix = "target_"

    def __init__(
        self, columns: list[str] | None = None, handle_unknown: str = "nan"
    ) -> None:
        self.columns = columns
        self.handle_unknown = handle_unknown

    def fit(self, X: pd.DataFrame, y: Any) -> TargetEncoder:
        X = _validate_frame(X, self.columns or [])
        y = _validate_target(X, y)
        self.unknown_value_ = _unknown_value(self.handle_unknown, y)
        self.columns_: list[str] = (
            list(self.columns)
            if self.columns is not None
            else [col for col in X.columns if is_string_dtype(X[col].dtype)]
        )
        self.encodings_: dict[str, pd.Series] = {
            column: _target_means(y, X[column]) for column in self.columns_
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        X = _validate_frame(X, self.columns_)
        X_transformed = X.copy()
        for column, encoding in self.encodings_.items():
            X_transformed[f"{self.output_prefix}{column}"] = _map_encoding(
                X[column], encoding, self.unknown_value_
            )
        return X_transformed


class SetTypeTransformer(StatelessTransformer):
    """Cast the given columns to ``dtype``."""

    def __init__(self, columns: list[str], dtype: Any) -> None:
        self.columns = columns
        self.dtype = dtype

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _validate_frame(X, self.columns)
        X_transformed = X.copy()
        X_transformed[self.columns] = X[self.columns].astype(self.dtype)
        return X_transformed


class InteractionTargetEncoder(TransformerMixin, BaseEstimator):
    """Target-encode the interaction of two categorical columns.

    Adds ``{column1}_{column2}_interaction_target`` (mean target of the pair) and
    ``{column1}_{column2}_interaction_target_key`` (the pair as a categorical whose
    categories are those seen during ``fit``). A missing value takes part in the
    pair as the level ``"nan"``. Pairs unseen during ``fit`` get a missing key and
    are encoded according to ``handle_unknown`` (``"nan"`` or ``"mean"``).
    """

    def __init__(self, column1: str, column2: str, handle_unknown: str = "nan") -> None:
        self.column1 = column1
        self.column2 = column2
        self.handle_unknown = handle_unknown

    def fit(self, X: pd.DataFrame, y: Any) -> InteractionTargetEncoder:
        X = _validate_frame(X, [self.column1, self.column2])
        y = _validate_target(X, y)
        self.unknown_value_ = _unknown_value(self.handle_unknown, y)
        keys = _interaction_key(X[self.column1], X[self.column2])
        self.encodings_: pd.Series = _target_means(y, keys)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        X = _validate_frame(X, [self.column1, self.column2])
        keys = _interaction_key(X[self.column1], X[self.column2])
        output = f"{self.column1}_{self.column2}_interaction_target"

        X_transformed = X.copy()
        X_transformed[output] = _map_encoding(
            keys, self.encodings_, self.unknown_value_
        )
        X_transformed[f"{output}_key"] = _as_category(keys, self.encodings_.index)
        return X_transformed


class BucketTargetEncoder(TransformerMixin, BaseEstimator):
    """Target-encode numeric columns through equal-width buckets.

    Each column is split into 20 equal-width buckets over its range during ``fit``.
    ``transform`` adds ``{column}_bucket_target_key`` (the bucket interval as a
    categorical) and ``{column}_bucket_target`` (mean target of the bucket).
    Missing values, values outside the fitted range, and buckets that were empty
    during ``fit`` get a missing key where applicable and are encoded according to
    ``handle_unknown`` (``"nan"`` or ``"mean"``).
    """

    def __init__(self, columns: list[str], handle_unknown: str = "nan") -> None:
        self.columns = columns
        self.handle_unknown = handle_unknown

    def fit(self, X: pd.DataFrame, y: Any) -> BucketTargetEncoder:
        X = _validate_frame(X, self.columns)
        y = _validate_target(X, y)
        self.unknown_value_ = _unknown_value(self.handle_unknown, y)
        self.bins_: dict[str, np.ndarray] = {}
        self.encodings_: dict[str, pd.Series] = {}
        for column in self.columns:
            _, bin_edges = pd.cut(
                X[column], bins=N_BUCKETS, duplicates="drop", retbins=True
            )
            self.bins_[column] = bin_edges
            self.encodings_[column] = _target_means(
                y, _bucket_codes(X[column], bin_edges)
            )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        X = _validate_frame(X, self.columns)
        X_transformed = X.copy()
        for column in self.columns:
            bin_edges = self.bins_[column]
            X_transformed[f"{column}_bucket_target_key"] = pd.cut(
                X[column], bins=bin_edges, include_lowest=True
            )
            X_transformed[f"{column}_bucket_target"] = _map_encoding(
                _bucket_codes(X[column], bin_edges),
                self.encodings_[column],
                self.unknown_value_,
            )
        return X_transformed


class DropColumnsTransformer(StatelessTransformer):
    """Drop the given columns."""

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _validate_frame(X, self.columns)
        return X.drop(columns=self.columns)


class LogTransformer(StatelessTransformer):
    """Add ``{column}_log`` features holding ``log1p`` of numeric columns.

    Missing values and values outside the ``log1p`` domain (``<= -1``) yield NaN.
    """

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _validate_frame(X, self.columns)
        non_numeric = [col for col in self.columns if not is_numeric_dtype(X[col])]
        if non_numeric:
            raise TypeError(f"LogTransformer requires numeric columns: {non_numeric}.")

        X_transformed = X.copy()
        for col in self.columns:
            X_transformed[f"{col}_log"] = np.log1p(X[col].where(X[col] > -1))
        return X_transformed
