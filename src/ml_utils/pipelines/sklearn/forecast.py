from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ml_utils.pipelines.sklearn.base import (
    N_BUCKETS,
    StatelessTransformer,
    TargetEncoder,
    _as_category,
    _as_level,
    _bucket_codes,
    _map_encoding,
    _target_means,
    _unknown_value,
    _validate_frame,
    _validate_target,
)

DEFAULT_TIMEZONE = "Asia/Ho_Chi_Minh"
MASS_SEGMENT = "MASS"

InteractionFn = Callable[[Any, Any], str]
InteractionRules = Mapping[str, Sequence[tuple[Sequence[str], str]]]


def _match_rule(
    ref_id: Any, format_value: Any, rules: InteractionRules, default_group: str
) -> str:
    """Return the label of the first rule whose substrings all occur in ``ref_id``."""
    text = "" if pd.isna(ref_id) else str(ref_id)
    for substrings, label in rules.get(format_value, ()):
        if all(substring in text for substring in substrings):
            return label
    return default_group


def _to_timezone(values: pd.Series, timezone: str) -> pd.Series:
    """Parse datetimes into ``timezone``; naive values are taken as local to it."""
    datetimes = pd.to_datetime(values)
    tz = ZoneInfo(timezone)
    if datetimes.dt.tz is None:
        return datetimes.dt.tz_localize(tz)
    return datetimes.dt.tz_convert(tz)


def _localize_dates(
    X: pd.DataFrame, columns: Sequence[str], timezone: str
) -> pd.DataFrame:
    """Return a copy of ``X`` whose date ``columns`` are datetimes in ``timezone``."""
    X_transformed = X.copy()
    for column in columns:
        X_transformed[column] = _to_timezone(X[column], timezone)
    return X_transformed


def _map_pair_encoding(
    first: pd.Series, second: pd.Series, encoding: pd.Series, unknown_value: float
) -> pd.Series:
    """Map ``(first, second)`` pairs to target means of a two-level encoding."""
    keys = pd.MultiIndex.from_arrays([first, second])
    encoded = encoding.reindex(keys).to_numpy(dtype=float)
    return pd.Series(encoded, index=first.index).fillna(unknown_value)


class InteractionTargetEncoderCustom(TransformerMixin, BaseEstimator):
    """Target-encode a group derived from two columns crossed with a third.

    Every row is assigned a group from its ``format`` and ``ref_id`` values:

    - ``interaction_fn(ref_id_value, format_value)`` when ``interaction_fn`` is given;
    - otherwise the first matching rule of ``rules[format_value]``, where a rule is a
      ``(substrings, group)`` pair that matches when every substring occurs in the
      ``ref_id`` value (an empty ``substrings`` always matches), falling back to
      ``default_group``;
    - the ``format`` value itself when neither is given.

    The group is joined with ``column1`` into the interaction key. ``transform``
    adds ``{column1}_format_ref_interaction_target`` (mean target of the key) and
    ``{column1}_format_ref_value`` (the key as a categorical whose categories are
    those seen during ``fit``). A missing ``ref_id`` matches no substring and a
    missing ``column1`` value takes part in the key as the level ``"nan"``. Keys
    unseen during ``fit`` are missing in the categorical and are encoded according
    to ``handle_unknown`` (``"nan"`` or ``"mean"``).
    """

    def __init__(
        self,
        format: str,
        column1: str,
        ref_id: str,
        interaction_fn: InteractionFn | None = None,
        rules: InteractionRules | None = None,
        default_group: str = "other_format",
        handle_unknown: str = "nan",
    ) -> None:
        self.format = format
        self.column1 = column1
        self.ref_id = ref_id
        self.interaction_fn = interaction_fn
        self.rules = rules
        self.default_group = default_group
        self.handle_unknown = handle_unknown

    def _interaction_keys(self, X: pd.DataFrame) -> pd.Series:
        formats, ref_ids = X[self.format], X[self.ref_id]
        if self.interaction_fn is not None:
            groups = [
                self.interaction_fn(ref_id, format_value)
                for ref_id, format_value in zip(ref_ids, formats, strict=True)
            ]
        elif self.rules is not None:
            groups = [
                _match_rule(ref_id, format_value, self.rules, self.default_group)
                for ref_id, format_value in zip(ref_ids, formats, strict=True)
            ]
        else:
            groups = _as_level(formats).tolist()
        group_levels = _as_level(pd.Series(groups, index=X.index, dtype=object))
        return group_levels + "_" + _as_level(X[self.column1])

    def fit(self, X: pd.DataFrame, y: Any) -> InteractionTargetEncoderCustom:
        if self.interaction_fn is not None and self.rules is not None:
            raise ValueError("Pass either interaction_fn or rules, not both.")
        X = _validate_frame(X, [self.format, self.column1, self.ref_id])
        y = _validate_target(X, y)
        self.unknown_value_ = _unknown_value(self.handle_unknown, y)
        self.encodings_: pd.Series = _target_means(y, self._interaction_keys(X))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        X = _validate_frame(X, [self.format, self.column1, self.ref_id])
        keys = self._interaction_keys(X)

        X_transformed = X.copy()
        X_transformed[f"{self.column1}_format_ref_interaction_target"] = _map_encoding(
            keys, self.encodings_, self.unknown_value_
        )
        X_transformed[f"{self.column1}_format_ref_value"] = _as_category(
            keys, self.encodings_.index
        )
        return X_transformed


class DateTimeTargetEncoderCustom(TransformerMixin, BaseEstimator):
    """Target-encode day-of-week and day-of-month crossed with a format column.

    The datetime column is converted to ``timezone`` (naive values are taken as
    local to it). ``transform`` returns it in that timezone and adds ``DOW``,
    ``DOM``, ``format_DOW_target``, and ``format_DOM_target``. Pairs unseen during
    ``fit`` and missing values are encoded according to ``handle_unknown``
    (``"nan"`` or ``"mean"``).
    """

    def __init__(
        self,
        datetime_column: str,
        format_column: str,
        timezone: str = DEFAULT_TIMEZONE,
        handle_unknown: str = "nan",
    ) -> None:
        self.datetime_column = datetime_column
        self.format_column = format_column
        self.timezone = timezone
        self.handle_unknown = handle_unknown

    def _with_calendar(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _validate_frame(X, [self.datetime_column, self.format_column])
        X_transformed = _localize_dates(X, [self.datetime_column], self.timezone)
        local = X_transformed[self.datetime_column]
        X_transformed["DOW"] = local.dt.day_of_week
        X_transformed["DOM"] = local.dt.day
        return X_transformed

    def fit(self, X: pd.DataFrame, y: Any) -> DateTimeTargetEncoderCustom:
        frame = self._with_calendar(X)
        y = _validate_target(frame, y)
        self.unknown_value_ = _unknown_value(self.handle_unknown, y)
        formats = frame[self.format_column]
        self.encodings_dow_: pd.Series = _target_means(y, [frame["DOW"], formats])
        self.encodings_dom_: pd.Series = _target_means(y, [frame["DOM"], formats])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        X_transformed = self._with_calendar(X)
        formats = X_transformed[self.format_column]
        X_transformed["format_DOW_target"] = _map_pair_encoding(
            X_transformed["DOW"], formats, self.encodings_dow_, self.unknown_value_
        )
        X_transformed["format_DOM_target"] = _map_pair_encoding(
            X_transformed["DOM"], formats, self.encodings_dom_, self.unknown_value_
        )
        return X_transformed


class SegmentSizeReplacer(StatelessTransformer):
    """Replace the segment size of ``"MASS"`` segments and missing sizes.

    ``segment_size`` and ``segment_name`` are column names. Rows whose segment name
    is ``"MASS"`` or whose segment size is missing get ``new_value`` as size.
    """

    def __init__(self, segment_size: str, segment_name: str, new_value: Any) -> None:
        self.segment_size = segment_size
        self.segment_name = segment_name
        self.new_value = new_value

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _validate_frame(X, [self.segment_size, self.segment_name])
        sizes = X[self.segment_size]
        is_mass = X[self.segment_name].eq(MASS_SEGMENT).fillna(False).astype(bool)
        replace = is_mass | sizes.isna()
        X_transformed = X.copy()
        X_transformed[self.segment_size] = sizes.where(~replace, self.new_value)
        return X_transformed


class DaysTargetEncoder(TransformerMixin, BaseEstimator):
    """Target-encode the number of days between two date columns.

    The day count is split into 20 equal-width buckets during ``fit`` and
    ``new_column`` receives the mean target of each row's bucket. Both date columns
    are returned as datetimes in ``timezone`` (naive values are taken as local to
    it). Missing dates, day counts outside the fitted range, and buckets that were
    empty during ``fit`` are encoded according to ``handle_unknown`` (``"nan"`` or
    ``"mean"``).
    """

    def __init__(
        self,
        start_date_column: str,
        end_date_column: str,
        new_column: str,
        timezone: str = DEFAULT_TIMEZONE,
        handle_unknown: str = "nan",
    ) -> None:
        self.start_date_column = start_date_column
        self.end_date_column = end_date_column
        self.new_column = new_column
        self.timezone = timezone
        self.handle_unknown = handle_unknown

    def _with_days(self, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        date_columns = [self.start_date_column, self.end_date_column]
        X = _validate_frame(X, date_columns)
        X_transformed = _localize_dates(X, date_columns, self.timezone)
        days = (
            X_transformed[self.end_date_column] - X_transformed[self.start_date_column]
        ).dt.days
        return X_transformed, days

    def fit(self, X: pd.DataFrame, y: Any) -> DaysTargetEncoder:
        _, days = self._with_days(X)
        y = _validate_target(X, y)
        self.unknown_value_ = _unknown_value(self.handle_unknown, y)
        _, self.day_bins_ = pd.cut(days, bins=N_BUCKETS, labels=False, retbins=True)
        self.encodings_: pd.Series = _target_means(
            y, _bucket_codes(days, self.day_bins_)
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        X_transformed, days = self._with_days(X)
        X_transformed[self.new_column] = _map_encoding(
            _bucket_codes(days, self.day_bins_), self.encodings_, self.unknown_value_
        )
        return X_transformed


class BudgetDaysTargetEncoder(TransformerMixin, BaseEstimator):
    """Target-encode the daily budget rate of a date range.

    The rate is ``budget / (days between the dates + 1)``. ``transform`` adds
    ``{budget}_num_days_rate`` (the rate; missing when it cannot be computed) and
    ``{budget}_num_days_rate_bin`` (mean target of the rate's bucket, out of 20
    equal-width buckets learned during ``fit``, with a missing rate bucketed as 0).
    Both date columns are returned as datetimes in ``timezone`` (naive values are
    taken as local to it). Rates outside the fitted range and buckets that were
    empty during ``fit`` are encoded according to ``handle_unknown`` (``"nan"`` or
    ``"mean"``).
    """

    def __init__(
        self,
        budget: str,
        start_date_column: str,
        end_date_column: str,
        timezone: str = DEFAULT_TIMEZONE,
        handle_unknown: str = "nan",
    ) -> None:
        self.budget = budget
        self.start_date_column = start_date_column
        self.end_date_column = end_date_column
        self.timezone = timezone
        self.handle_unknown = handle_unknown

    def _with_rate(self, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        date_columns = [self.start_date_column, self.end_date_column]
        X = _validate_frame(X, [self.budget, *date_columns])
        X_transformed = _localize_dates(X, date_columns, self.timezone)
        days = (
            X_transformed[self.end_date_column] - X_transformed[self.start_date_column]
        ).dt.days
        rate = (X[self.budget] / (days + 1)).replace([np.inf, -np.inf], np.nan)
        return X_transformed, rate

    def fit(self, X: pd.DataFrame, y: Any) -> BudgetDaysTargetEncoder:
        _, rate = self._with_rate(X)
        y = _validate_target(X, y)
        self.unknown_value_ = _unknown_value(self.handle_unknown, y)
        rate = rate.fillna(0)
        _, self.rate_bins_ = pd.cut(rate, bins=N_BUCKETS, labels=False, retbins=True)
        self.encodings_: pd.Series = _target_means(
            y, _bucket_codes(rate, self.rate_bins_)
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        X_transformed, rate = self._with_rate(X)
        X_transformed[f"{self.budget}_num_days_rate"] = rate
        X_transformed[f"{self.budget}_num_days_rate_bin"] = _map_encoding(
            _bucket_codes(rate.fillna(0), self.rate_bins_),
            self.encodings_,
            self.unknown_value_,
        )
        return X_transformed


class ListStringTargetEncoder(TargetEncoder):
    """Add ``targeting_{column}`` features holding the mean target of each category.

    Categories unseen during ``fit`` and missing values are encoded according to
    ``handle_unknown`` (``"nan"`` or ``"mean"``).
    """

    output_prefix = "targeting_"

    def __init__(self, columns: list[str], handle_unknown: str = "nan") -> None:
        super().__init__(columns=columns, handle_unknown=handle_unknown)


class CleanStringTransformer(StatelessTransformer):
    """Strip digits and trailing underscores from string columns.

    Missing values are left untouched.
    """

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns

    @staticmethod
    def clean_string(s: str) -> str:
        """Remove digits, then trailing underscores, from ``s``."""
        return re.sub(r"_+$", "", re.sub(r"\d+", "", s))

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _validate_frame(X, self.columns)
        X_transformed = X.copy()
        for column in self.columns:
            X_transformed[column] = X[column].map(self.clean_string, na_action="ignore")
        return X_transformed
