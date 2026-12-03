from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline

from ml_utils.pipelines.sklearn import (
    BucketTargetEncoder,
    BudgetDaysTargetEncoder,
    CleanStringTransformer,
    ColumnListTypeFeatureGenerator,
    DateTimeTargetEncoderCustom,
    DaysTargetEncoder,
    DropColumnsTransformer,
    InteractionTargetEncoder,
    InteractionTargetEncoderCustom,
    ListStringTargetEncoder,
    LogTransformer,
    SegmentSizeReplacer,
    SetTypeTransformer,
    TargetEncoder,
)

FITTED_TRANSFORMERS = [
    ColumnListTypeFeatureGenerator(id_col="products"),
    TargetEncoder(columns=["city"]),
    InteractionTargetEncoder("city", "channel"),
    BucketTargetEncoder(columns=["amount"]),
    InteractionTargetEncoderCustom("format", "city", "ref_id"),
    DateTimeTargetEncoderCustom("seen_at", "format"),
    DaysTargetEncoder("start", "end", "duration"),
    BudgetDaysTargetEncoder("budget", "start", "end"),
    ListStringTargetEncoder(columns=["city"]),
]


def make_frame() -> tuple[pd.DataFrame, pd.Series]:
    X = pd.DataFrame(
        {
            "city": ["hanoi", "hcm", "hanoi", "hcm", "danang", None],
            "channel": ["app", "app", "web", "web", "app", "web"],
            "amount": [0.0, 10.0, 20.0, 30.0, 40.0, 100.0],
        },
        index=[10, 11, 12, 13, 14, 15],
    )
    y = pd.Series([1, 0, 1, 1, 0, 1], index=X.index)
    return X, y


@pytest.mark.parametrize(
    "transformer", FITTED_TRANSFORMERS, ids=lambda t: type(t).__name__
)
def test_transform_before_fit_raises_and_estimators_clone(transformer: object) -> None:
    cloned = clone(transformer)
    assert cloned.get_params() == transformer.get_params()
    with pytest.raises(NotFittedError):
        cloned.transform(pd.DataFrame({"a": [1]}))


def test_column_list_feature_generator_handles_missing_lists() -> None:
    X = pd.DataFrame(
        {"products": [["loan", "savings"], ["savings"], None, ["card", "loan", "fx"]]}
    )
    snapshot = X.copy()

    generator = ColumnListTypeFeatureGenerator(id_col="products", top_n=2)
    out = generator.fit_transform(X)

    assert generator.top_ids_ == ["loan", "savings"]
    assert out["products_loan"].tolist() == [1, 0, 0, 1]
    assert out["products_savings"].tolist() == [1, 1, 0, 0]
    assert out["products_other"].tolist() == [0, 0, 0, 2]
    pd.testing.assert_frame_equal(X, snapshot)

    unseen = generator.transform(pd.DataFrame({"products": [["gold"], np.nan]}))
    assert unseen["products_other"].tolist() == [1, 0]

    with pytest.raises(ValueError, match="top_n"):
        ColumnListTypeFeatureGenerator(id_col="products", top_n=0).fit(X)
    with pytest.raises(ValueError, match="not found"):
        generator.transform(pd.DataFrame({"other": [1]}))
    with pytest.raises(TypeError, match="DataFrame"):
        generator.fit(X["products"].tolist())


def test_target_encoder_unseen_categories_and_missing_values() -> None:
    X, y = make_frame()
    snapshot = X.copy()

    encoder = TargetEncoder().fit(X, y)
    assert encoder.columns is None
    assert encoder.columns_ == ["city", "channel"]

    out = encoder.transform(X)
    assert out["target_city"].tolist()[:5] == [1.0, 0.5, 1.0, 0.5, 0.0]
    assert np.isnan(out["target_city"].iloc[5])
    pd.testing.assert_frame_equal(X, snapshot)

    X_new = pd.DataFrame(
        {"city": ["hue", None, "hanoi"], "channel": ["sms", "app", "x"]}
    )
    assert encoder.transform(X_new)["target_city"].isna().tolist() == [
        True,
        True,
        False,
    ]

    mean_encoder = TargetEncoder(columns=["city"], handle_unknown="mean").fit(X, y)
    encoded = mean_encoder.transform(X_new)
    assert encoded["target_city"].tolist() == pytest.approx([4 / 6, 4 / 6, 1.0])
    assert "target_channel" not in encoded.columns

    with pytest.raises(ValueError, match="handle_unknown"):
        TargetEncoder(handle_unknown="ignore").fit(X, y)
    with pytest.raises(ValueError, match="not found"):
        TargetEncoder(columns=["nope"]).fit(X, y)
    with pytest.raises(ValueError, match="y is required"):
        TargetEncoder().fit(X, None)
    with pytest.raises(ValueError, match="rows"):
        TargetEncoder().fit(X, [1, 0])


def test_target_encoder_aligns_target_by_position() -> None:
    X, y = make_frame()
    by_position = TargetEncoder(columns=["city"]).fit(X, y.to_numpy())
    reindexed = TargetEncoder(columns=["city"]).fit(X, y.reset_index(drop=True))
    expected = TargetEncoder(columns=["city"]).fit(X, y)

    pd.testing.assert_series_equal(
        by_position.encodings_["city"], expected.encodings_["city"]
    )
    pd.testing.assert_series_equal(
        reindexed.encodings_["city"], expected.encodings_["city"]
    )


def test_interaction_target_encoder_keeps_fitted_categories() -> None:
    X, y = make_frame()
    encoder = InteractionTargetEncoder("city", "channel").fit(X, y)
    out = encoder.transform(X)

    assert out["city_channel_interaction_target"].tolist() == [1, 0, 1, 1, 0, 1]
    key = out["city_channel_interaction_target_key"]
    assert key.tolist()[0] == "hanoi_app"
    assert key.tolist()[5] == "nan_web"

    X_new = pd.DataFrame({"city": ["hanoi", "hue"], "channel": ["app", "app"]})
    new = encoder.transform(X_new)
    assert new["city_channel_interaction_target"].isna().tolist() == [False, True]
    new_key = new["city_channel_interaction_target_key"]
    assert new_key.isna().tolist() == [False, True]
    assert new_key.cat.categories.equals(key.cat.categories)


def test_bucket_target_encoder_bins_consistently() -> None:
    X, y = make_frame()
    encoder = BucketTargetEncoder(columns=["amount"]).fit(X, y)
    out = encoder.transform(X)

    # Every training row (including the column minimum) is alone in its bucket.
    assert out["amount_bucket_target"].tolist() == y.astype(float).tolist()
    assert out["amount_bucket_target_key"].notna().all()

    X_new = pd.DataFrame({"amount": [0.0, 1.0, 55.0, 500.0, np.nan]})
    new = encoder.transform(X_new)
    assert new["amount_bucket_target"].tolist()[:2] == [1.0, 1.0]
    # An empty bucket, an out-of-range value, and a missing value are unknown.
    assert new["amount_bucket_target"].isna().tolist() == [
        False,
        False,
        True,
        True,
        True,
    ]
    assert new["amount_bucket_target_key"].isna().tolist()[3:] == [True, True]
    assert new["amount_bucket_target_key"].cat.categories.equals(
        out["amount_bucket_target_key"].cat.categories
    )

    mean_encoder = BucketTargetEncoder(["amount"], handle_unknown="mean").fit(X, y)
    assert mean_encoder.transform(X_new)["amount_bucket_target"].tolist()[
        2:
    ] == pytest.approx([4 / 6] * 3)


def test_stateless_transformers_do_not_require_fit_or_mutate_input() -> None:
    X = pd.DataFrame(
        {"amount": [0.0, 1.0, -5.0, np.nan], "count": [1, 2, 3, 4], "id": list("abcd")}
    )
    snapshot = X.copy()

    typed = SetTypeTransformer(columns=["count"], dtype="float64").transform(X)
    assert typed["count"].dtype == np.float64

    dropped = DropColumnsTransformer(columns=["id"]).transform(X)
    assert dropped.columns.tolist() == ["amount", "count"]

    logged = LogTransformer(columns=["amount", "count"]).transform(X)
    assert logged["amount_log"].tolist()[:2] == pytest.approx([0.0, np.log(2.0)])
    assert logged["amount_log"].isna().tolist() == [False, False, True, True]
    assert logged["count_log"].tolist() == pytest.approx(np.log1p([1, 2, 3, 4]))

    pd.testing.assert_frame_equal(X, snapshot)

    with pytest.raises(TypeError, match="numeric"):
        LogTransformer(columns=["id"]).transform(X)
    with pytest.raises(ValueError, match="not found"):
        DropColumnsTransformer(columns=["nope"]).transform(X)


def test_base_transformers_compose_in_a_pipeline() -> None:
    X, y = make_frame()
    pipeline = Pipeline(
        [
            ("log", LogTransformer(columns=["amount"])),
            ("bucket", BucketTargetEncoder(columns=["amount"])),
            ("target", TargetEncoder(columns=["city"], handle_unknown="mean")),
            ("drop", DropColumnsTransformer(columns=["channel"])),
        ]
    )

    fitted = pipeline.fit_transform(X, y)
    transformed = pipeline.transform(X)

    pd.testing.assert_frame_equal(fitted, transformed)
    assert transformed.columns.tolist() == [
        "city",
        "amount",
        "amount_log",
        "amount_bucket_target_key",
        "amount_bucket_target",
        "target_city",
    ]


def make_ad_frame() -> tuple[pd.DataFrame, pd.Series]:
    X = pd.DataFrame(
        {
            "format": ["banner", "banner", "icon", "icon", "popup", "banner"],
            "ref_id": ["Home|Pay", "Pay", "Home", None, "Home", "Other"],
            "city": ["hn", "hn", "hn", "hcm", "hcm", None],
        }
    )
    y = pd.Series([1, 0, 1, 0, 1, 1])
    return X, y


def test_interaction_custom_encoder_with_rules() -> None:
    X, y = make_ad_frame()
    rules = {
        "banner": [(("Home", "Pay"), "banner_home_pay"), (("Pay",), "banner_pay")],
        "icon": [(("Home",), "icon_home"), ((), "icon_other")],
    }
    encoder = InteractionTargetEncoderCustom(
        "format", "city", "ref_id", rules=rules, default_group="other"
    )
    out = encoder.fit_transform(X, y)

    assert out["city_format_ref_value"].tolist() == [
        "banner_home_pay_hn",
        "banner_pay_hn",
        "icon_home_hn",
        "icon_other_hcm",
        "other_hcm",
        "other_nan",
    ]
    assert out["city_format_ref_interaction_target"].tolist() == [1, 0, 1, 0, 1, 1]

    X_new = pd.DataFrame({"format": ["icon"], "ref_id": ["Home"], "city": ["hue"]})
    new = encoder.transform(X_new)
    assert new["city_format_ref_interaction_target"].isna().all()
    assert new["city_format_ref_value"].isna().all()


def test_interaction_custom_encoder_with_function_and_default() -> None:
    X, y = make_ad_frame()

    def interaction_fn(ref_id: object, format_value: object) -> str:
        return f"{format_value}:{'home' if 'Home' in str(ref_id) else 'rest'}"

    by_fn = InteractionTargetEncoderCustom(
        "format", "city", "ref_id", interaction_fn=interaction_fn, handle_unknown="mean"
    ).fit(X, y)
    out = by_fn.transform(X)
    assert out["city_format_ref_value"].tolist()[:3] == [
        "banner:home_hn",
        "banner:rest_hn",
        "icon:home_hn",
    ]
    X_new = pd.DataFrame({"format": ["tv"], "ref_id": ["x"], "city": ["hn"]})
    assert by_fn.transform(X_new)["city_format_ref_interaction_target"].tolist() == [
        pytest.approx(4 / 6)
    ]

    default = InteractionTargetEncoderCustom("format", "city", "ref_id").fit(X, y)
    assert default.transform(X)["city_format_ref_value"].tolist()[:2] == [
        "banner_hn",
        "banner_hn",
    ]
    assert default.encodings_["banner_hn"] == 0.5

    with pytest.raises(ValueError, match="either interaction_fn or rules"):
        InteractionTargetEncoderCustom(
            "format", "city", "ref_id", interaction_fn=interaction_fn, rules={}
        ).fit(X, y)


def test_datetime_target_encoder_uses_configured_timezone() -> None:
    X = pd.DataFrame(
        {
            # 2024-01-01 is a Monday.
            "seen_at": pd.to_datetime(
                [
                    "2024-01-01 08:00",
                    "2024-01-01 09:00",
                    "2024-01-02 08:00",
                    "2024-01-08 08:00",
                ]
            ),
            "format": ["banner", "icon", "banner", "banner"],
        }
    )
    y = pd.Series([1, 0, 0, 0])
    snapshot = X.copy()

    encoder = DateTimeTargetEncoderCustom("seen_at", "format").fit(X, y)
    out = encoder.transform(X)

    assert str(out["seen_at"].dt.tz) == "Asia/Ho_Chi_Minh"
    assert out["DOW"].tolist() == [0, 0, 1, 0]
    assert out["DOM"].tolist() == [1, 1, 2, 8]
    assert out["format_DOW_target"].tolist() == [0.5, 0.0, 0.0, 0.5]
    assert out["format_DOM_target"].tolist() == [1.0, 0.0, 0.0, 0.0]
    pd.testing.assert_frame_equal(X, snapshot)

    # 18:00 UTC on Sunday is already Monday 01:00 in Ho Chi Minh City.
    aware = pd.DataFrame(
        {
            "seen_at": [datetime(2023, 12, 31, 18, 0, tzinfo=timezone.utc), pd.NaT],
            "format": ["banner", "banner"],
        }
    )
    new = encoder.transform(aware)
    assert new["DOW"].tolist()[0] == 0
    assert new["format_DOW_target"].tolist()[0] == 0.5
    assert np.isnan(new["format_DOW_target"].tolist()[1])

    utc_encoder = DateTimeTargetEncoderCustom("seen_at", "format", timezone="UTC")
    assert utc_encoder.fit(X, y).transform(aware)["DOW"].tolist()[0] == 6

    unseen = pd.DataFrame(
        {"seen_at": pd.to_datetime(["2024-01-03"]), "format": ["banner"]}
    )
    assert encoder.transform(unseen)["format_DOW_target"].isna().all()
    mean_encoder = DateTimeTargetEncoderCustom(
        "seen_at", "format", handle_unknown="mean"
    ).fit(X, y)
    assert mean_encoder.transform(unseen)["format_DOW_target"].tolist() == [0.25]


def test_segment_size_replacer_and_clean_string() -> None:
    X = pd.DataFrame(
        {
            "size": [100.0, 200.0, np.nan, 400.0],
            "segment": ["MASS", "VIP", "VIP", None],
            "name": ["promo_2024_", "sale12", None, "plain"],
        }
    )
    snapshot = X.copy()

    replaced = SegmentSizeReplacer("size", "segment", new_value=-1).transform(X)
    assert replaced["size"].tolist() == [-1.0, 200.0, -1.0, 400.0]

    nullable_X = pd.DataFrame(
        {
            "size": [100.0, 200.0, np.nan, 400.0],
            "segment": pd.Series(["MASS", "VIP", "VIP", pd.NA], dtype="string"),
        }
    )
    replaced_nullable = SegmentSizeReplacer("size", "segment", new_value=-1).transform(
        nullable_X
    )
    assert replaced_nullable["size"].tolist() == [-1.0, 200.0, -1.0, 400.0]

    cleaned = CleanStringTransformer(columns=["name"]).transform(X)
    assert cleaned["name"].tolist()[:2] == ["promo", "sale"]
    assert pd.isna(cleaned["name"].iloc[2])
    assert cleaned["name"].iloc[3] == "plain"
    assert CleanStringTransformer.clean_string("a1_b22__") == "a_b"

    pd.testing.assert_frame_equal(X, snapshot)


def make_campaign_frame() -> tuple[pd.DataFrame, pd.Series]:
    X = pd.DataFrame(
        {
            "start": ["2024-01-01", "2024-01-01", "2024-01-01", "2024-01-01"],
            "end": ["2024-01-01", "2024-01-11", "2024-01-21", "2024-02-10"],
            "budget": [100.0, 110.0, 210.0, 410.0],
        }
    )
    y = pd.Series([0, 1, 1, 0])
    return X, y


def test_days_target_encoder_bins_day_spans() -> None:
    X, y = make_campaign_frame()
    snapshot = X.copy()
    encoder = DaysTargetEncoder("start", "end", "duration").fit(X, y)
    out = encoder.transform(X)

    # Spans of 0, 10, 20 and 40 days fall in separate buckets.
    assert out["duration"].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert str(out["start"].dt.tz) == "Asia/Ho_Chi_Minh"
    pd.testing.assert_frame_equal(X, snapshot)

    X_new = pd.DataFrame(
        {
            "start": pd.to_datetime(["2024-03-01", "2024-03-01", None]).tz_localize(
                "UTC"
            ),
            "end": ["2024-03-01", "2024-06-01", "2024-03-05"],
        }
    )
    new = encoder.transform(X_new)
    # A naive end date is local time, hours before the same-day UTC start.
    assert new["duration"].isna().tolist() == [True, True, True]

    mean_encoder = DaysTargetEncoder(
        "start", "end", "duration", handle_unknown="mean"
    ).fit(X, y)
    assert mean_encoder.transform(X_new)["duration"].tolist() == [0.5, 0.5, 0.5]


def test_budget_days_target_encoder_rate_and_bins() -> None:
    X, y = make_campaign_frame()
    encoder = BudgetDaysTargetEncoder("budget", "start", "end").fit(X, y)
    out = encoder.transform(X)

    assert out["budget_num_days_rate"].tolist() == pytest.approx(
        [100.0, 10.0, 10.0, 10.0]
    )
    assert out["budget_num_days_rate_bin"].tolist() == pytest.approx(
        [0.0, 2 / 3, 2 / 3, 2 / 3]
    )

    X_new = pd.DataFrame(
        {
            "start": ["2024-01-02", "2024-01-01", None],
            "end": ["2024-01-01", "2024-01-01", "2024-01-05"],
            "budget": [50.0, 5000.0, 10.0],
        }
    )
    new = encoder.transform(X_new)
    # A zero-length denominator and a missing date give a missing rate, which is
    # bucketed as 0 (outside the fitted range); 5000 is above the fitted range.
    assert new["budget_num_days_rate"].isna().tolist() == [True, False, True]
    assert new["budget_num_days_rate_bin"].isna().tolist() == [True, True, True]


def test_list_string_target_encoder_prefix() -> None:
    X, y = make_frame()
    encoder = ListStringTargetEncoder(columns=["city"], handle_unknown="mean")
    out = encoder.fit_transform(X, y)

    assert out["targeting_city"].tolist() == pytest.approx(
        [1.0, 0.5, 1.0, 0.5, 0.0, 4 / 6]
    )
    assert "target_city" not in out.columns
    assert clone(encoder).get_params() == {
        "columns": ["city"],
        "handle_unknown": "mean",
    }


def test_forecast_transformers_compose_in_a_pipeline() -> None:
    X, y = make_campaign_frame()
    X["name"] = ["camp_1", "camp_2", "camp_1", "other9"]
    pipeline = Pipeline(
        [
            ("clean", CleanStringTransformer(columns=["name"])),
            ("days", DaysTargetEncoder("start", "end", "duration")),
            ("budget", BudgetDaysTargetEncoder("budget", "start", "end")),
            ("name", ListStringTargetEncoder(columns=["name"])),
        ]
    )

    out = pipeline.fit(X, y).transform(X)

    assert out["name"].tolist() == ["camp", "camp", "camp", "other"]
    assert out["targeting_name"].tolist() == pytest.approx([2 / 3, 2 / 3, 2 / 3, 0.0])
    assert {"duration", "budget_num_days_rate_bin"} <= set(out.columns)
