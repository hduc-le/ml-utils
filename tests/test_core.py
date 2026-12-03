from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from ml_utils.core import logger_func, train_test_split_out_of_time


def test_logger_func_indents_nested_distinct_functions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    @logger_func()
    def inner(x: int) -> int:
        return x + 1

    @logger_func()
    def outer(x: int) -> int:
        return inner(x) * 2

    with caplog.at_level(logging.INFO, logger="ml_utils.core.logging"):
        assert outer(3) == 8

    messages = [record.getMessage() for record in caplog.records]
    assert messages[0].startswith("[outer] start")
    assert messages[1].startswith(" [inner] start")
    assert messages[2].startswith(" [inner] end")
    assert messages[3].startswith("[outer] end")


def test_logger_func_resets_depth_after_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    @logger_func()
    def failing() -> None:
        raise RuntimeError("boom")

    @logger_func()
    def healthy() -> str:
        return "ok"

    with caplog.at_level(logging.INFO, logger="ml_utils.core.logging"):
        with pytest.raises(RuntimeError, match="boom"):
            failing()
        assert healthy() == "ok"

    healthy_start = [
        record.getMessage()
        for record in caplog.records
        if "[healthy] start" in record.getMessage()
    ]
    assert healthy_start[0].startswith("[healthy] start")


def test_logger_func_is_thread_safe() -> None:
    @logger_func()
    def work(val: int) -> int:
        return val * val

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(work, range(20)))
    assert results == [i * i for i in range(20)]


def test_train_test_split_out_of_time_chronological() -> None:
    df = pd.DataFrame(
        {
            "dt": pd.to_datetime(
                [
                    "2024-01-03",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-04",
                    "2024-01-05",
                ]
            ),
            "val": [3, 1, 2, 4, 5],
        }
    )
    train_df, test_df = train_test_split_out_of_time(df, "dt", train_fraction=0.6)
    assert len(train_df) == 3
    assert len(test_df) == 2
    assert train_df["dt"].max() < test_df["dt"].min()


def test_train_test_split_out_of_time_validation_errors() -> None:
    df = pd.DataFrame({"dt": ["2024-01-01", "2024-01-02"], "val": [1, 2]})

    with pytest.raises(KeyError):
        train_test_split_out_of_time(df, "missing_col")
    with pytest.raises(ValueError, match="train_fraction"):
        train_test_split_out_of_time(df, "dt", train_fraction=1.0)
    with pytest.raises(ValueError, match="empty"):
        train_test_split_out_of_time(df.iloc[0:0], "dt")
    with pytest.raises(ValueError, match="at least 2 distinct"):
        train_test_split_out_of_time(
            pd.DataFrame({"dt": ["2024-01-01", "2024-01-01"], "val": [1, 2]}),
            "dt",
        )
    with pytest.raises(ValueError, match="null values"):
        train_test_split_out_of_time(
            pd.DataFrame({"dt": ["2024-01-01", None, "2024-01-02"], "val": [1, 2, 3]}),
            "dt",
        )


def test_train_test_split_out_of_time_non_empty_train_on_skewed_and_two_rows() -> None:
    two_rows = pd.DataFrame({"dt": ["2024-01-01", "2024-01-02"], "val": [1, 2]})
    train_df, test_df = train_test_split_out_of_time(two_rows, "dt", train_fraction=0.5)
    assert len(train_df) == 1
    assert len(test_df) == 1

    skewed = pd.DataFrame(
        {"dt": ["2024-01-01"] * 9 + ["2024-01-02"], "val": list(range(10))}
    )
    train_s, test_s = train_test_split_out_of_time(skewed, "dt", train_fraction=0.8)
    assert len(train_s) == 9
    assert len(test_s) == 1
    assert train_s["dt"].max() < test_s["dt"].min()
