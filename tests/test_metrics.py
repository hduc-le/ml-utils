from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from ml_utils.gcp.spark import load_bq_data_by_spark
from ml_utils.metrics import (
    assign_tag,
    compute_expected_calibration_error,
    compute_metrics,
    get_pr_rc_by_tag,
    plot_calibration_curve_with_count,
    plot_roc_curve,
    ranking_spark,
)


def test_ece_includes_zero_and_one_probabilities() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0.0, 0.0, 1.0, 1.0])
    assert compute_expected_calibration_error(y_true, y_pred) == pytest.approx(0.0)

    with pytest.raises(ValueError, match="non-empty"):
        compute_expected_calibration_error([], [])
    with pytest.raises(ValueError, match="NaN"):
        compute_expected_calibration_error([0, 1], [0.2, float("nan")])
    with pytest.raises(ValueError, match="within"):
        compute_expected_calibration_error([0, 1], [-0.1, 1.2])


def test_compute_metrics_prefix_handling() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0.1, 0.2, 0.8, 0.9])

    no_prefix = compute_metrics(y_true, y_pred)
    assert set(no_prefix.keys()) == {"auc", "log_loss", "auc_pr", "ece"}
    assert no_prefix["auc"] == pytest.approx(1.0)

    with_prefix = compute_metrics(y_true, y_pred, prefix="val")
    assert set(with_prefix.keys()) == {
        "val_auc",
        "val_log_loss",
        "val_auc_pr",
        "val_ece",
    }


def test_plotting_helpers_bin_alignment() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_pred = np.array([0.05, 0.1, 0.15, 0.85, 0.9, 0.95])

    roc_fig = plot_roc_curve([0.0, 0.5, 1.0], [0.0, 0.8, 1.0], auc_score=0.85)
    assert len(roc_fig.data) == 2

    cal_fig = plot_calibration_curve_with_count(y_true, y_pred, n_bin=5)
    scatter_trace = cal_fig.data[0]
    bar_trace = cal_fig.data[2]
    assert len(scatter_trace.x) == len(bar_trace.y)
    assert sum(bar_trace.y) == len(y_pred)

    # Exact interior bin-edge values (0.2, 0.8) must match sklearn's binning.
    edge_fig = plot_calibration_curve_with_count(
        np.array([0, 0, 1, 1]), np.array([0.0, 0.2, 0.8, 1.0]), n_bin=5
    )
    assert len(edge_fig.data[0].x) == len(edge_fig.data[2].y) == 3
    assert list(edge_fig.data[2].y) == [2, 1, 1]


def test_ranking_assign_tag_and_lift_edge_cases() -> None:
    small_df = pd.DataFrame({"prob": [0.9, 0.5, 0.1], "flag_bad": [1, 0, 0]})
    tagged = assign_tag(small_df, n=10)
    assert len(tagged) == 3
    assert tagged["tag"].min() >= 1
    assert tagged["tag"].max() <= 10

    report = get_pr_rc_by_tag(tagged)
    assert report["Recall_acc (%)"].iloc[-1] == pytest.approx(100.0)

    zero_pos = assign_tag(pd.DataFrame({"prob": [0.9, 0.1], "flag_bad": [0, 0]}), n=2)
    zero_report = get_pr_rc_by_tag(zero_pos)
    assert (zero_report["Recall (%)"] == 0.0).all()

    with pytest.raises(ValueError, match="n must be >= 1"):
        assign_tag(small_df, n=0)


def test_spark_helpers_with_mocks() -> None:
    mock_reader = MagicMock()
    mock_reader.option.return_value = mock_reader
    mock_loaded = MagicMock()
    mock_reader.load.return_value = mock_loaded
    mock_spark = MagicMock()
    mock_spark.read.format.return_value = mock_reader

    result = load_bq_data_by_spark(
        mock_spark,
        "SELECT 1",
        parent_project="proj",
        materialization_dataset="ds",
        materialization_project="mat-proj",
        num_partitions=4,
    )
    mock_spark.read.format.assert_called_once_with("bigquery")
    option_calls = [call.args for call in mock_reader.option.call_args_list]
    assert option_calls == [
        ("viewsEnabled", "true"),
        ("parentProject", "proj"),
        ("materializationDataset", "ds"),
        ("materializationProject", "mat-proj"),
    ]
    mock_reader.load.assert_called_once_with("SELECT 1")
    mock_loaded.coalesce.assert_called_once_with(4)
    assert result is mock_loaded.coalesce.return_value

    with pytest.raises(ValueError, match="num_partitions"):
        load_bq_data_by_spark(mock_spark, "SELECT 1", num_partitions=0)

    mock_df = MagicMock()
    mock_f = MagicMock()
    mock_w = MagicMock()
    ranking_spark.assign_tag(
        mock_df,
        score_col="prob",
        tag_col="decile",
        n=10,
        functions_mod=mock_f,
        window_cls=mock_w,
    )
    mock_f.ntile.assert_called_once_with(10)
    mock_df.withColumn.assert_called_once()


def test_spark_get_pr_rc_by_tag_normal_and_zero_totals() -> None:
    class _FakeCol:
        def __truediv__(self, other: object) -> _FakeCol:
            return self

        def __mul__(self, other: object) -> _FakeCol:
            return self

        def __gt__(self, other: object) -> _FakeCol:
            return self

    def run_with_totals(total_samples: int, total_positives: int) -> MagicMock:
        mock_result = MagicMock()
        mock_result.withColumn.return_value = mock_result
        mock_result.agg.return_value.collect.return_value = [
            (total_samples, total_positives)
        ]

        mock_df = MagicMock()
        mock_df.groupBy.return_value.agg.return_value.orderBy.return_value = mock_result

        mock_f = MagicMock()
        mock_f.col.return_value = _FakeCol()
        mock_w = MagicMock()
        out = ranking_spark.get_pr_rc_by_tag(
            mock_df,
            target_col="label",
            tag_col="decile",
            functions_mod=mock_f,
            window_cls=mock_w,
        )
        assert out is mock_result
        return mock_f

    mock_f_normal = run_with_totals(100, 25)
    assert mock_f_normal.round.call_count >= 6

    mock_f_zero = run_with_totals(0, 0)
    mock_f_zero.lit.assert_called_with(0.0)
