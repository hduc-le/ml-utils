from __future__ import annotations

import subprocess
import sys
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from ml_utils.eda import (
    Grid,
    HStack,
    VStack,
    accuracy_over_breakdown_col,
    aggregate_value_by_bin,
    calculate_bin,
    calculate_bin_number,
    calculate_psi,
    compare_distribution,
    data_overview,
    describe_1d_numeric_plot,
    describe_1d_numeric_table,
    describe_2d_category_data_extend,
    describe_cate_with_label_style,
    describe_numeric_with_label,
    describe_percentiles,
    describe_percentiles_shortened,
    describe_sns_2d_numeric_with_label,
    display_df_with_title,
    display_hstack,
    evaluate_predictions,
    expected_calibration_error,
    get_box_trace,
    get_mode_table,
    increment_numeric,
    make_kde,
    pearson,
    plot_1d_distinct_values_over_time,
    plot_1d_sum_values_over_time,
    plot_2d_distinct_values_over_time,
    plot_calibration_curve_with_count,
    plot_confusion_matrix_with_details,
    plot_correlation,
    plotly_ts_box_plot,
    render_html,
    round_bin_size,
    series_get_percentiles,
    style_describe_percentiles,
    tables_side_by_side,
    transform_numeric_column,
)


def test_eda_import_is_lazy_and_preserves_warnings() -> None:
    code = (
        "import sys, warnings, numpy, pandas; "
        "before = list(warnings.filters); "
        "import ml_utils.eda; "
        "after = list(warnings.filters); "
        "loaded = [m for m in ('plotly','matplotlib','seaborn','IPython','pybloqs') "
        "if m in sys.modules]; "
        "print(before == after, loaded)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "True []"


def test_calculate_psi_1d_2d_constant_and_errors() -> None:
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 1.0, size=200)
    shifted = rng.normal(1.5, 1.0, size=200)

    assert calculate_psi(base, base, buckettype="bins", buckets=10) == pytest.approx(
        0.0
    )
    assert calculate_psi(base, shifted, buckettype="quantiles", buckets=10) > 0.2
    assert calculate_psi(np.ones(20), np.ones(20)) == pytest.approx(0.0)

    mat_exp = np.column_stack([base, np.ones(200)])
    mat_act = np.column_stack([shifted, np.ones(200)])
    psi_cols = calculate_psi(mat_exp, mat_act, axis=0)
    assert isinstance(psi_cols, np.ndarray)
    assert psi_cols.shape == (2,)
    assert psi_cols[0] > 0.2
    assert psi_cols[1] == pytest.approx(0.0)

    psi_rows = calculate_psi(mat_exp.T, mat_act.T, axis=1)
    assert np.allclose(psi_rows, psi_cols)

    with pytest.raises(ValueError, match="buckettype"):
        calculate_psi(base, base, buckettype="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="buckets"):
        calculate_psi(base, base, buckets=0)
    with pytest.raises(ValueError, match="axis"):
        calculate_psi(base, base, axis=2)
    with pytest.raises(ValueError, match="non-empty"):
        calculate_psi([], [])
    with pytest.raises(ValueError, match="finite"):
        calculate_psi([np.nan, float("inf")], [1.0, 2.0])
    with pytest.raises(ValueError, match="Mismatched variable count"):
        calculate_psi(np.ones((10, 2)), np.ones((10, 3)), axis=0)

    # Non-finite (+/-inf) entries are filtered cleanly without crashing np.histogram.
    base_with_inf = np.concatenate([base, [float("inf"), float("-inf")]])
    assert calculate_psi(base_with_inf, base_with_inf) == pytest.approx(0.0)


def test_layout_pure_html_and_display(monkeypatch: pytest.MonkeyPatch) -> None:
    df = pd.DataFrame({"a": [1, 2], "b": [3.5, 4.5]})
    assert "<table" in render_html(df)
    styler = df.style.set_table_attributes("class='custom'")
    assert "<table" in render_html(styler)
    assert styler.table_attributes == "class='custom'"
    assert render_html("<p>hi</p>") == "<p>hi</p>"

    grid = Grid([df, "<p>right</p>"], cols=2, gap_px=16)
    html_out = grid._repr_html_()
    assert "display:grid" in html_out
    assert "repeat(2" in html_out
    assert "<p>right</p>" in html_out

    assert "display:grid" in HStack([df, df]).to_html()
    assert "repeat(1" in VStack([df, df]).to_html()

    with pytest.raises(ValueError, match="cols"):
        Grid([df], cols=0)

    mock_display = MagicMock()
    fake_ipython_display = ModuleType("IPython.display")
    fake_ipython_display.display = mock_display  # type: ignore[attr-defined]
    fake_ipython_display.HTML = lambda s: ("HTML", s)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "IPython.display", fake_ipython_display)

    stack = display_hstack([df, df], margin=30, show=True)
    assert isinstance(stack, HStack)
    assert mock_display.call_count == 1

    titled = display_df_with_title(df, "Summary <1>", show=True)
    assert "Summary &lt;1&gt;" in titled

    side_html = tables_side_by_side(
        {"Train": df, "Val": df}, name="Compare", with_grad=False, show=False
    )
    assert "<h3>Compare</h3>" in side_html
    assert "Train" in side_html and "Val" in side_html

    with pytest.raises(ValueError, match="colors"):
        tables_side_by_side({"Train": df}, colors=[], show=False)


def test_stats_overview_percentiles_and_crosstabs() -> None:
    df = pd.DataFrame(
        {
            "amount": [10.0, 20.0, 30.0, 40.0, 0.0, np.nan],
            "city": ["hanoi", "hanoi", "hcm", "", None, "danang"],
            "label": [0, 0, 1, 1, 0, 1],
        }
    )
    snapshot = df.copy()

    mode_df = get_mode_table(df)
    assert mode_df.loc["city", "mode"] == "hanoi"
    assert mode_df.loc["city", "mode_count"] == 2

    overview = data_overview(df, verbose=True)
    assert "mode_perc" in overview.data.columns
    assert "<table" in overview.to_html()
    pd.testing.assert_frame_equal(df, snapshot)

    with pytest.raises(ValueError, match="empty"):
        data_overview(df.iloc[0:0])

    pct_df = describe_percentiles(df, "amount")
    assert "nan" in pct_df.index and "skew" in pct_df.index
    assert "<table" in style_describe_percentiles(pct_df).to_html()

    short_df = describe_percentiles_shortened(df, "amount")
    assert {"tr_mean", "mad", "IQR", "range"}.issubset(short_df.index)
    assert "%" in style_describe_percentiles(short_df).to_html()
    assert len(series_get_percentiles(df["amount"], [0.025, 0.5, 0.995])) == 3
    assert "2.5%" in describe_percentiles(df, "amount", [0.025, 0.995]).index

    num_by_label = describe_numeric_with_label(df, "amount", label="label")
    assert {"Label_0", "Label_1"}.issubset(num_by_label.columns)

    cross = describe_2d_category_data_extend(
        df, "city", "label", threshold_cate_1=2, threshold_cate_2=5
    )
    assert "Total" in cross.columns
    assert "percentile_ver_0" in cross.columns
    cross_with_na = describe_2d_category_data_extend(
        df, "city", "label", dropna=False, threshold_cate_1=2
    )
    assert cross_with_na.loc[cross_with_na["city / label"] == "Total", "Total"].iloc[
        0
    ] == len(df)
    assert cross_with_na["city / label"].isna().any()

    cat_df = df.copy()
    cat_df["city"] = pd.Categorical(cat_df["city"])
    cross_cat = describe_2d_category_data_extend(
        cat_df, "city", "label", threshold_cate_1=1
    )
    assert "Others" in cross_cat["city / label"].tolist()
    cross_cat_full = describe_2d_category_data_extend(
        cat_df, "city", "label", threshold_cate_1=9
    )
    assert "Total" in cross_cat_full["city / label"].tolist()

    int_cat_df = pd.DataFrame({"code": [1, 2, 3, 4], "label": [0, 0, 1, 1]})
    cross_int = describe_2d_category_data_extend(
        int_cat_df, "code", "label", threshold_cate_1=2
    )
    assert "Others" in cross_int["code / label"].tolist()

    styled_cross = describe_cate_with_label_style(cross)
    assert "<table" in styled_cross.to_html()
    single_cat_df = pd.DataFrame(
        {
            "city / label": ["hanoi", "Total"],
            "percentile_ver_0": [100.0, 100.0],
            "Total": [2, 2],
        }
    )
    single_styled = describe_cate_with_label_style(single_cat_df)
    rendered_single = single_styled.to_html()
    style_block = rendered_single.split("</style>")[0]
    assert "row0_col1" in style_block and "row0_col2" in style_block
    assert "row1_col1" not in style_block and "row1_col2" not in style_block

    table_1d = describe_1d_numeric_table(df, "amount", is_2d=False)
    table_2d = describe_1d_numeric_table(
        df, "amount", percentiles=[0.025, 0.5, 0.975], is_2d=True
    )
    assert "percentile" in table_1d.columns
    assert "2.5%" in table_2d.index
    assert "value" in table_2d.columns

    formatted = transform_numeric_column(
        pd.DataFrame({"v": [1.234, np.nan]}, index=["a", "b"]), "v", {"a": ".1f"}
    )
    assert formatted.tolist() == ["1.2", "-"]


def test_stats_binning_and_pearson() -> None:
    s1 = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    s2 = pd.Series([2.0, 4.0, 6.0, 8.0, 10.0])
    assert pearson(s1, s2) == pytest.approx(1.0)
    assert pearson(pd.Series([1.0, 1.0, 1.0]), s2) == pytest.approx(0.0)
    assert pearson(pd.Series([np.nan, np.nan]), s2) == pytest.approx(0.0)

    assert increment_numeric(0.1, 0.2) == pytest.approx(0.3)
    assert round_bin_size(0.0) == 0.0
    assert round_bin_size(float("inf")) == 0.0
    assert round_bin_size(float("nan")) == 0.0
    assert round_bin_size(0.13) == pytest.approx(0.2)
    assert round_bin_size(3.1) == pytest.approx(5.0)
    assert calculate_bin_number(s1, max_nbins=20) == 5

    edges, vals, centers, width = calculate_bin(s1, nbins=5)
    assert width > 0
    assert sum(vals) == len(s1)
    assert len(edges) == len(vals) + 1 == len(centers) + 1

    for mode in ("sum", "min", "max", "avg"):
        _, agg_vals, _, _ = aggregate_value_by_bin(s1, 2.0, histfunc=mode)
        assert len(agg_vals) >= 1
    _, custom_vals, _, _ = aggregate_value_by_bin(
        s1, 2.0, histfunc=lambda arr: float(np.median(arr)) if len(arr) else 0.0
    )
    assert len(custom_vals) >= 1

    with pytest.raises(ValueError, match="Invalid histfunc"):
        aggregate_value_by_bin(s1, 1.0, histfunc="unknown")
    with pytest.raises(ValueError, match="too small to advance"):
        aggregate_value_by_bin(pd.Series([1e16, 1e16 + 2.0]), 1.0)
    with pytest.raises(ValueError, match="binsize must be positive"):
        calculate_bin(s1, binsize=0.0)
    with pytest.raises(ValueError, match="binsize must be positive"):
        calculate_bin(s1, binsize=float("inf"))
    with pytest.raises(ValueError, match="nbins must be >= 1"):
        calculate_bin(s1, nbins=0)
    with pytest.raises(ValueError, match="nbins must be >= 1"):
        calculate_bin(s1, nbins=-5)

    # Constant non-zero series centers fallback bin on its value and honors histfunc.
    c_edges, c_vals, c_centers, c_width = calculate_bin(
        pd.Series([100.0, 100.0, 100.0])
    )
    assert c_edges == [99.5, 100.5] and c_vals == [3] and c_centers == [100.0]
    assert c_width == 0.0
    _, c_sum, _, _ = aggregate_value_by_bin(
        pd.Series([100.0, 100.0]), 0.0, histfunc="sum"
    )
    assert c_sum == [200.0]

    inf_series = pd.Series([1.0, 2.0, float("inf"), float("-inf")])
    _, inf_vals, _, inf_width = calculate_bin(inf_series, nbins=2)
    assert inf_width > 0 and sum(inf_vals) == 2

    # Explicit binsize bypasses nbins/n_unique heuristics for both < and > value_range.
    low_card = pd.Series([0.0, 10.0])
    small_edges, small_vals, _, small_width = calculate_bin(low_card, binsize=2.0)
    assert small_width == pytest.approx(2.0)
    assert sum(small_vals) == 2 and len(small_edges) == 7

    wide_edges, wide_vals, wide_centers, wide_width = calculate_bin(
        low_card, binsize=20.0
    )
    assert wide_width == pytest.approx(20.0)
    assert wide_edges == [0.0, 20.0] and wide_vals == [2] and wide_centers == [10.0]

    # Float64 rounding (e.g. 17 * 0.1 == 1.7000000000000002) must not drop min_value.
    f_edges, f_vals, _, _ = calculate_bin(pd.Series([1.7, 1.8, 1.9, 2.0]), nbins=4)
    assert f_edges[0] <= 1.7 and sum(f_vals) == 4
    s_edges, s_vals, _, _ = aggregate_value_by_bin(pd.Series([1.7, 1.7]), 0.1)
    assert s_edges[0] <= 1.7 and s_vals == [2]


def test_plotly_and_prediction_helpers() -> None:
    df = pd.DataFrame(
        {
            "dt": ["2024-01", "2024-01", "2024-02", "2024-02"],
            "seg": ["A", "B", "A", "B"],
            "user_id": [1, 2, 1, 3],
            "amount": [10.0, 20.0, 30.0, 40.0],
            "predicted_values": [10.2, 25.0, 31.0, 38.0],
        }
    )
    snapshot = df.copy()

    kde_trace = make_kde(df["amount"], n_points=20)
    assert len(kde_trace.x) == 20

    box_v = get_box_trace(df["amount"], orientation="v")
    assert box_v.type == "box" and box_v.orientation == "v"
    assert list(box_v.x) == ["amount"] and box_v.y is None

    box_h = get_box_trace(df["amount"], orientation="h")
    assert box_h.type == "box" and box_h.orientation == "h"
    assert list(box_h.y) == ["amount"] and box_h.x is None

    with pytest.raises(ValueError, match="orientation"):
        get_box_trace(df["amount"], orientation="diag")
    with pytest.raises(ValueError, match="finite"):
        get_box_trace(pd.Series([np.nan, float("inf")], name="empty"))

    # Non-finite values are filtered in KDE, box trace, and 1-D numeric plot.
    inf_df = pd.DataFrame({"x": [1.0, 2.0, 3.0, float("inf"), float("-inf")]})
    assert len(make_kde(inf_df["x"], n_points=10).x) == 10
    assert get_box_trace(inf_df["x"], orientation="v").upperfence == (3.0,)
    assert len(describe_1d_numeric_plot(inf_df, "x").data) >= 2

    fig_1d = describe_1d_numeric_plot(df, "amount")
    assert len(fig_1d.data) >= 2
    assert fig_1d.layout.xaxis.dtick is not None

    # Both lower_bound and upper_bound quantiles are computed on the original series.
    ts_df = pd.DataFrame({"dt": ["d1"] * 10, "v": list(range(1, 11))})
    ts_fig = plotly_ts_box_plot(ts_df, "dt", "v", lower_bound=0.2, upper_bound=0.8)
    assert list(ts_fig.data[0].y) == [3, 4, 5, 6, 7, 8]
    assert len(plot_1d_distinct_values_over_time(df, "dt", "user_id").data) == 2
    assert len(plot_1d_sum_values_over_time(df, "dt", "amount").data) == 2
    assert len(plot_2d_distinct_values_over_time(df, "dt", "user_id", "seg").data) == 3
    assert len(compare_distribution(df, df, df, "amount", nbins=10).data) == 3

    records, acc = evaluate_predictions(df, df, df, "amount")
    assert list(records.index) == ["Train", "Val", "Test"]
    assert acc.loc["Train", "50%"] == pytest.approx(100.0)

    acc_by_dt, counts = accuracy_over_breakdown_col(df, "amount", col_breakdown="dt")
    assert list(counts["count"]) == [2, 2]
    assert acc_by_dt.loc["2024-02", "10%"] == pytest.approx(100.0)
    pd.testing.assert_frame_equal(df, snapshot)


def test_calibration_delegation_and_matplotlib_mocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0.05, 0.15, 0.85, 0.95])
    assert expected_calibration_error(y_true, y_pred, n_bins=5) >= 0.0
    assert len(plot_calibration_curve_with_count(y_true, y_pred, n_bin=5).data) == 3
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error(y_true, y_pred, n_bins=0)

    mock_fig = MagicMock()
    mock_ax = MagicMock()
    mock_ax_pair = [MagicMock(), MagicMock()]
    fake_plt = ModuleType("matplotlib.pyplot")
    fake_plt.subplots = MagicMock(  # type: ignore[attr-defined]
        side_effect=[(mock_fig, mock_ax_pair), (mock_fig, mock_ax), (mock_fig, mock_ax)]
    )
    fake_plt.setp = MagicMock()  # type: ignore[attr-defined]
    fake_mpl = ModuleType("matplotlib")
    fake_mpl.pyplot = fake_plt  # type: ignore[attr-defined]
    fake_sns = ModuleType("seaborn")
    fake_sns.kdeplot = MagicMock()  # type: ignore[attr-defined]
    fake_sns.histplot = MagicMock()  # type: ignore[attr-defined]
    fake_sns.heatmap = MagicMock()  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "matplotlib", fake_mpl)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", fake_plt)
    monkeypatch.setitem(sys.modules, "seaborn", fake_sns)

    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "label": [0, 0, 1, 1]})
    fig1, _ = describe_sns_2d_numeric_with_label(df, "x", "label")
    assert fig1 is mock_fig
    fake_sns.kdeplot.assert_called_once()

    fig2, _ = plot_correlation(df, tshold=0.5, title="Corr")
    assert fig2 is mock_fig
    fake_sns.heatmap.assert_called_once()

    fig3, _ = plot_confusion_matrix_with_details([0, 0, 1, 1], [0, 1, 1, 1], [0, 1])
    assert fig3 is mock_fig
    mock_ax.matshow.assert_called_once()
