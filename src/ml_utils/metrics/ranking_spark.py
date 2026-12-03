from __future__ import annotations

from typing import Any


def assign_tag(
    df: Any,
    score_col: str = "prob",
    tag_col: str = "tag",
    n: int = 10,
    *,
    functions_mod: Any = None,
    window_cls: Any = None,
) -> Any:
    """Assign descending score rank tags ``1..n`` on a Spark DataFrame via ``ntile``."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")

    if functions_mod is None or window_cls is None:
        from pyspark.sql import functions as spark_f
        from pyspark.sql.window import Window as spark_window

        functions_mod = functions_mod or spark_f
        window_cls = window_cls or spark_window

    window_spec = window_cls.orderBy(functions_mod.col(score_col).desc())
    return df.withColumn(tag_col, functions_mod.ntile(n).over(window_spec))


def get_pr_rc_by_tag(
    df: Any,
    target_col: str = "flag_bad",
    tag_col: str = "tag",
    *,
    functions_mod: Any = None,
    window_cls: Any = None,
) -> Any:
    """Compute per-tag and cumulative precision/recall lift on a Spark DataFrame."""
    if functions_mod is None or window_cls is None:
        from pyspark.sql import functions as spark_f
        from pyspark.sql.window import Window as spark_window

        functions_mod = functions_mod or spark_f
        window_cls = window_cls or spark_window

    result = (
        df.groupBy(tag_col)
        .agg(
            functions_mod.count(target_col).alias("n_total"),
            functions_mod.sum(functions_mod.col(target_col)).alias("n_pos"),
        )
        .orderBy(tag_col)
    )

    window_spec = window_cls.orderBy(tag_col).rowsBetween(
        window_cls.unboundedPreceding, window_cls.currentRow
    )
    result = result.withColumn(
        "n_total_cumsum", functions_mod.sum("n_total").over(window_spec)
    )
    result = result.withColumn(
        "n_pos_cumsum", functions_mod.sum("n_pos").over(window_spec)
    )

    totals_row = result.agg(
        functions_mod.sum("n_total").alias("total_samples"),
        functions_mod.sum("n_pos").alias("total_positives"),
    ).collect()[0]
    total_samples = totals_row[0] or 0
    total_positives = totals_row[1] or 0

    zero_lit = functions_mod.lit(0.0)
    result = result.withColumn(
        "n_total_perc",
        functions_mod.round(functions_mod.col("n_total") / total_samples * 100, 3)
        if total_samples > 0
        else zero_lit,
    )
    result = result.withColumn(
        "n_pos_perc",
        functions_mod.round(functions_mod.col("n_pos") / total_positives * 100, 3)
        if total_positives > 0
        else zero_lit,
    )
    result = result.withColumn(
        "prec_perc",
        functions_mod.when(
            functions_mod.col("n_total") > 0,
            functions_mod.round(
                functions_mod.col("n_pos") / functions_mod.col("n_total") * 100, 3
            ),
        ).otherwise(zero_lit),
    )
    result = result.withColumn(
        "prec_cumsum_perc",
        functions_mod.when(
            functions_mod.col("n_total_cumsum") > 0,
            functions_mod.round(
                functions_mod.col("n_pos_cumsum")
                / functions_mod.col("n_total_cumsum")
                * 100,
                3,
            ),
        ).otherwise(zero_lit),
    )
    result = result.withColumn(
        "recall_perc",
        functions_mod.round(functions_mod.col("n_pos") / total_positives * 100, 3)
        if total_positives > 0
        else zero_lit,
    )
    result = result.withColumn(
        "recall_cumsum_perc",
        functions_mod.round(
            functions_mod.col("n_pos_cumsum") / total_positives * 100, 3
        )
        if total_positives > 0
        else zero_lit,
    )
    return result
