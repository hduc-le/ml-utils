from __future__ import annotations

from typing import Any

from ml_utils.core.logging import logger_func


@logger_func()
def load_bq_data_by_spark(
    spark: Any,
    query_str: str,
    *,
    parent_project: str | None = None,
    materialization_dataset: str | None = None,
    materialization_project: str | None = None,
    num_partitions: int = 20,
) -> Any:
    """Load BigQuery SQL query results into a PySpark DataFrame."""
    if num_partitions < 1:
        raise ValueError(f"num_partitions must be >= 1, got {num_partitions}.")

    reader = spark.read.format("bigquery").option("viewsEnabled", "true")
    if parent_project is not None:
        reader = reader.option("parentProject", parent_project)
    if materialization_dataset is not None:
        reader = reader.option("materializationDataset", materialization_dataset)
    if materialization_project is not None:
        reader = reader.option("materializationProject", materialization_project)

    return reader.load(query_str).coalesce(num_partitions)
