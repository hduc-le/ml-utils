from __future__ import annotations

import concurrent.futures
import logging
import uuid
from collections.abc import Iterable
from typing import Any, Literal

import pandas as pd

from ml_utils.core.logging import logger_func

logger = logging.getLogger(__name__)

BYTES_PER_GB = 2**30
IfExistsMode = Literal["fail", "replace", "append"]


def parse_table_identifier(
    identifier: str, default_project: str | None = None
) -> tuple[str, str, str]:
    """Parse ``project.dataset.table`` or ``dataset.table`` (with default project)."""
    parts = [part.strip() for part in identifier.split(".")]
    if len(parts) == 3 and all(parts):
        return parts[0], parts[1], parts[2]
    if len(parts) == 2 and all(parts) and default_project:
        return default_project, parts[0], parts[1]
    raise ValueError(
        "Table identifier must be 'project.dataset.table' "
        "(or 'dataset.table' when default_project is set), "
        f"got '{identifier}'."
    )


def bigquery_client(project_id: str | None = None, credentials: Any = None) -> Any:
    """Create a BigQuery client."""
    from google.cloud import bigquery

    return bigquery.Client(project=project_id, credentials=credentials)


def _unroll_schema_fields(
    fields: list[dict[str, Any]], prefix: str = ""
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for field in fields:
        name = f"{prefix}.{field['name']}" if prefix else field["name"]
        rows.append(
            {
                "name": name,
                "type": field.get("type"),
                "mode": field.get("mode"),
            }
        )
        nested = field.get("fields")
        if isinstance(nested, list) and nested:
            rows.extend(_unroll_schema_fields(nested, prefix=name))
    return rows


class BigqueryHelper:
    """Helper for querying, inspecting, and loading data in Google BigQuery."""

    def __init__(
        self,
        project_id: str | None = None,
        dataset_name: str | None = None,
        max_wait_seconds: float = 900.0,
        credentials: Any = None,
        client: Any = None,
        bqstorage_client: Any = None,
    ) -> None:
        if max_wait_seconds <= 0:
            raise ValueError("max_wait_seconds must be positive.")
        self.project_id = project_id
        self.dataset_name = dataset_name
        self.max_wait_seconds = max_wait_seconds
        self.credentials = credentials
        self.client = (
            client
            if client is not None
            else bigquery_client(project_id=project_id, credentials=credentials)
        )
        self._bqstorage_client = bqstorage_client
        self.table_cache: dict[str, Any] = {}
        self.total_gb_used_net_cache: float = 0.0

    def _get_bqstorage_client(self) -> Any:
        if self._bqstorage_client is None:
            from google.cloud import bigquery_storage

            self._bqstorage_client = bigquery_storage.BigQueryReadClient(
                credentials=self.credentials
            )
        return self._bqstorage_client

    def _wait_for_job(self, job: Any, timeout: float | None = None) -> Any:
        effective_timeout = self.max_wait_seconds if timeout is None else timeout
        try:
            return job.result(timeout=effective_timeout)
        except (TimeoutError, concurrent.futures.TimeoutError):
            logger.warning(
                "BigQuery job %s exceeded timeout of %.1fs; cancelling.",
                getattr(job, "job_id", "<unknown>"),
                effective_timeout,
            )
            job.cancel()
            raise

    def _resolve_table_id(self, identifier: str) -> str:
        project, dataset, table = parse_table_identifier(
            identifier, default_project=self.project_id
        )
        return f"{project}.{dataset}.{table}"

    def _get_table(self, identifier: str) -> Any:
        full_id = self._resolve_table_id(identifier)
        if full_id not in self.table_cache:
            self.table_cache[full_id] = self.client.get_table(full_id)
        return self.table_cache[full_id]

    def clear_cache(self) -> None:
        """Clear the cached BigQuery table metadata."""
        self.table_cache.clear()

    def list_tables(self, dataset_id: str | None = None) -> list[str]:
        """List all table IDs in a dataset."""
        target_dataset = dataset_id or self.dataset_name
        if not target_dataset:
            raise ValueError("dataset_id must be provided or dataset_name must be set.")
        return [table.table_id for table in self.client.list_tables(target_dataset)]

    def table_schema(self, identifier: str) -> pd.DataFrame:
        """Return a schema DataFrame (name, type, mode) with nested fields unrolled."""
        table = self._get_table(identifier)
        api_fields = [field.to_api_repr() for field in table.schema]
        rows = _unroll_schema_fields(api_fields)
        return pd.DataFrame(rows, columns=["name", "type", "mode"])

    def estimate_query_size(self, query: str) -> float:
        """Estimate the data scanned by ``query`` in gigabytes via a dry run."""
        from google.cloud import bigquery

        job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        query_job = self.client.query(query, job_config=job_config)
        return float(query_job.total_bytes_processed or 0) / BYTES_PER_GB

    @logger_func()
    def query_to_dataframe(
        self,
        query: str,
        timeout: float | None = None,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """Execute a SQL query and return the results as a pandas DataFrame."""
        query_job = self.client.query(query)
        row_iterator = self._wait_for_job(query_job, timeout=timeout)

        if getattr(query_job, "total_bytes_billed", None):
            self.total_gb_used_net_cache += query_job.total_bytes_billed / BYTES_PER_GB

        return row_iterator.to_dataframe(
            progress_bar_type="tqdm" if verbose else None,
        )

    @logger_func()
    def query_to_dataframe_safe(
        self,
        query: str,
        max_gb_scanned: float = 10.0,
        timeout: float | None = None,
        verbose: bool = False,
    ) -> pd.DataFrame | None:
        """Run ``query`` only if its dry-run scan is at most ``max_gb_scanned`` GB."""
        estimated_gb = self.estimate_query_size(query)
        if estimated_gb > max_gb_scanned:
            logger.warning(
                "Query aborted: estimated %.2f GB exceeds limit of %.2f GB.",
                estimated_gb,
                max_gb_scanned,
            )
            return None
        return self.query_to_dataframe(query, timeout=timeout, verbose=verbose)

    @logger_func()
    def query_to_dataframe_iterable(
        self, query: str, timeout: float | None = None
    ) -> Iterable[pd.DataFrame]:
        """Stream query result chunks as DataFrames via the BigQuery Storage API."""
        query_job = self.client.query(query)
        row_iterator = self._wait_for_job(query_job, timeout=timeout)
        return row_iterator.to_dataframe_iterable(
            bqstorage_client=self._get_bqstorage_client()
        )

    @logger_func()
    def query_to_table(
        self,
        query: str,
        table_id: str,
        write_disposition: str = "WRITE_TRUNCATE",
        timeout: float | None = None,
    ) -> str:
        """Materialize a SQL query result into ``table_id``."""
        from google.cloud import bigquery

        full_table_id = self._resolve_table_id(table_id)
        job_config = bigquery.QueryJobConfig(
            destination=full_table_id, write_disposition=write_disposition
        )
        query_job = self.client.query(query, job_config=job_config)
        self._wait_for_job(query_job, timeout=timeout)
        self.table_cache.pop(full_table_id, None)
        return full_table_id

    @logger_func()
    def query_to_csv(
        self, query: str, gcs_path: str, timeout: float | None = None
    ) -> str:
        """Export a SQL query result to CSV in GCS via a temporary BigQuery table."""
        from google.cloud import bigquery

        if not self.project_id or not self.dataset_name:
            raise ValueError(
                "project_id and dataset_name must be set "
                "to create a temporary export table."
            )
        temp_table_id = (
            f"{self.project_id}.{self.dataset_name}._tmp_export_{uuid.uuid4().hex}"
        )
        try:
            query_job = self.client.query(
                query,
                job_config=bigquery.QueryJobConfig(
                    destination=temp_table_id, write_disposition="WRITE_TRUNCATE"
                ),
            )
            self._wait_for_job(query_job, timeout=timeout)
            extract_job = self.client.extract_table(
                temp_table_id,
                gcs_path,
                job_config=bigquery.ExtractJobConfig(
                    destination_format=bigquery.DestinationFormat.CSV,
                    print_header=True,
                ),
            )
            self._wait_for_job(extract_job, timeout=timeout)
        finally:
            self.client.delete_table(temp_table_id, not_found_ok=True)
        return gcs_path

    @logger_func()
    def query_table_to_dataframe(
        self, table_id: str, verbose: bool = False
    ) -> pd.DataFrame:
        """Read an entire BigQuery table into a DataFrame using the Storage API."""
        full_table_id = self._resolve_table_id(table_id)
        return self.client.list_rows(full_table_id).to_dataframe(
            progress_bar_type="tqdm" if verbose else None,
            bqstorage_client=self._get_bqstorage_client(),
        )

    def head(
        self,
        identifier: str,
        num_rows: int = 5,
        start_index: int = 0,
        selected_columns: list[str] | None = None,
    ) -> pd.DataFrame:
        """Fetch up to ``num_rows`` rows from a BigQuery table as a DataFrame."""
        table = self._get_table(identifier)
        selected_fields = None
        if selected_columns is not None:
            schema_by_name = {field.name: field for field in table.schema}
            missing = [col for col in selected_columns if col not in schema_by_name]
            if missing:
                raise KeyError(
                    f"Columns {missing} not found in schema for '{identifier}'."
                )
            selected_fields = [schema_by_name[col] for col in selected_columns]
        rows = list(
            self.client.list_rows(
                table,
                selected_fields=selected_fields,
                max_results=num_rows,
                start_index=start_index,
            )
        )
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(
            data=[list(row.values()) for row in rows],
            columns=list(rows[0].keys()),
        )

    def delete_table(self, identifier: str, not_found_ok: bool = False) -> None:
        """Delete a BigQuery table."""
        full_table_id = self._resolve_table_id(identifier)
        self.client.delete_table(full_table_id, not_found_ok=not_found_ok)
        self.table_cache.pop(full_table_id, None)
        logger.info("Deleted table %s", full_table_id)

    def write_to_table(
        self,
        df: pd.DataFrame,
        identifier: str,
        if_exists: IfExistsMode = "fail",
        timeout: float | None = None,
    ) -> str:
        """Load a pandas DataFrame into a BigQuery table."""
        from google.cloud import bigquery

        dispositions = {
            "fail": bigquery.WriteDisposition.WRITE_EMPTY,
            "replace": bigquery.WriteDisposition.WRITE_TRUNCATE,
            "append": bigquery.WriteDisposition.WRITE_APPEND,
        }
        if if_exists not in dispositions:
            raise ValueError(
                f"if_exists must be one of {sorted(dispositions)}, got '{if_exists}'."
            )

        full_table_id = self._resolve_table_id(identifier)
        job_config = bigquery.LoadJobConfig(write_disposition=dispositions[if_exists])
        load_job = self.client.load_table_from_dataframe(
            df, full_table_id, job_config=job_config
        )
        self._wait_for_job(load_job, timeout=timeout)
        self.table_cache.pop(full_table_id, None)
        logger.info(
            "Wrote %d rows to %s with disposition '%s'",
            len(df),
            full_table_id,
            if_exists,
        )
        return full_table_id
