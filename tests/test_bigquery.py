from __future__ import annotations

import concurrent.futures
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from ml_utils.gcp.bigquery import BYTES_PER_GB, BigqueryHelper, parse_table_identifier


def test_parse_table_identifier_pure_and_validated() -> None:
    assert parse_table_identifier("proj.ds.tbl") == ("proj", "ds", "tbl")
    assert parse_table_identifier("ds.tbl", default_project="proj") == (
        "proj",
        "ds",
        "tbl",
    )
    with pytest.raises(ValueError, match="Table identifier"):
        parse_table_identifier("ds.tbl")
    with pytest.raises(ValueError, match="Table identifier"):
        parse_table_identifier("only_table")


def test_bigquery_helper_does_not_mutate_project_or_dataset() -> None:
    mock_client = MagicMock()
    mock_table = SimpleNamespace(
        schema=[
            SimpleNamespace(
                to_api_repr=lambda: {"name": "id", "type": "STRING", "mode": "REQUIRED"}
            ),
            SimpleNamespace(
                to_api_repr=lambda: {
                    "name": "meta",
                    "type": "RECORD",
                    "mode": "NULLABLE",
                    "fields": [{"name": "score", "type": "FLOAT", "mode": "NULLABLE"}],
                }
            ),
        ]
    )
    mock_client.get_table.return_value = mock_table

    bq = BigqueryHelper(
        project_id="orig-proj", dataset_name="orig_ds", client=mock_client
    )
    schema_df = bq.table_schema("other-proj.other_ds.tbl")

    assert bq.project_id == "orig-proj"
    assert bq.dataset_name == "orig_ds"
    assert list(schema_df["name"]) == ["id", "meta", "meta.score"]


def test_query_to_dataframe_tracks_bytes_and_handles_timeout() -> None:
    mock_client = MagicMock()
    mock_row_iter = MagicMock()
    mock_row_iter.to_dataframe.return_value = pd.DataFrame({"a": [1, 2]})

    mock_job = MagicMock()
    mock_job.total_bytes_billed = 2 * BYTES_PER_GB
    mock_job.result.return_value = mock_row_iter
    mock_client.query.return_value = mock_job

    bq = BigqueryHelper(project_id="p", dataset_name="d", client=mock_client)
    df = bq.query_to_dataframe("SELECT 1")
    assert len(df) == 2
    assert bq.total_gb_used_net_cache == pytest.approx(2.0)

    timeout_job = MagicMock()
    timeout_job.job_id = "job-123"
    timeout_job.result.side_effect = concurrent.futures.TimeoutError("timed out")
    mock_client.query.return_value = timeout_job

    with pytest.raises(concurrent.futures.TimeoutError):
        bq.query_to_dataframe("SELECT 1", timeout=1.0)
    timeout_job.cancel.assert_called_once()


def test_query_to_dataframe_safe_respects_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_client = MagicMock()
    bq = BigqueryHelper(project_id="p", dataset_name="d", client=mock_client)

    monkeypatch.setattr(bq, "estimate_query_size", lambda q: 12.5)
    assert bq.query_to_dataframe_safe("SELECT *", max_gb_scanned=5.0) is None
    mock_client.query.assert_not_called()

    expected = pd.DataFrame({"x": [1]})
    monkeypatch.setattr(bq, "estimate_query_size", lambda q: 1.5)
    monkeypatch.setattr(bq, "query_to_dataframe", lambda q, **kw: expected)
    result = bq.query_to_dataframe_safe("SELECT 1", max_gb_scanned=5.0)
    assert result is expected


def test_write_to_table_validates_if_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bq_mod = SimpleNamespace(
        WriteDisposition=SimpleNamespace(
            WRITE_EMPTY="WRITE_EMPTY",
            WRITE_TRUNCATE="WRITE_TRUNCATE",
            WRITE_APPEND="WRITE_APPEND",
        ),
        LoadJobConfig=lambda **kw: kw,
    )
    fake_google_cloud = SimpleNamespace(bigquery=fake_bq_mod)
    monkeypatch.setitem(sys.modules, "google.cloud", fake_google_cloud)
    monkeypatch.setitem(sys.modules, "google.cloud.bigquery", fake_bq_mod)

    mock_client = MagicMock()
    bq = BigqueryHelper(project_id="p", dataset_name="d", client=mock_client)
    df = pd.DataFrame({"x": [1]})

    with pytest.raises(ValueError, match="if_exists"):
        bq.write_to_table(df, "p.d.t", if_exists="invalid")  # type: ignore[arg-type]

    assert bq.write_to_table(df, "d.t", if_exists="replace") == "p.d.t"
    mock_client.load_table_from_dataframe.assert_called_once()


def test_bigquery_helper_crud_cache_invalidation_and_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_bq_mod = SimpleNamespace(
        QueryJobConfig=lambda **kw: kw,
        ExtractJobConfig=lambda **kw: kw,
        LoadJobConfig=lambda **kw: kw,
        DestinationFormat=SimpleNamespace(CSV="CSV"),
        WriteDisposition=SimpleNamespace(
            WRITE_EMPTY="WRITE_EMPTY",
            WRITE_TRUNCATE="WRITE_TRUNCATE",
            WRITE_APPEND="WRITE_APPEND",
        ),
    )
    fake_google_cloud = SimpleNamespace(bigquery=fake_bq_mod)
    monkeypatch.setitem(sys.modules, "google.cloud", fake_google_cloud)
    monkeypatch.setitem(sys.modules, "google.cloud.bigquery", fake_bq_mod)

    with pytest.raises(ValueError, match="max_wait_seconds"):
        BigqueryHelper(
            project_id="p", dataset_name="d", max_wait_seconds=0, client=MagicMock()
        )

    mock_client = MagicMock()
    mock_client.list_tables.return_value = [SimpleNamespace(table_id="t1")]
    mock_client.query.return_value.total_bytes_processed = BYTES_PER_GB
    mock_iter_result = mock_client.query.return_value.result.return_value
    mock_iter_result.to_dataframe_iterable.return_value = [pd.DataFrame({"a": [1]})]
    mock_client.list_rows.return_value = [{"id": 1, "name": "a"}]
    mock_client.get_table.return_value = SimpleNamespace(
        schema=[SimpleNamespace(name="id"), SimpleNamespace(name="name")]
    )

    mock_storage_client = MagicMock()
    bq = BigqueryHelper(
        project_id="p",
        dataset_name="d",
        client=mock_client,
        bqstorage_client=mock_storage_client,
    )

    assert bq.list_tables() == ["t1"]
    assert bq.estimate_query_size("SELECT 1") == pytest.approx(1.0)
    assert len(list(bq.query_to_dataframe_iterable("SELECT 1"))) == 1

    head_df = bq.head("p.d.t1", num_rows=1, selected_columns=["id"])
    assert list(head_df.columns) == ["id", "name"]
    assert "p.d.t1" in bq.table_cache
    list_rows_kwargs = mock_client.list_rows.call_args.kwargs
    assert [f.name for f in list_rows_kwargs["selected_fields"]] == ["id"]

    with pytest.raises(KeyError, match="missing_col"):
        bq.head("p.d.t1", selected_columns=["missing_col"])

    bq.query_to_table("SELECT 1", "p.d.t1")
    assert "p.d.t1" not in bq.table_cache

    bq.table_cache["p.d.t1"] = "stale"
    bq.write_to_table(pd.DataFrame({"a": [1]}), "p.d.t1", if_exists="replace")
    assert "p.d.t1" not in bq.table_cache

    bq.table_cache["p.d.t1"] = "stale"
    bq.delete_table("p.d.t1")
    assert "p.d.t1" not in bq.table_cache

    bq.table_cache["p.d.t2"] = "cached"
    bq.clear_cache()
    assert bq.table_cache == {}

    # query_table_to_dataframe uses injected bqstorage_client
    mock_list_rows_res = MagicMock()
    mock_list_rows_res.to_dataframe.return_value = pd.DataFrame({"x": [1]})
    mock_client.list_rows.return_value = mock_list_rows_res
    assert len(bq.query_table_to_dataframe("p.d.t1")) == 1

    # query_to_csv cancels job on timeout and still deletes temp table
    timeout_job = MagicMock()
    timeout_job.job_id = "export-timeout"
    timeout_job.result.side_effect = concurrent.futures.TimeoutError("timed out")
    mock_client.query.return_value = timeout_job
    mock_client.delete_table.reset_mock()

    with pytest.raises(concurrent.futures.TimeoutError):
        bq.query_to_csv("SELECT 1", "gs://bkt/out_*.csv", timeout=1.0)
    timeout_job.cancel.assert_called_once()
    mock_client.delete_table.assert_called_once()
    assert mock_client.delete_table.call_args.kwargs["not_found_ok"] is True

    # query_to_csv happy path exports table, cleans up temp table, returns gcs_path
    mock_client.query.return_value = MagicMock()
    mock_client.extract_table.reset_mock()
    mock_client.delete_table.reset_mock()
    assert bq.query_to_csv("SELECT 1", "gs://bkt/out_*.csv") == "gs://bkt/out_*.csv"
    mock_client.extract_table.assert_called_once()
    mock_client.delete_table.assert_called_once()

    # query_to_csv requires project_id and dataset_name
    bq_no_ds = BigqueryHelper(project_id="p", dataset_name=None, client=mock_client)
    with pytest.raises(ValueError, match="project_id and dataset_name"):
        bq_no_ds.query_to_csv("SELECT 1", "gs://bkt/out_*.csv")


def test_bigquery_helper_caches_bqstorage_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = []

    def fake_read_client(credentials: object = None) -> object:
        client = object()
        created.append(client)
        return client

    fake_bq_storage = SimpleNamespace(BigQueryReadClient=fake_read_client)
    fake_google_cloud = SimpleNamespace(bigquery_storage=fake_bq_storage)
    monkeypatch.setitem(sys.modules, "google.cloud", fake_google_cloud)
    monkeypatch.setitem(sys.modules, "google.cloud.bigquery_storage", fake_bq_storage)

    bq = BigqueryHelper(project_id="p", dataset_name="d", client=MagicMock())
    c1 = bq._get_bqstorage_client()
    c2 = bq._get_bqstorage_client()
    assert c1 is c2
    assert len(created) == 1
