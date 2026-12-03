from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ml_utils.gcp.storage import (
    GCSHelper,
    download_file_from_gcs,
    gcs_get_last_file_name,
    gcs_get_subdirs_from_directory,
    parse_gcs_path,
    upload_from_filename,
)
from ml_utils.io import read_sql, read_yaml


def test_parse_gcs_path_valid_and_invalid() -> None:
    assert parse_gcs_path("gs://my-bucket/dir/file.yaml") == (
        "my-bucket",
        "dir/file.yaml",
    )
    assert parse_gcs_path("gs://my-bucket") == ("my-bucket", "")

    with pytest.raises(ValueError, match="gs://"):
        parse_gcs_path("s3://bucket/key")
    with pytest.raises(ValueError, match="bucket name"):
        parse_gcs_path("gs:///only-path")


def test_read_yaml_and_sql_local(tmp_path: Path) -> None:
    yaml_file = tmp_path / "config.yaml"
    yaml_file.write_text("lr: 0.05\nfeatures:\n  - a\n  - b\n", encoding="utf-8")
    assert read_yaml(yaml_file) == {"lr": 0.05, "features": ["a", "b"]}

    sql_file = tmp_path / "query.sql"
    sql_file.write_text("SELECT 1 AS x;", encoding="utf-8")
    assert read_sql(sql_file) == "SELECT 1 AS x;"

    with pytest.raises(FileNotFoundError):
        read_yaml(tmp_path / "missing.yaml")
    with pytest.raises(FileNotFoundError):
        read_sql(tmp_path / "missing.sql")


def test_read_yaml_gcs_with_mock_client() -> None:
    mock_blob = MagicMock()
    mock_blob.download_as_text.return_value = "threshold: 0.42\n"
    mock_bucket = MagicMock()
    mock_bucket.blob.return_value = mock_blob
    mock_client = MagicMock()
    mock_client.bucket.return_value = mock_bucket

    result = read_yaml("gs://my-bucket/configs/model.yaml", storage_client=mock_client)
    assert result == {"threshold": 0.42}
    mock_client.bucket.assert_called_once_with("my-bucket")
    mock_bucket.blob.assert_called_once_with("configs/model.yaml")


def test_gcs_helper_operations_and_empty_prefix(tmp_path: Path) -> None:
    mock_blob = MagicMock()
    mock_blob.download_as_text.return_value = "hello"
    mock_blob.exists.return_value = True

    b1 = MagicMock()
    b1.name = "snapshots/2024-01-01.parquet"
    b2 = MagicMock()
    b2.name = "snapshots/2024-01-02.parquet"

    mock_bucket = MagicMock()
    mock_bucket.blob.return_value = mock_blob
    mock_bucket.list_blobs.return_value = [b2, b1]

    mock_client = MagicMock()
    mock_client.bucket.return_value = mock_bucket

    gcs = GCSHelper(bucket_name="my-bucket", client=mock_client)
    local_file = tmp_path / "model.bin"
    local_file.write_bytes(b"123")

    assert gcs.upload_file(local_file, "models/m.bin") == "gs://my-bucket/models/m.bin"
    assert (
        gcs.upload_from_string("{}", "cfg.json", content_type="application/json")
        == "gs://my-bucket/cfg.json"
    )
    assert gcs.download_file_as_text("cfg.json") == "hello"
    assert gcs.file_exists("cfg.json") is True
    assert (
        gcs.get_latest_blob("snapshots/")
        == "gs://my-bucket/snapshots/2024-01-02.parquet"
    )
    assert gcs.delete_folder("snapshots/") == 2

    with pytest.raises(ValueError, match="non-empty prefix"):
        gcs.delete_folder("")
    with pytest.raises(ValueError, match="non-empty prefix"):
        gcs.delete_folder("/")

    mock_bucket.list_blobs.return_value = []
    with pytest.raises(FileNotFoundError):
        gcs.get_latest_blob("empty/")


def test_functional_gcs_helpers_and_subdirs(tmp_path: Path) -> None:
    mock_blob = MagicMock()
    mock_bucket = MagicMock()
    mock_bucket.blob.return_value = mock_blob
    mock_bucket.list_blobs.return_value = [
        SimpleNamespace(name="data/2024-01-01/part-0.parquet"),
        SimpleNamespace(name="data/2024-01-01/part-1.parquet"),
        SimpleNamespace(name="data/2024-01-02/part-0.parquet"),
        SimpleNamespace(name="data/readme.txt"),
    ]
    mock_client = MagicMock()
    mock_client.bucket.return_value = mock_bucket

    src = tmp_path / "a.txt"
    src.write_text("hi", encoding="utf-8")
    assert (
        upload_from_filename(mock_client, src, "gs://bkt/p/a.txt") == "gs://bkt/p/a.txt"
    )
    dest = tmp_path / "nested" / "b.txt"
    assert download_file_from_gcs(mock_client, "gs://bkt/p/a.txt", dest) == dest
    assert (
        gcs_get_last_file_name(mock_client, "bkt", "data/")
        == "gs://bkt/data/readme.txt"
    )
    assert gcs_get_subdirs_from_directory(
        "gs://bkt/data", storage_client=mock_client
    ) == [
        "gs://bkt/data/2024-01-01",
        "gs://bkt/data/2024-01-02",
    ]
