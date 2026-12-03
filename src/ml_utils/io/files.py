from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from ml_utils.gcp.storage import parse_gcs_path

logger = logging.getLogger(__name__)


def read_yaml(file_path: str | Path, storage_client: Any = None) -> Any:
    """Load a YAML file from a local path or a ``gs://`` URI."""
    path_str = str(file_path)
    if path_str.startswith("gs://"):
        bucket_name, blob_name = parse_gcs_path(path_str)
        if not blob_name:
            raise ValueError(f"GCS YAML path must include a blob name: '{path_str}'.")
        if storage_client is None:
            from google.cloud import storage

            storage_client = storage.Client()
        blob = storage_client.bucket(bucket_name).blob(blob_name)
        yaml_content = blob.download_as_text()
    else:
        local_path = Path(file_path)
        if not local_path.is_file():
            raise FileNotFoundError(f"Local YAML file '{local_path}' does not exist.")
        yaml_content = local_path.read_text(encoding="utf-8")

    return yaml.safe_load(yaml_content)


def read_sql(file_path: str | Path, encoding: str = "utf-8") -> str:
    """Read a local SQL file and return its contents."""
    local_path = Path(file_path)
    if not local_path.is_file():
        raise FileNotFoundError(f"SQL file '{local_path}' does not exist.")
    return local_path.read_text(encoding=encoding)
