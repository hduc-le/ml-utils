from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def parse_gcs_path(gcs_path: str) -> tuple[str, str]:
    """Parse a ``gs://bucket/path/to/blob`` URI into ``(bucket, blob_path)``."""
    if not gcs_path.startswith("gs://"):
        raise ValueError(f"Invalid GCS URI (must start with 'gs://'): '{gcs_path}'.")
    remainder = gcs_path[len("gs://") :]
    if not remainder or remainder.startswith("/"):
        raise ValueError(f"GCS URI is missing a bucket name: '{gcs_path}'.")
    parts = remainder.split("/", 1)
    bucket_name = parts[0]
    blob_path = parts[1] if len(parts) > 1 else ""
    return bucket_name, blob_path


def _default_storage_client(credentials_path: str | Path | None = None) -> Any:
    from google.cloud import storage

    if credentials_path is not None:
        from google.oauth2 import service_account

        credentials = service_account.Credentials.from_service_account_file(
            str(credentials_path)
        )
        return storage.Client(credentials=credentials)
    return storage.Client()


class GCSHelper:
    """Wrapper around the Google Cloud Storage client scoped to a single bucket."""

    def __init__(
        self,
        bucket_name: str,
        credentials_path: str | Path | None = None,
        client: Any = None,
    ) -> None:
        if not bucket_name:
            raise ValueError("bucket_name must be a non-empty string.")
        self.bucket_name = bucket_name
        self.client = (
            client if client is not None else _default_storage_client(credentials_path)
        )
        self.bucket = self.client.bucket(self.bucket_name)

    def upload_file(self, file_path: str | Path, destination_blob_name: str) -> str:
        """Upload a local file to the bucket and return its ``gs://`` URI."""
        local_path = Path(file_path)
        blob = self.bucket.blob(destination_blob_name)
        blob.upload_from_filename(str(local_path))
        uri = f"gs://{self.bucket_name}/{destination_blob_name}"
        logger.info("Uploaded %s to %s", local_path, uri)
        return uri

    def upload_from_string(
        self,
        content: str | bytes,
        destination_blob_name: str,
        content_type: str = "text/plain",
    ) -> str:
        """Upload in-memory content to the bucket and return its ``gs://`` URI."""
        blob = self.bucket.blob(destination_blob_name)
        blob.upload_from_string(content, content_type=content_type)
        uri = f"gs://{self.bucket_name}/{destination_blob_name}"
        logger.info("Uploaded content to %s", uri)
        return uri

    def download_file(
        self, source_blob_name: str, destination_file_name: str | Path
    ) -> Path:
        """Download a blob from the bucket to a local file path."""
        dest_path = Path(destination_file_name)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        blob = self.bucket.blob(source_blob_name)
        blob.download_to_filename(str(dest_path))
        logger.info(
            "Downloaded gs://%s/%s to %s", self.bucket_name, source_blob_name, dest_path
        )
        return dest_path

    def download_file_as_text(self, source_blob_name: str) -> str:
        """Download a blob from the bucket and return its decoded text content."""
        blob = self.bucket.blob(source_blob_name)
        return str(blob.download_as_text())

    def delete_blob(self, blob_name: str) -> None:
        """Delete a single blob from the bucket."""
        blob = self.bucket.blob(blob_name)
        blob.delete()
        logger.info("Deleted gs://%s/%s", self.bucket_name, blob_name)

    def delete_folder(self, folder_prefix: str) -> int:
        """Delete all blobs under ``folder_prefix`` and return the count deleted."""
        if not folder_prefix or not folder_prefix.strip("/"):
            raise ValueError(
                "folder_prefix must be a non-empty prefix (refusing to wipe bucket)."
            )
        deleted = 0
        for blob in self.bucket.list_blobs(prefix=folder_prefix):
            logger.info("Deleting gs://%s/%s", self.bucket_name, blob.name)
            blob.delete()
            deleted += 1
        logger.info(
            "Deleted %d blobs under gs://%s/%s",
            deleted,
            self.bucket_name,
            folder_prefix,
        )
        return deleted

    def list_blobs(self, prefix: str | None = None) -> list[str]:
        """List blob names in the bucket, optionally filtered by prefix."""
        return [blob.name for blob in self.bucket.list_blobs(prefix=prefix)]

    def file_exists(self, blob_name: str) -> bool:
        """Return True if the blob exists in the bucket."""
        return bool(self.bucket.blob(blob_name).exists())

    def get_latest_blob(self, prefix: str) -> str:
        """Return the ``gs://`` URI of the last blob (sorted) under ``prefix``."""
        names = sorted(self.list_blobs(prefix=prefix))
        if not names:
            raise FileNotFoundError(
                f"No blobs found under gs://{self.bucket_name}/{prefix}"
            )
        return f"gs://{self.bucket_name}/{names[-1]}"


def upload_from_filename(client: Any, local_path: str | Path, gcs_path: str) -> str:
    """Upload a local file to a full ``gs://bucket/blob`` URI."""
    bucket_name, blob_name = parse_gcs_path(gcs_path)
    if not blob_name:
        raise ValueError(f"Destination GCS URI must include a blob name: '{gcs_path}'.")
    return GCSHelper(bucket_name=bucket_name, client=client).upload_file(
        local_path, blob_name
    )


def download_file_from_gcs(client: Any, gcs_path: str, local_path: str | Path) -> Path:
    """Download a full ``gs://bucket/blob`` URI to a local file path."""
    bucket_name, blob_name = parse_gcs_path(gcs_path)
    if not blob_name:
        raise ValueError(f"Source GCS URI must include a blob name: '{gcs_path}'.")
    return GCSHelper(bucket_name=bucket_name, client=client).download_file(
        blob_name, local_path
    )


def gcs_get_last_file_name(storage_client: Any, gcs_bucket: str, gcs_path: str) -> str:
    """Return the ``gs://`` URI of the last blob (sorted) under ``gcs_path``."""
    return GCSHelper(bucket_name=gcs_bucket, client=storage_client).get_latest_blob(
        gcs_path
    )


def gcs_get_subdirs_from_directory(
    gcs_dir_path: str, storage_client: Any = None
) -> list[str]:
    """Return unique immediate subdirectory ``gs://`` URIs under ``gcs_dir_path``."""
    normalized = gcs_dir_path if gcs_dir_path.endswith("/") else f"{gcs_dir_path}/"
    bucket_name, prefix = parse_gcs_path(normalized)
    client = storage_client if storage_client is not None else _default_storage_client()
    bucket = client.bucket(bucket_name)

    subdirs: list[str] = []
    seen: set[str] = set()
    for blob in bucket.list_blobs(prefix=prefix):
        if not blob.name.startswith(prefix):
            continue
        relative = blob.name[len(prefix) :]
        parts = relative.split("/")
        if len(parts) > 1 and parts[0]:
            uri = f"gs://{bucket_name}/{prefix}{parts[0]}"
            if uri not in seen:
                seen.add(uri)
                subdirs.append(uri)
    return subdirs
