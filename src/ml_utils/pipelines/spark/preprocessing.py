from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ml_utils.gcp.storage import GCSHelper, parse_gcs_path

if TYPE_CHECKING:
    from pyspark.ml import Transformer
    from pyspark.sql import DataFrame

logger = logging.getLogger(__name__)

PIPELINE_MODEL_DIR = "pipeline_model"
METADATA_FILE_NAME = "metadata.json"


def _is_gcs_uri(path: str) -> bool:
    return path.startswith("gs://")


def _join_path(base: str, name: str) -> str:
    """Append ``name`` to a local path or URI, keeping any URI scheme intact."""
    return f"{base.rstrip('/')}/{name}"


def _metadata_blob(gcs_path: str) -> tuple[str, str]:
    """Return the bucket and blob name of the metadata file under ``gcs_path``."""
    bucket_name, prefix = parse_gcs_path(gcs_path)
    prefix = prefix.rstrip("/")
    blob_name = f"{prefix}/{METADATA_FILE_NAME}" if prefix else METADATA_FILE_NAME
    return bucket_name, blob_name


def _write_metadata(metadata: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(metadata), encoding="utf-8")


def _read_metadata(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


class PySparkPreprocessingPipeline:
    """Impute, index, and assemble feature columns of a Spark DataFrame.

    String feature columns are imputed with ``categorical_default`` and indexed with
    a ``StringIndexer``; the remaining feature columns are imputed with
    ``numerical_default``. All features are assembled into ``feature_column`` as an
    array. In the transformed frame, categorical columns hold their index, with the
    ``categorical_default`` category replaced by ``numerical_default``.

    Args:
        feature_names: Feature column names.
        feature_column: Name of the output feature array column.
        numerical_default: Fill value for missing numerical features.
        categorical_default: Fill value for missing categorical features.
    """

    def __init__(
        self,
        feature_names: list[str],
        feature_column: str = "features",
        numerical_default: int | float = -9999,
        categorical_default: str = "unknown",
    ) -> None:
        self.feature_names = feature_names
        self.feature_column = feature_column
        self.numerical_default = numerical_default
        self.categorical_default = categorical_default
        self.pipeline_model: Any = None
        self.metadata = self._initial_metadata()

    def _initial_metadata(self) -> dict[str, Any]:
        return {
            "categorical_imputer_index": None,
            "string_indexer_index": None,
            "numerical_imputer_index": None,
            "feature_names": self.feature_names,
            "feature_column": self.feature_column,
            "numerical_default": self.numerical_default,
            "categorical_default": self.categorical_default,
            "categorical_mappings": {},
        }

    def _get_stages(self, spark_df: DataFrame) -> list[Transformer]:
        """Build the pipeline stages for the feature column types of ``spark_df``."""
        from pyspark.ml.feature import StringIndexer

        from ml_utils.pipelines.spark.imputer import ConstantImputer

        categorical_columns = [
            name
            for name, dtype in spark_df.dtypes
            if name in self.feature_names and dtype.startswith("string")
        ]
        numerical_columns = [
            name
            for name, _ in spark_df.dtypes
            if name in self.feature_names and name not in categorical_columns
        ]

        stages: list[Any] = []
        if categorical_columns:
            self.metadata["categorical_imputer_index"] = len(stages)
            stages.append(
                ConstantImputer(
                    inputCols=categorical_columns,
                    defaultValue=self.categorical_default,
                )
            )
            self.metadata["string_indexer_index"] = len(stages)
            stages.append(
                StringIndexer(
                    inputCols=categorical_columns,
                    outputCols=[f"{col}_indexed" for col in categorical_columns],
                    handleInvalid="keep",
                )
            )

        if numerical_columns:
            self.metadata["numerical_imputer_index"] = len(stages)
            stages.append(
                ConstantImputer(
                    inputCols=numerical_columns,
                    defaultValue=self.numerical_default,
                )
            )
        return stages

    def _string_indexer(self) -> Any:
        """Return the fitted StringIndexer stage, or ``None`` without categoricals."""
        index = self.metadata["string_indexer_index"]
        return None if index is None else self.pipeline_model.stages[index]

    def _extract_categorical_mappings(self) -> None:
        """Store each categorical column's ``category -> index`` mapping."""
        string_indexer = self._string_indexer()
        if string_indexer is None:
            return
        for col, labels in zip(
            string_indexer.getInputCols(), string_indexer.labelsArray, strict=True
        ):
            self.metadata["categorical_mappings"][col] = {
                label: (
                    index
                    if label != self.categorical_default
                    else self.numerical_default
                )
                for index, label in enumerate(labels)
            }

    def fit(self, spark_df: DataFrame) -> PySparkPreprocessingPipeline:
        """Fit the preprocessing pipeline on ``spark_df``."""
        from pyspark.ml import Pipeline

        self.metadata = self._initial_metadata()
        pipeline = Pipeline(stages=self._get_stages(spark_df))
        self.pipeline_model = pipeline.fit(spark_df)
        self._extract_categorical_mappings()
        return self

    def transform(self, spark_df: DataFrame) -> DataFrame:
        """Return ``spark_df`` with processed features and the feature array column."""
        from pyspark.ml.feature import VectorAssembler
        from pyspark.ml.functions import vector_to_array
        from pyspark.sql import functions as F

        if self.pipeline_model is None:
            raise ValueError(
                "Pipeline model is not fitted. Call 'fit' before 'transform'."
            )

        original_columns = list(spark_df.columns)
        spark_df = self.pipeline_model.transform(spark_df)

        string_indexer = self._string_indexer()
        if string_indexer is not None:
            input_columns = string_indexer.getInputCols()
            output_columns = string_indexer.getOutputCols()

            # Encode the imputed "missing" category with the numerical default.
            for output_column, labels in zip(
                output_columns, string_indexer.labelsArray, strict=True
            ):
                if self.categorical_default in labels:
                    missing_index = list(labels).index(self.categorical_default)
                    spark_df = spark_df.withColumn(
                        output_column,
                        F.when(
                            F.col(output_column) == missing_index,
                            F.lit(self.numerical_default),
                        ).otherwise(F.col(output_column)),
                    )

            spark_df = spark_df.drop(*input_columns)
            for output_column, input_column in zip(
                output_columns, input_columns, strict=True
            ):
                spark_df = spark_df.withColumnRenamed(output_column, input_column)

        assembler = VectorAssembler(
            inputCols=self.feature_names, outputCol=self.feature_column
        )
        spark_df = assembler.transform(spark_df)
        spark_df = spark_df.withColumn(
            self.feature_column, vector_to_array(F.col(self.feature_column))
        )
        return spark_df.select(*original_columns, self.feature_column)

    def fit_transform(self, spark_df: DataFrame) -> DataFrame:
        """Fit the pipeline on ``spark_df`` and transform it."""
        return self.fit(spark_df).transform(spark_df)

    def save(self, save_path: str, storage_client: Any = None) -> None:
        """Save the fitted pipeline model and metadata under ``save_path``.

        ``save_path`` is a local directory or a ``gs://`` URI. ``storage_client``
        overrides the default GCS client used for ``gs://`` metadata.
        """
        if self.pipeline_model is None:
            raise ValueError(
                "Pipeline model is not fitted. Cannot save an unfitted pipeline."
            )
        save_path = str(save_path)
        self.pipeline_model.write().overwrite().save(
            _join_path(save_path, PIPELINE_MODEL_DIR)
        )
        if _is_gcs_uri(save_path):
            self._save_metadata_to_gcs(save_path, storage_client)
        else:
            _write_metadata(self.metadata, Path(save_path) / METADATA_FILE_NAME)
        logger.info("Saved preprocessing pipeline to %s", save_path)

    @classmethod
    def load(
        cls, load_path: str, storage_client: Any = None
    ) -> PySparkPreprocessingPipeline:
        """Load a pipeline saved with ``save`` from a local directory or GCS URI."""
        from pyspark.ml import PipelineModel

        load_path = str(load_path)
        if _is_gcs_uri(load_path):
            metadata = cls._load_metadata_from_gcs(load_path, storage_client)
        else:
            metadata_path = Path(load_path) / METADATA_FILE_NAME
            if not metadata_path.is_file():
                raise FileNotFoundError(f"Metadata file not found at {metadata_path}")
            metadata = _read_metadata(metadata_path)

        instance = cls(
            feature_names=metadata["feature_names"],
            feature_column=metadata["feature_column"],
            numerical_default=metadata["numerical_default"],
            categorical_default=metadata["categorical_default"],
        )
        instance.pipeline_model = PipelineModel.load(
            _join_path(load_path, PIPELINE_MODEL_DIR)
        )
        instance.metadata = metadata
        logger.info("Loaded preprocessing pipeline from %s", load_path)
        return instance

    def _save_metadata_to_gcs(self, gcs_path: str, storage_client: Any = None) -> None:
        """Upload the metadata file to ``gcs_path/metadata.json``."""
        bucket_name, blob_name = _metadata_blob(gcs_path)
        with tempfile.TemporaryDirectory() as tmp_dir:
            local_path = Path(tmp_dir) / METADATA_FILE_NAME
            _write_metadata(self.metadata, local_path)
            GCSHelper(bucket_name, client=storage_client).upload_file(
                local_path, blob_name
            )

    @staticmethod
    def _load_metadata_from_gcs(
        gcs_path: str, storage_client: Any = None
    ) -> dict[str, Any]:
        """Download and parse ``gcs_path/metadata.json``."""
        bucket_name, blob_name = _metadata_blob(gcs_path)
        with tempfile.TemporaryDirectory() as tmp_dir:
            local_path = Path(tmp_dir) / METADATA_FILE_NAME
            GCSHelper(bucket_name, client=storage_client).download_file(
                blob_name, local_path
            )
            return _read_metadata(local_path)
