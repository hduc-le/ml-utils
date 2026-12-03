from __future__ import annotations

import functools
import importlib
import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

import ml_utils.pipelines.spark as spark_package
from ml_utils.pipelines.spark import PySparkPreprocessingPipeline

IMPUTER_MODULE = "ml_utils.pipelines.spark.imputer"


def fake_keyword_only(func: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        if args:
            raise TypeError(f"Method {func.__name__} forces keyword arguments.")
        self._input_kwargs = kwargs
        return func(self, **kwargs)

    return wrapper


class FakeParam:
    def __init__(self, parent: Any, name: str, doc: str) -> None:
        self.parent = parent
        self.name = name
        self.doc = doc


class FakeTransformer:
    """Minimal stand-in for ``pyspark.ml.Transformer`` param handling."""

    def __init__(self) -> None:
        self._paramMap: dict[FakeParam, Any] = {}
        self._defaultParamMap: dict[FakeParam, Any] = {}

    def _set(self, **kwargs: Any) -> FakeTransformer:
        for name, value in kwargs.items():
            self._paramMap[getattr(self, name)] = value
        return self

    def _setDefault(self, **kwargs: Any) -> FakeTransformer:
        for name, value in kwargs.items():
            self._defaultParamMap[getattr(self, name)] = value
        return self

    def getOrDefault(self, param: FakeParam) -> Any:
        if param in self._paramMap:
            return self._paramMap[param]
        return self._defaultParamMap[param]

    def transform(self, dataset: Any) -> Any:
        return self._transform(dataset)


class FakeStringIndexer:
    labels_by_column: dict[str, tuple[str, ...]] = {}

    def __init__(
        self, inputCols: list[str], outputCols: list[str], handleInvalid: str
    ) -> None:
        self.inputCols = inputCols
        self.outputCols = outputCols
        self.handleInvalid = handleInvalid

    def getInputCols(self) -> list[str]:
        return self.inputCols

    def getOutputCols(self) -> list[str]:
        return self.outputCols

    @property
    def labelsArray(self) -> list[tuple[str, ...]]:
        return [self.labels_by_column[col] for col in self.inputCols]


class FakeVectorAssembler:
    def __init__(self, inputCols: list[str], outputCol: str) -> None:
        self.inputCols = inputCols
        self.outputCol = outputCol

    def transform(self, spark_df: FakeSparkFrame) -> FakeSparkFrame:
        return spark_df._record("assemble", tuple(self.inputCols), self.outputCol)


class FakePipeline:
    def __init__(self, stages: list[Any]) -> None:
        self.stages = stages

    def fit(self, spark_df: Any) -> MagicMock:
        model = MagicMock(name="pipeline_model")
        model.stages = self.stages
        model.transform.side_effect = lambda df: df
        return model


class FakeSparkFrame:
    """Records the DataFrame operations applied to it."""

    def __init__(self, dtypes: list[tuple[str, str]]) -> None:
        self.dtypes = dtypes
        self.columns = [name for name, _ in dtypes]
        self.operations: list[tuple[Any, ...]] = []

    def _record(self, *operation: Any) -> FakeSparkFrame:
        self.operations.append(operation)
        return self

    def fillna(self, value: Any, subset: list[str] | None = None) -> FakeSparkFrame:
        return self._record("fillna", value, tuple(subset or ()))

    def withColumn(self, name: str, column: Any) -> FakeSparkFrame:
        return self._record("withColumn", name)

    def withColumnRenamed(self, existing: str, new: str) -> FakeSparkFrame:
        return self._record("withColumnRenamed", existing, new)

    def drop(self, *columns: str) -> FakeSparkFrame:
        return self._record("drop", *columns)

    def select(self, *columns: str) -> FakeSparkFrame:
        return self._record("select", *columns)


@pytest.fixture
def spark(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """Install stub ``pyspark`` modules and import the imputers against them."""
    stubs = {
        "pyspark": {"keyword_only": fake_keyword_only},
        "pyspark.ml": {
            "Transformer": FakeTransformer,
            "Pipeline": FakePipeline,
            "PipelineModel": MagicMock(name="PipelineModel"),
        },
        "pyspark.ml.feature": {
            "StringIndexer": FakeStringIndexer,
            "VectorAssembler": FakeVectorAssembler,
        },
        "pyspark.ml.functions": {"vector_to_array": MagicMock(name="vector_to_array")},
        "pyspark.ml.param": {},
        "pyspark.ml.param.shared": {"Param": FakeParam},
        "pyspark.ml.util": {
            "DefaultParamsReadable": type("DefaultParamsReadable", (), {}),
            "DefaultParamsWritable": type("DefaultParamsWritable", (), {}),
        },
        "pyspark.sql": {"functions": MagicMock(name="functions")},
    }
    for name, attributes in stubs.items():
        module = ModuleType(name)
        for attribute, value in attributes.items():
            setattr(module, attribute, value)
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.delitem(sys.modules, IMPUTER_MODULE, raising=False)
    monkeypatch.delattr(spark_package, "imputer", raising=False)
    monkeypatch.setattr(FakeStringIndexer, "labels_by_column", {})
    try:
        yield SimpleNamespace(
            imputer=importlib.import_module(IMPUTER_MODULE),
            pipeline_model_cls=stubs["pyspark.ml"]["PipelineModel"],
        )
    finally:
        # Drop the module bound to the stubs so it is never reused outside the test.
        sys.modules.pop(IMPUTER_MODULE, None)
        if "imputer" in vars(spark_package):
            delattr(spark_package, "imputer")


def make_frame() -> FakeSparkFrame:
    return FakeSparkFrame(
        [("age", "int"), ("city", "string"), ("income", "double"), ("label", "int")]
    )


def test_spark_package_import_does_not_load_pyspark() -> None:
    code = (
        "import sys, ml_utils.pipelines.spark as spark; "
        "print(spark.PySparkPreprocessingPipeline.__name__, 'pyspark' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["PySparkPreprocessingPipeline", "False"]


def test_imputer_exports_resolve_lazily(spark: SimpleNamespace) -> None:
    assert spark_package.ConstantImputer is spark.imputer.ConstantImputer
    assert spark_package.NoOpTransformer is spark.imputer.NoOpTransformer
    with pytest.raises(AttributeError, match="no attribute 'Missing'"):
        _ = spark_package.Missing


def test_constant_imputer_fills_or_falls_back_to_noop(spark: SimpleNamespace) -> None:
    frame = make_frame()

    imputer = spark.imputer.ConstantImputer(
        inputCols=["age", "income"], defaultValue=-1
    )
    assert imputer.getInputCols() == ["age", "income"]
    assert imputer.getDefaultValue() == -1
    assert imputer.transform(frame) is frame
    assert frame.operations == [("fillna", -1, ("age", "income"))]

    for noop in (
        spark.imputer.ConstantImputer(),
        spark.imputer.ConstantImputer(inputCols=["age"]),
        spark.imputer.ConstantImputer(defaultValue="unknown"),
        spark.imputer.ConstantImputer(inputCols=[], defaultValue=0),
        spark.imputer.NoOpTransformer(),
    ):
        untouched = make_frame()
        assert noop.transform(untouched) is untouched
        assert untouched.operations == []

    base = spark.imputer.NoOpTransformer()
    assert base.getInputCols() is None
    assert base.getDefaultValue() is None


def test_fit_builds_stages_and_categorical_mappings(spark: SimpleNamespace) -> None:
    FakeStringIndexer.labels_by_column = {"city": ("hanoi", "unknown", "hcm")}
    pipeline = PySparkPreprocessingPipeline(feature_names=["age", "city", "income"])

    assert pipeline.fit(make_frame()) is pipeline

    cat_imputer, indexer, num_imputer = pipeline.pipeline_model.stages
    assert isinstance(cat_imputer, spark.imputer.ConstantImputer)
    assert cat_imputer.getInputCols() == ["city"]
    assert cat_imputer.getDefaultValue() == "unknown"
    assert indexer.getOutputCols() == ["city_indexed"]
    assert indexer.handleInvalid == "keep"
    assert num_imputer.getInputCols() == ["age", "income"]
    assert num_imputer.getDefaultValue() == -9999

    assert pipeline.metadata["categorical_imputer_index"] == 0
    assert pipeline.metadata["string_indexer_index"] == 1
    assert pipeline.metadata["numerical_imputer_index"] == 2
    assert pipeline.metadata["categorical_mappings"] == {
        "city": {"hanoi": 0, "unknown": -9999, "hcm": 2}
    }

    # Refitting on numeric-only features drops the stale categorical state.
    numeric = PySparkPreprocessingPipeline(feature_names=["age", "income"])
    numeric.metadata = pipeline.metadata
    numeric.fit(make_frame())
    assert numeric.metadata["string_indexer_index"] is None
    assert numeric.metadata["numerical_imputer_index"] == 0
    assert numeric.metadata["categorical_mappings"] == {}
    assert len(numeric.pipeline_model.stages) == 1


def test_transform_restores_columns_and_requires_fit(spark: SimpleNamespace) -> None:
    FakeStringIndexer.labels_by_column = {"city": ("hanoi", "unknown", "hcm")}
    pipeline = PySparkPreprocessingPipeline(feature_names=["age", "city", "income"])

    with pytest.raises(ValueError, match="not fitted"):
        pipeline.transform(make_frame())

    frame = make_frame()
    assert pipeline.fit_transform(frame) is frame
    assert frame.operations == [
        ("withColumn", "city_indexed"),
        ("drop", "city"),
        ("withColumnRenamed", "city_indexed", "city"),
        ("assemble", ("age", "city", "income"), "features"),
        ("withColumn", "features"),
        ("select", "age", "city", "income", "label", "features"),
    ]

    FakeStringIndexer.labels_by_column = {"city": ("hanoi", "hcm")}
    frame = make_frame()
    pipeline.fit_transform(frame)
    assert ("withColumn", "city_indexed") not in frame.operations


def test_save_and_load_local_metadata(spark: SimpleNamespace, tmp_path: Path) -> None:
    FakeStringIndexer.labels_by_column = {"city": ("hanoi", "unknown")}
    pipeline = PySparkPreprocessingPipeline(
        feature_names=["age", "city"], feature_column="vec", numerical_default=-1
    )
    with pytest.raises(ValueError, match="unfitted"):
        pipeline.save(str(tmp_path))

    pipeline.fit(make_frame())
    pipeline.save(str(tmp_path))

    writer = pipeline.pipeline_model.write.return_value.overwrite.return_value
    writer.save.assert_called_once_with(f"{tmp_path}/pipeline_model")
    assert json.loads((tmp_path / "metadata.json").read_text()) == pipeline.metadata

    loaded = PySparkPreprocessingPipeline.load(str(tmp_path))
    spark.pipeline_model_cls.load.assert_called_once_with(f"{tmp_path}/pipeline_model")
    assert loaded.pipeline_model is spark.pipeline_model_cls.load.return_value
    assert loaded.metadata == pipeline.metadata
    assert loaded.feature_names == ["age", "city"]
    assert loaded.feature_column == "vec"
    assert loaded.numerical_default == -1

    with pytest.raises(FileNotFoundError, match="Metadata file not found"):
        PySparkPreprocessingPipeline.load(str(tmp_path / "missing"))


def test_save_and_load_gcs_metadata_use_temp_files(spark: SimpleNamespace) -> None:
    FakeStringIndexer.labels_by_column = {"city": ("hanoi", "unknown")}
    pipeline = PySparkPreprocessingPipeline(feature_names=["age", "city"])
    pipeline.fit(make_frame())

    storage_client = MagicMock()
    blob = storage_client.bucket.return_value.blob.return_value
    uploaded: dict[str, Any] = {}

    def upload(path: str) -> None:
        uploaded["path"] = Path(path)
        uploaded["payload"] = Path(path).read_text()

    blob.upload_from_filename.side_effect = upload
    blob.download_to_filename.side_effect = lambda path: Path(path).write_text(
        uploaded["payload"]
    )

    pipeline.save("gs://bkt/pipelines/v1/", storage_client=storage_client)

    writer = pipeline.pipeline_model.write.return_value.overwrite.return_value
    writer.save.assert_called_once_with("gs://bkt/pipelines/v1/pipeline_model")
    storage_client.bucket.assert_called_with("bkt")
    storage_client.bucket.return_value.blob.assert_called_with(
        "pipelines/v1/metadata.json"
    )
    assert json.loads(uploaded["payload"]) == pipeline.metadata
    assert not uploaded["path"].parent.exists()

    loaded = PySparkPreprocessingPipeline.load(
        "gs://bkt/pipelines/v1", storage_client=storage_client
    )
    spark.pipeline_model_cls.load.assert_called_once_with(
        "gs://bkt/pipelines/v1/pipeline_model"
    )
    assert loaded.metadata == pipeline.metadata
    downloaded_to = Path(blob.download_to_filename.call_args.args[0])
    assert not downloaded_to.parent.exists()

    def failing_upload(path: str) -> None:
        uploaded["path"] = Path(path)
        raise ConnectionError("upload failed")

    blob.upload_from_filename.side_effect = failing_upload
    with pytest.raises(ConnectionError, match="upload failed"):
        pipeline.save("gs://bkt/pipelines/v1", storage_client=storage_client)
    assert not uploaded["path"].parent.exists()
