from __future__ import annotations

from typing import TYPE_CHECKING

from pyspark import keyword_only
from pyspark.ml import Transformer
from pyspark.ml.param.shared import Param
from pyspark.ml.util import DefaultParamsReadable, DefaultParamsWritable

if TYPE_CHECKING:
    from pyspark.sql import DataFrame


class NoOpTransformer(Transformer, DefaultParamsReadable, DefaultParamsWritable):
    """Transformer that returns the dataset unchanged.

    Declares the ``inputCols`` and ``defaultValue`` params for subclasses to use.
    """

    def __init__(self) -> None:
        super().__init__()
        self.inputCols = Param(self, "inputCols", "List of columns to process")
        self.defaultValue = Param(
            self,
            "defaultValue",
            "Default value for imputation or other operations",
        )

    def getInputCols(self) -> list[str] | None:
        """Return the input columns; always ``None`` for the no-op transformer."""
        return None

    def getDefaultValue(self) -> str | int | float | None:
        """Return the default value; always ``None`` for the no-op transformer."""
        return None

    def _transform(self, dataset: DataFrame) -> DataFrame:
        return dataset


class ConstantImputer(NoOpTransformer):
    """Fill missing values of ``inputCols`` with the constant ``defaultValue``.

    Acts as a no-op when ``inputCols`` is empty or ``defaultValue`` is unset.
    """

    @keyword_only
    def __init__(
        self,
        inputCols: list[str] | None = None,
        defaultValue: str | int | float | None = None,
    ) -> None:
        super().__init__()
        self._setDefault(inputCols=None, defaultValue=None)
        self._set(**self._input_kwargs)

    def getInputCols(self) -> list[str] | None:
        return self.getOrDefault(self.inputCols)

    def getDefaultValue(self) -> str | int | float | None:
        return self.getOrDefault(self.defaultValue)

    def _transform(self, dataset: DataFrame) -> DataFrame:
        input_cols = self.getInputCols()
        default_value = self.getDefaultValue()
        if not input_cols or default_value is None:
            return super()._transform(dataset)
        return dataset.fillna(default_value, subset=input_cols)
