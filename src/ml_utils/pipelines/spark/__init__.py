from typing import Any

from .preprocessing import PySparkPreprocessingPipeline

__all__ = ["ConstantImputer", "NoOpTransformer", "PySparkPreprocessingPipeline"]

_IMPUTER_EXPORTS = ("ConstantImputer", "NoOpTransformer")


def __getattr__(name: str) -> Any:
    # The imputers subclass pyspark classes, so pyspark is only imported on access.
    if name in _IMPUTER_EXPORTS:
        from . import imputer

        return getattr(imputer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
