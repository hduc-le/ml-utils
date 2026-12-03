from __future__ import annotations

import logging
import pickle
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_string_dtype

from ml_utils.trainer.base import Dataset
from ml_utils.trainer.constants import get_default_lgbm_params

logger = logging.getLogger(__name__)

MetricsFn = Callable[..., dict[str, float]]

FEATURE_IMPORTANCE_TYPES = ("shap", "lgbm")
SHAP_SAMPLE_SIZE = 10_000
SUMMARY_COLUMNS = [
    "Turn",
    "Start Num Features",
    "End Num Features",
    "Start Num Cat Features",
    "End Num Cat Features",
    "Best Iter",
]


def _get_shap_importance(
    model: Any,
    X_valid: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return mean absolute SHAP scores per feature (descending) and SHAP values."""
    import shap

    shap_values = shap.TreeExplainer(model).shap_values(X_valid)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    elif np.ndim(shap_values) == 3:
        shap_values = shap_values[:, :, 0]

    feature_names = model.feature_name()
    importance = pd.DataFrame(
        {"feature": feature_names, "score": np.abs(shap_values).mean(axis=0)}
    ).sort_values(by="score", ascending=False)
    return importance, shap_values


def _get_feature_importance(model: Any, importance_type: str) -> pd.DataFrame:
    """Return LightGBM feature importance scores per feature (descending)."""
    return pd.DataFrame(
        {
            "feature": model.feature_name(),
            "score": model.feature_importance(importance_type=importance_type),
        }
    ).sort_values(by="score", ascending=False)


class LGBMFeatureSelector:
    """Iterative feature selection for a binary LightGBM classifier.

    Each turn trains a model on the current features, records metrics on the
    train, validation, and test sets, then drops the ``drop_perc`` share of
    least important features. Selection stops once fewer than ``min_features``
    features remain. Every turn is logged to MLflow.

    Args:
        lgbm_params: LightGBM training parameters. Defaults to a copy of
            ``DEFAULT_LGBM_PARAMS``.
        train_set: Training ``(features, labels)``.
        eval_set: Validation ``(features, labels)``.
        test_set: Test ``(features, labels)``.
        feature_columns: Feature names to start from. Defaults to all training
            columns.
        categorical_columns: Categorical feature names. Defaults to the string
            columns of the training set. Categories are learned from the training
            set; values unseen there become missing in validation and test data.
        target_column: Label name used when labels are numpy arrays.
        feature_importance_type: ``"shap"`` or ``"lgbm"`` (gain).
        drop_perc: Share of features removed after each turn (at least one).
        min_features: Selection stops below this number of features.
        primary_metric: Metric suffix highlighted in the notebook summary.
        compute_metrics: ``(y_true, y_pred, prefix=...) -> dict`` metric function.
            Defaults to ``default_compute_metrics``.
        run_name: MLflow run name.
        experiment_name: MLflow experiment name.
        tracking_uri: MLflow tracking URI.
        disable_display: Skip rendering the running summary after each turn.
        mlflow_client: Object exposing the ``mlflow`` module API. Imported lazily
            when omitted.
        lgb_module: Replacement for the lazily imported ``lightgbm`` module.
    """

    def __init__(
        self,
        lgbm_params: dict[str, Any] | None = None,
        train_set: Dataset | None = None,
        eval_set: Dataset | None = None,
        test_set: Dataset | None = None,
        feature_columns: list[str] | None = None,
        categorical_columns: list[str] | None = None,
        target_column: str = "label",
        feature_importance_type: str = "shap",
        drop_perc: float = 0.05,
        min_features: int = 30,
        primary_metric: str = "AUC",
        compute_metrics: MetricsFn | None = None,
        run_name: str | None = None,
        experiment_name: str | None = None,
        tracking_uri: str | None = None,
        disable_display: bool = False,
        *,
        mlflow_client: Any = None,
        lgb_module: Any = None,
    ) -> None:
        if train_set is None or eval_set is None or test_set is None:
            raise ValueError("train_set, eval_set and test_set are all required.")
        if feature_importance_type not in FEATURE_IMPORTANCE_TYPES:
            raise ValueError(
                "Invalid feature importance type. Must be 'shap' or 'lgbm'."
            )
        if min_features < 1:
            raise ValueError(f"min_features must be >= 1, got {min_features}.")
        if not 0.0 < drop_perc < 1.0:
            raise ValueError(
                f"drop_perc must be strictly between 0 and 1, got {drop_perc}."
            )

        self.lgbm_params = (
            dict(lgbm_params) if lgbm_params is not None else get_default_lgbm_params()
        )
        self.target_column = target_column
        self.feature_importance_type = feature_importance_type
        self.drop_perc = drop_perc
        self.min_features = min_features
        self._mlflow_client = mlflow_client
        self._lgb_module = lgb_module

        train_data, self.train_label = self._to_pandas(*train_set, feature_columns)
        valid_data, self.valid_label = self._to_pandas(*eval_set, feature_columns)
        test_data, self.test_label = self._to_pandas(*test_set, feature_columns)

        self.feature_columns = (
            list(feature_columns)
            if feature_columns is not None
            else train_data.columns.tolist()
        )
        self.categorical_columns = (
            list(categorical_columns)
            if categorical_columns is not None
            else [
                c for c in self.feature_columns if is_string_dtype(train_data[c].dtype)
            ]
        )
        self._categories: dict[str, pd.Index] = {
            col: train_data[col].astype("category").cat.categories
            for col in self.categorical_columns
        }
        self.train_data = self._apply_categories(train_data)
        self.valid_data = self._apply_categories(valid_data)
        self.test_data = self._apply_categories(test_data)

        self.run_name = run_name
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self._init_mlflow()

        self.primary_metric = primary_metric
        self.compute_metrics: MetricsFn = (
            compute_metrics
            if compute_metrics is not None
            else self.default_compute_metrics
        )
        self.metadata: dict[str, Any] = {}
        self.summary = pd.DataFrame(columns=SUMMARY_COLUMNS)
        self._disable_display = disable_display

    @property
    def _mlflow(self) -> Any:
        if self._mlflow_client is None:
            import mlflow

            self._mlflow_client = mlflow
        return self._mlflow_client

    @property
    def _lgb(self) -> Any:
        if self._lgb_module is None:
            import lightgbm

            self._lgb_module = lightgbm
        return self._lgb_module

    def _init_mlflow(self) -> None:
        """Configure the MLflow tracking URI and experiment when provided."""
        if self.tracking_uri is None and self.experiment_name is None:
            return
        mlflow = self._mlflow
        if self.tracking_uri is not None:
            logger.info("MLflow tracking URI: %s", self.tracking_uri)
            mlflow.set_tracking_uri(self.tracking_uri)
        if self.experiment_name is not None:
            logger.info("MLflow experiment name: %s", self.experiment_name)
            if mlflow.get_experiment_by_name(self.experiment_name) is None:
                mlflow.create_experiment(self.experiment_name)
            mlflow.set_experiment(self.experiment_name)

    def _to_pandas(
        self, data: Any, label: Any, feature_columns: list[str] | None
    ) -> tuple[pd.DataFrame, pd.Series]:
        if isinstance(data, np.ndarray):
            data = pd.DataFrame(data, columns=feature_columns)
        if isinstance(label, np.ndarray):
            label = pd.Series(label, name=self.target_column)
        return data, label

    def _apply_categories(self, data: pd.DataFrame) -> pd.DataFrame:
        """Cast categorical columns to the categories learned from the training set."""
        if not self._categories:
            return data
        data = data.copy()
        for col, categories in self._categories.items():
            # get_indexer returns -1 (missing) for values absent from the training set.
            data[col] = pd.Categorical.from_codes(
                categories.get_indexer(data[col]), categories=categories
            )
        return data

    @staticmethod
    def default_compute_metrics(
        true: Any, preds: Any, prefix: str = ""
    ) -> dict[str, float]:
        """Compute ROC AUC, PR AUC, and log loss keyed by ``{prefix}_<metric>``."""
        from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

        return {
            f"{prefix}_AUC": float(roc_auc_score(true, preds)),
            f"{prefix}_AUC_PR": float(average_precision_score(true, preds)),
            f"{prefix}_Log_Loss": float(log_loss(true, preds)),
        }

    def _log_df_to_mlflow(self, df: pd.DataFrame, name: str) -> None:
        """Log a DataFrame as a CSV artifact to MLflow."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / f"{name}.csv"
            df.to_csv(file_path, index=False)
            self._mlflow.log_artifact(str(file_path))
        logger.info("Logged %s.csv to MLflow", name)

    def train_model(
        self, features: list[str], verbose_eval: int = 50
    ) -> tuple[Any, int, np.ndarray, np.ndarray, np.ndarray]:
        """Train a LightGBM booster on ``features``.

        Returns the booster, its best iteration, and its predictions on the train,
        validation, and test sets.
        """
        lgb = self._lgb
        cat_features: list[str] | str = (
            [f for f in features if f in self.categorical_columns]
            if self.categorical_columns
            else "auto"
        )

        train_dataset = lgb.Dataset(
            self.train_data[features],
            label=self.train_label,
            categorical_feature=cat_features,
        )
        valid_dataset = lgb.Dataset(
            self.valid_data[features],
            label=self.valid_label,
            categorical_feature=cat_features,
            reference=train_dataset,
        )
        model = lgb.train(
            self.lgbm_params,
            train_dataset,
            valid_sets=[train_dataset, valid_dataset],
            callbacks=[lgb.log_evaluation(verbose_eval, show_stdv=True)],
        )

        best_iter = model.best_iteration
        train_preds = model.predict(self.train_data[features], num_iteration=best_iter)
        valid_preds = model.predict(self.valid_data[features], num_iteration=best_iter)
        test_preds = model.predict(self.test_data[features], num_iteration=best_iter)
        return model, best_iter, train_preds, valid_preds, test_preds

    def _feature_importance(self, model: Any, features: list[str]) -> pd.DataFrame:
        if self.feature_importance_type == "lgbm":
            return _get_feature_importance(model, importance_type="gain")
        sample = self.valid_data[features]
        if len(sample) > SHAP_SAMPLE_SIZE:
            sample = sample.sample(SHAP_SAMPLE_SIZE)
        importance, _ = _get_shap_importance(model, sample)
        return importance

    def _run_turn(
        self, turn: int, features: list[str], **train_kwargs: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Train on ``features`` and return the turn's summary row and metadata."""
        model, best_iter, train_preds, valid_preds, test_preds = self.train_model(
            features, **train_kwargs
        )
        self._mlflow.lightgbm.log_model(model, f"model_{turn}")

        train_metrics = self.compute_metrics(
            self.train_label, train_preds, prefix="Train"
        )
        valid_metrics = self.compute_metrics(
            self.valid_label, valid_preds, prefix="Valid"
        )
        test_metrics = self.compute_metrics(self.test_label, test_preds, prefix="Test")

        importance = self._feature_importance(model, features)
        num_to_drop = max(int(len(features) * self.drop_perc), 1)
        end_features = importance["feature"].iloc[:-num_to_drop].tolist()
        start_cat_features = [f for f in features if f in self.categorical_columns]
        end_cat_features = [f for f in end_features if f in self.categorical_columns]

        summary_row = {
            "Turn": turn,
            "Start Num Features": len(features),
            "End Num Features": len(end_features),
            "Start Num Cat Features": len(start_cat_features),
            "End Num Cat Features": len(end_cat_features),
            "Best Iter": best_iter,
            **train_metrics,
            **valid_metrics,
            **test_metrics,
        }
        metadata_entry = {
            "turn": turn,
            "features_start": list(features),
            "features_end": end_features,
            "num_features_start": len(features),
            "num_features_end": len(end_features),
            "cat_features_start": start_cat_features,
            "cat_features_end": end_cat_features,
            "num_cat_feature_start": len(start_cat_features),
            "num_cat_feature_end": len(end_cat_features),
            "train_metrics": train_metrics,
            "valid_metrics": valid_metrics,
            "test_metrics": test_metrics,
            "best_iter": best_iter,
        }
        return summary_row, metadata_entry

    def _display_summary(self) -> None:
        """Render the running summary in a notebook, or log its latest row."""
        if self._disable_display:
            return
        try:
            from IPython.display import clear_output, display
        except ImportError:
            latest = self.summary.tail(1).to_dict(orient="records")
            logger.info("Feature selection summary: %s", latest)
            return

        styled = self.summary.style.background_gradient(
            axis=0, cmap="BuGn", subset="Best Iter"
        )
        for cmap, split in (("BuPu", "Train"), ("GnBu", "Valid"), ("PuBu", "Test")):
            styled = styled.background_gradient(
                axis=0, cmap=cmap, subset=f"{split}_{self.primary_metric}"
            )
        clear_output()
        display(styled)

    def run(
        self, output_dir: str | Path = "fsel_output", **kwargs: Any
    ) -> pd.DataFrame:
        """Run feature selection and return the per-turn summary.

        Metadata is pickled to ``output_dir/metadata.pkl`` after every turn.
        ``kwargs`` are forwarded to ``train_model``.
        """
        mlflow = self._mlflow
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        current_features = list(self.feature_columns)
        summary_rows: list[dict[str, Any]] = []
        turn_logs: list[dict[str, Any]] = []
        self.summary = pd.DataFrame(columns=SUMMARY_COLUMNS)
        self.metadata = {"turn_logs": turn_logs}

        with mlflow.start_run(run_name=self.run_name):
            while len(current_features) >= self.min_features:
                turn = len(turn_logs)
                summary_row, metadata_entry = self._run_turn(
                    turn, current_features, **kwargs
                )
                current_features = metadata_entry["features_end"]
                summary_rows.append(summary_row)
                turn_logs.append(metadata_entry)

                self.summary = pd.DataFrame(summary_rows).fillna(-1)
                self._display_summary()
                self.save_metadata(output_path / "metadata.pkl")
                mlflow.log_dict(metadata_entry, f"metadata_{turn}.json")

            mlflow.log_dict(self.metadata, "metadata.json")
            self._log_df_to_mlflow(self.summary, "summary")

        return self.summary

    def save_metadata(self, metadata_path: str | Path) -> None:
        """Pickle the per-turn metadata (feature sets and metrics)."""
        with Path(metadata_path).open("wb") as file:
            pickle.dump(self.metadata, file)

    @classmethod
    def load_metadata(cls, path: str | Path) -> Any:
        """Load metadata previously written by ``save_metadata``."""
        with Path(path).open("rb") as file:
            return pickle.load(file)
