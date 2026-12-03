from __future__ import annotations

import abc
import logging
import pickle
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_utils.gcp.storage import GCSHelper, parse_gcs_path

logger = logging.getLogger(__name__)

Features = np.ndarray | pd.DataFrame
Target = np.ndarray | pd.Series | pd.DataFrame
Dataset = tuple[Features, Target]

MODEL_FILE_NAME = "model.pkl"
SHAP_SAMPLE_SIZE = 1_000


@dataclass(frozen=True)
class ProblemTypeKeys:
    BINARY: str = "binary"
    MULTICLASS: str = "multiclass"
    MULTILABEL: str = "multilabel"
    REGRESSION: str = "regression"


def _is_gcs_uri(path: str | Path) -> bool:
    return str(path).startswith("gs://")


def _parse_model_uri(path: str) -> tuple[str, str]:
    bucket_name, blob_name = parse_gcs_path(path)
    if not blob_name:
        raise ValueError(f"GCS model URI must include a blob name: '{path}'.")
    return bucket_name, blob_name


def _target_mean(y: pd.Series | pd.DataFrame) -> float:
    return float(np.mean(y.to_numpy()))


class BaseTrainer(abc.ABC):
    """Shared data handling, MLflow logging, and persistence for boosting trainers.

    Subclasses implement ``_fit_model`` and ``_log_model`` and may override
    ``_fit_preprocessing`` / ``_prepare_features`` to learn feature preprocessing on
    the training set and replay it on evaluation, test, and inference data.

    ``mlflow_client`` (an object exposing the ``mlflow`` module API) and
    ``storage_client`` (a ``google.cloud.storage.Client``) are imported or created
    lazily when omitted. Remaining keyword arguments are forwarded to the model.
    """

    default_experiment_name: str = "Default"

    def __init__(
        self,
        train_set: Dataset,
        eval_sets: Sequence[Dataset] | None,
        test_set: Dataset | None = None,
        feature_name: list[str] | None = None,
        categorical_name: list[str] | None = None,
        output_dir: str | Path = "/tmp/model_runs",
        *,
        mlflow_client: Any = None,
        storage_client: Any = None,
        **kwargs: Any,
    ) -> None:
        self._validate_data(*train_set)
        self.feature_name = self._get_feature_names(train_set[0], feature_name)
        self.categorical_name = list(categorical_name or [])
        self._validate_categorical_features()
        self.kwargs = kwargs
        self._mlflow_client = mlflow_client
        self._storage_client = storage_client

        X_train, y_train = self._to_pandas(*train_set)
        self._fit_preprocessing(X_train)
        self.X_train, self.y_train = self._prepare_features(X_train), y_train
        self.eval_sets = [self._process_data(X, y) for X, y in eval_sets or []]
        self.X_test, self.y_test = (
            self._process_data(*test_set) if test_set is not None else (None, None)
        )

        self.problem_type = self._determine_problem_type()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model: Any = None
        logger.info(
            "Problem type: %s, eval sets: %d, test set: %s, output dir: %s",
            self.problem_type,
            len(self.eval_sets),
            self.X_test is not None,
            self.output_dir,
        )
        logger.info("Model kwargs: %s", self.kwargs)

    @property
    def _mlflow(self) -> Any:
        if self._mlflow_client is None:
            import mlflow

            self._mlflow_client = mlflow
        return self._mlflow_client

    @staticmethod
    def _get_feature_names(X: Features, feature_name: list[str] | None) -> list[str]:
        if feature_name is not None:
            return list(feature_name)
        if isinstance(X, pd.DataFrame):
            return X.columns.tolist()
        return [f"f{i}" for i in range(X.shape[1])]

    def _validate_categorical_features(self) -> None:
        for cat in self.categorical_name:
            if cat not in self.feature_name:
                raise ValueError(
                    f"Categorical feature '{cat}' not found in feature names."
                )

    @staticmethod
    def _validate_data(X: Features, y: Target) -> None:
        if not isinstance(X, (pd.DataFrame, np.ndarray)):
            raise TypeError("X must be a pandas DataFrame or numpy array.")
        if not isinstance(y, (pd.Series, pd.DataFrame, np.ndarray)):
            raise TypeError("y must be a pandas Series, DataFrame or numpy array.")
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}.")
        if len(X) == 0:
            raise ValueError("Dataset must not be empty.")

    def _to_pandas(
        self, X: Features, y: Target
    ) -> tuple[pd.DataFrame, pd.Series | pd.DataFrame]:
        self._validate_data(X, y)
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.feature_name)
        if isinstance(y, np.ndarray):
            if y.ndim == 1:
                y = pd.Series(y)
            else:
                # A 2-D target is treated as multilabel.
                y = pd.DataFrame(y, columns=[f"label_{i}" for i in range(y.shape[1])])
        return X, y

    def _process_data(
        self, X: Features, y: Target
    ) -> tuple[pd.DataFrame, pd.Series | pd.DataFrame]:
        X, y = self._to_pandas(X, y)
        return self._prepare_features(X), y

    def _fit_preprocessing(self, X_train: pd.DataFrame) -> None:
        """Learn feature preprocessing state from the raw training features."""
        return None

    def _prepare_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted preprocessing to raw features without mutating ``X``."""
        return X

    def _prepare_inference_features(self, X: Features) -> pd.DataFrame:
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.feature_name)
        return self._prepare_features(X)

    def _determine_problem_type(self) -> str:
        if isinstance(self.y_train, pd.DataFrame) and self.y_train.shape[1] > 1:
            return ProblemTypeKeys.MULTILABEL
        y_values = self.y_train.to_numpy()
        unique = np.unique(y_values)
        if len(unique) == 1:
            raise ValueError("All samples have the same target value.")
        if np.issubdtype(y_values.dtype, np.floating):
            return ProblemTypeKeys.REGRESSION
        if len(unique) == 2:
            return ProblemTypeKeys.BINARY
        return ProblemTypeKeys.MULTICLASS

    @abc.abstractmethod
    def _fit_model(self) -> Any:
        """Fit and return the model for ``self.problem_type``."""

    @abc.abstractmethod
    def _log_model(self) -> None:
        """Log the trained model to the active MLflow run."""

    def _model_params(self) -> dict[str, Any]:
        """Return the parameters the underlying model is constructed with."""
        return dict(self.kwargs)

    def train(
        self,
        mlflow_run_name: str | None = None,
        mlflow_tracking_uri: str = "http://localhost:5000",
        mlflow_experiment_name: str | None = None,
    ) -> None:
        """Fit the model in an MLflow run, logging params, metrics and artifacts."""
        mlflow = self._mlflow
        self._init_mlflow(
            mlflow_experiment_name or self.default_experiment_name,
            mlflow_tracking_uri,
        )
        mlflow.sklearn.autolog()
        with mlflow.start_run(run_name=mlflow_run_name):
            self._log_run_params()
            self.model = self._fit_model()
            for label, estimator in self._labelled_estimators():
                self._log_feature_importance(estimator, label=label)
                self._log_shap_values(estimator, self.X_train, label=label)
            self._evaluate()
            self.save_model(self.output_dir / MODEL_FILE_NAME)
            self._log_model()
            self._test()

    def predict(self, X: Features, **kwargs: Any) -> np.ndarray:
        """Predict labels (or values for regression) for raw features."""
        features = self._prepare_inference_features(X)
        return self._require_model().predict(features, **kwargs)

    def predict_proba(self, X: Features, **kwargs: Any) -> np.ndarray:
        """Predict class probabilities for raw features.

        For multilabel problems the result has shape ``(n_samples, n_labels)`` and
        holds the positive-class probability of each label.
        """
        return self._predict_proba(self._prepare_inference_features(X), **kwargs)

    def _require_model(self) -> Any:
        if self.model is None:
            raise RuntimeError("Model is not trained. Call train() first.")
        return self.model

    def _predict_proba(self, features: pd.DataFrame, **kwargs: Any) -> np.ndarray:
        probabilities = self._require_model().predict_proba(features, **kwargs)
        if self.problem_type == ProblemTypeKeys.MULTILABEL:
            return np.column_stack([label_proba[:, 1] for label_proba in probabilities])
        return probabilities

    def _predict_scores(self, features: pd.DataFrame) -> np.ndarray:
        """Predict the ``compute_metrics`` input for already-prepared features."""
        if self.problem_type == ProblemTypeKeys.REGRESSION:
            return self._require_model().predict(features)
        return self._predict_proba(features)

    def _labelled_estimators(self) -> list[tuple[str | None, Any]]:
        """Return ``(label, estimator)`` pairs: one per label for multilabel models."""
        if self.problem_type == ProblemTypeKeys.MULTILABEL:
            return [
                (str(label), estimator)
                for label, estimator in zip(
                    self.y_train.columns, self.model.estimators_, strict=True
                )
            ]
        return [(None, self.model)]

    def compute_metrics(self, y_true: Any, y_pred: Any) -> dict[str, float]:
        """Compute evaluation metrics for ``self.problem_type``.

        ``y_pred`` holds predicted values for regression, an
        ``(n_samples, n_classes)`` probability array for binary and multiclass
        problems, and an ``(n_samples, n_labels)`` positive-class probability array
        for multilabel problems.
        """
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            mean_absolute_error,
            mean_squared_error,
            roc_auc_score,
        )

        y_true_arr = np.asarray(y_true)
        y_pred_arr = np.asarray(y_pred)

        if self.problem_type == ProblemTypeKeys.REGRESSION:
            return {
                "rmse": float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))),
                "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
            }

        if self.problem_type == ProblemTypeKeys.MULTILABEL:
            y_pred_labels = (y_pred_arr > 0.5).astype(int)
            auc = roc_auc_score(y_true_arr, y_pred_arr, average="macro")
            f1 = f1_score(y_true_arr, y_pred_labels, average="macro")
        elif self.problem_type == ProblemTypeKeys.BINARY:
            y_pred_labels = np.argmax(y_pred_arr, axis=1)
            auc = roc_auc_score(y_true_arr, y_pred_arr[:, 1])
            f1 = f1_score(y_true_arr, y_pred_labels)
        else:
            y_pred_labels = np.argmax(y_pred_arr, axis=1)
            auc = roc_auc_score(
                y_true_arr, y_pred_arr, multi_class="ovr", average="macro"
            )
            f1 = f1_score(y_true_arr, y_pred_labels, average="macro")

        return {
            "accuracy": float(accuracy_score(y_true_arr, y_pred_labels)),
            "f1_score": float(f1),
            "auc": float(auc),
        }

    def _init_mlflow(self, experiment_name: str, tracking_uri: str) -> None:
        self._mlflow.set_tracking_uri(tracking_uri)
        self._mlflow.set_experiment(experiment_name)

    def _log_run_params(self) -> None:
        dataset_params: dict[str, Any] = {
            "train_shape": self.X_train.shape,
            "train_pos_rate": _target_mean(self.y_train),
        }
        for idx, (X_val, y_val) in enumerate(self.eval_sets):
            dataset_params[f"valid_{idx}_shape"] = X_val.shape
            dataset_params[f"valid_{idx}_pos_rate"] = _target_mean(y_val)
        if self.X_test is not None:
            dataset_params["test_shape"] = self.X_test.shape
            dataset_params["test_pos_rate"] = _target_mean(self.y_test)

        self._mlflow.log_params(self._model_params())
        self._mlflow.log_params(dataset_params)

    def _log_metrics(self, metrics: dict[str, float], prefix: str = "") -> None:
        for key, value in metrics.items():
            self._mlflow.log_metric(f"{prefix}_{key}", value)

    def _evaluate(self) -> None:
        """Log metrics for the training set and every evaluation set."""
        train_metrics = self.compute_metrics(
            self.y_train, self._predict_scores(self.X_train)
        )
        self._log_metrics(train_metrics, "train")
        logger.info("Train metrics: %s", train_metrics)

        for idx, (X_val, y_val) in enumerate(self.eval_sets):
            metrics = self.compute_metrics(y_val, self._predict_scores(X_val))
            self._log_metrics(metrics, f"eval_{idx}")
            logger.info("Evaluation metrics on eval set %d: %s", idx, metrics)

    def _test(self) -> dict[str, float] | None:
        """Log metrics for the test set, if one was provided."""
        if self.X_test is None or self.y_test is None:
            logger.info("No test set provided.")
            return None
        metrics = self.compute_metrics(self.y_test, self._predict_scores(self.X_test))
        self._log_metrics(metrics, "test")
        logger.info("Test metrics: %s", metrics)
        return metrics

    def _feature_importance(self, estimator: Any) -> pd.DataFrame:
        """Return a ``feature`` / ``importance`` frame for a fitted estimator."""
        return pd.DataFrame(
            {"feature": self.feature_name, "importance": estimator.feature_importances_}
        )

    def _log_feature_importance(self, estimator: Any, label: str | None = None) -> None:
        """Log a Plotly feature-importance bar chart as an MLflow artifact."""
        import plotly.express as px

        importance = self._feature_importance(estimator).sort_values(
            "importance", ascending=False
        )
        title = "Feature Importance" + (f" ({label})" if label else "")
        fig = px.bar(importance, x="feature", y="importance", title=title)
        fig.update_layout(xaxis_tickangle=-45)

        file_path = self.output_dir / f"feature_importance_{label or 'model'}.html"
        fig.write_html(file_path)
        self._mlflow.log_artifact(str(file_path), artifact_path="feature_importance")

    def _log_shap_values(
        self, estimator: Any, X: pd.DataFrame, label: str | None = None
    ) -> None:
        """Log a SHAP summary plot of a feature sample as an MLflow artifact."""
        import matplotlib.pyplot as plt
        import shap

        X_sample = X.iloc[:SHAP_SAMPLE_SIZE]
        explainer = shap.TreeExplainer(getattr(estimator, "booster_", estimator))
        shap_values = explainer.shap_values(X_sample)
        # Multiclass explanations hold one set of values per class; plot the first.
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        elif np.ndim(shap_values) == 3:
            shap_values = shap_values[..., 0]

        file_path = self.output_dir / f"shap_summary_{label or 'model'}.png"
        try:
            shap.summary_plot(shap_values, X_sample, show=False)
            plt.savefig(file_path)
        finally:
            plt.close()
        self._mlflow.log_artifact(str(file_path), "shap_plot")

    def save_model(self, path: str | Path) -> None:
        """Pickle the model to a local path or a ``gs://`` URI."""
        self._require_model()
        if _is_gcs_uri(path):
            self._save_model_to_gcs_uri(str(path))
        else:
            self._save_model_to_local_file(path)

    def load_model(self, path: str | Path) -> Any:
        """Load and return a pickled model from a local path or a ``gs://`` URI."""
        if _is_gcs_uri(path):
            return self._load_model_from_gcs_uri(str(path))
        return self._load_model_from_local_file(path)

    def _save_model_to_local_file(self, path: str | Path) -> None:
        with Path(path).open("wb") as f:
            pickle.dump(self.model, f)
        logger.info("Model saved to local file: %s", path)

    @staticmethod
    def _load_model_from_local_file(path: str | Path) -> Any:
        with Path(path).open("rb") as f:
            model = pickle.load(f)
        logger.info("Model loaded from local file: %s", path)
        return model

    def _save_model_to_gcs_uri(self, path: str) -> None:
        bucket_name, blob_name = _parse_model_uri(path)
        with tempfile.TemporaryDirectory() as tmp_dir:
            local_path = Path(tmp_dir) / MODEL_FILE_NAME
            self._save_model_to_local_file(local_path)
            GCSHelper(bucket_name, client=self._storage_client).upload_file(
                local_path, blob_name
            )
        logger.info("Model saved to GCS: %s", path)

    def _load_model_from_gcs_uri(self, path: str) -> Any:
        bucket_name, blob_name = _parse_model_uri(path)
        with tempfile.TemporaryDirectory() as tmp_dir:
            local_path = Path(tmp_dir) / MODEL_FILE_NAME
            GCSHelper(bucket_name, client=self._storage_client).download_file(
                blob_name, local_path
            )
            model = self._load_model_from_local_file(local_path)
        logger.info("Model loaded from GCS: %s", path)
        return model
