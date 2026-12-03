from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ml_utils.trainer import (
    DEFAULT_LGBM_PARAMS,
    BaseTrainer,
    CatboostTrainer,
    LGBMFeatureSelector,
    LGBMTrainer,
    ProblemTypeKeys,
    get_default_lgbm_params,
)
from ml_utils.trainer import fsel as fsel_module

OPTIONAL_LIBRARIES = (
    "lightgbm",
    "catboost",
    "shap",
    "mlflow",
    "matplotlib",
    "plotly",
    "IPython",
    "google.cloud.storage",
)


class FakeBooster:
    def __init__(self, feature_names: list[str], importances: np.ndarray) -> None:
        self._feature_names = feature_names
        self._importances = importances

    def feature_name(self) -> list[str]:
        return self._feature_names

    def feature_importance(self, importance_type: str = "split") -> np.ndarray:
        return self._importances


class FakeLGBMClassifier(DecisionTreeClassifier):
    def fit(
        self,
        X: Any,
        y: Any,
        eval_set: Any = None,
        categorical_feature: Any = None,
    ) -> FakeLGBMClassifier:
        self.eval_set_ = eval_set
        self.categorical_feature_ = categorical_feature
        return super().fit(X, y)

    @property
    def booster_(self) -> FakeBooster:
        return FakeBooster(list(self.feature_names_in_), self.feature_importances_)


class FakeLGBMRegressor(DecisionTreeRegressor):
    """Regressor without ``predict_proba``, like ``lightgbm.LGBMRegressor``."""

    def fit(
        self,
        X: Any,
        y: Any,
        eval_set: Any = None,
        categorical_feature: Any = None,
    ) -> FakeLGBMRegressor:
        self.eval_set_ = eval_set
        self.categorical_feature_ = categorical_feature
        return super().fit(X, y)

    @property
    def booster_(self) -> FakeBooster:
        return FakeBooster(list(self.feature_names_in_), self.feature_importances_)


FAKE_LGB = SimpleNamespace(
    LGBMClassifier=FakeLGBMClassifier, LGBMRegressor=FakeLGBMRegressor
)


class _FakeCatBoostModel(BaseEstimator):
    def __init__(
        self,
        cat_features: list[int] | None = None,
        loss_function: str | None = None,
        verbose: bool | None = None,
        silent: bool | None = None,
        iterations: int | None = None,
    ) -> None:
        self.cat_features = cat_features
        self.loss_function = loss_function
        self.verbose = verbose
        self.silent = silent
        self.iterations = iterations

    def fit(self, X: Any, y: Any, **fit_kwargs: Any) -> _FakeCatBoostModel:
        self.fit_frame_ = X
        self.fit_kwargs_ = fit_kwargs
        self.feature_names_ = list(X.columns)
        self.classes_ = np.unique(y)
        self.target_mean_ = float(np.mean(y))
        self.predict_frames_: list[pd.DataFrame] = []
        return self

    def get_feature_importance(self) -> np.ndarray:
        return np.arange(len(self.feature_names_), dtype=float)


class FakeCatBoostClassifier(ClassifierMixin, _FakeCatBoostModel):
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self.predict_frames_.append(X)
        return np.full(len(X), self.classes_[0])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.predict_frames_.append(X)
        # Deterministic, row-dependent scores so that ranking metrics are defined.
        positive = np.linspace(0.1, 0.9, len(X))
        if len(self.classes_) == 2:
            return np.column_stack([1 - positive, positive])
        return np.full((len(X), len(self.classes_)), 1 / len(self.classes_))


class FakeCatBoostRegressor(RegressorMixin, _FakeCatBoostModel):
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self.predict_frames_.append(X)
        return np.full(len(X), self.target_mean_)


FAKE_CATBOOST = SimpleNamespace(
    CatBoostClassifier=FakeCatBoostClassifier, CatBoostRegressor=FakeCatBoostRegressor
)


def make_mlflow() -> tuple[MagicMock, list[tuple[str, str | None, bool]]]:
    """Return a mock mlflow module and the artifacts it was asked to log."""
    artifacts: list[tuple[str, str | None, bool]] = []
    mlflow = MagicMock()

    def log_artifact(path: str, artifact_path: str | None = None) -> None:
        artifacts.append((Path(path).name, artifact_path, Path(path).is_file()))

    mlflow.log_artifact.side_effect = log_artifact
    return mlflow, artifacts


def logged_metric_names(mlflow: MagicMock) -> set[str]:
    return {call.args[0] for call in mlflow.log_metric.call_args_list}


@pytest.fixture
def plotting(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Install fake ``shap`` and ``matplotlib.pyplot`` modules."""
    shap = ModuleType("shap")
    explainer = MagicMock()
    explainer.shap_values.side_effect = lambda X: np.ones(X.shape)
    shap.TreeExplainer = MagicMock(return_value=explainer)
    shap.summary_plot = MagicMock()

    pyplot = ModuleType("matplotlib.pyplot")
    pyplot.savefig = MagicMock(side_effect=lambda path: Path(path).write_bytes(b"png"))
    pyplot.close = MagicMock()
    matplotlib = ModuleType("matplotlib")
    matplotlib.pyplot = pyplot

    monkeypatch.setitem(sys.modules, "shap", shap)
    monkeypatch.setitem(sys.modules, "matplotlib", matplotlib)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", pyplot)
    return SimpleNamespace(shap=shap, pyplot=pyplot)


def make_binary_frames() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    X_train = pd.DataFrame(
        {
            "amount": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "city": ["hanoi", "hcm", "danang", "hanoi", "hcm", None],
        }
    )
    y_train = pd.Series([0, 0, 0, 1, 1, 1])
    X_eval = pd.DataFrame(
        {"amount": [1.5, 5.5, 2.5, 4.5], "city": ["hcm", "hue", None, "danang"]}
    )
    y_eval = pd.Series([0, 1, 0, 1])
    return X_train, y_train, X_eval, y_eval


def test_trainer_import_does_not_load_optional_libraries() -> None:
    code = (
        "import sys, ml_utils.trainer; "
        f"print([m for m in {OPTIONAL_LIBRARIES!r} if m in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_default_lgbm_params_copies_are_independent() -> None:
    params = get_default_lgbm_params(learning_rate=0.05)
    params["metric"].append("average_precision")

    assert params["learning_rate"] == 0.05
    assert DEFAULT_LGBM_PARAMS["learning_rate"] == 0.2
    assert DEFAULT_LGBM_PARAMS["metric"] == ["auc", "binary_logloss"]


def test_problem_type_detection_and_input_validation(tmp_path: Path) -> None:
    X = np.arange(12, dtype=float).reshape(6, 2)

    def problem_type(y: Any) -> str:
        return LGBMTrainer((X, y), [], output_dir=tmp_path).problem_type

    assert problem_type(np.array([0, 1, 0, 1, 0, 1])) == ProblemTypeKeys.BINARY
    assert problem_type(np.array([0, 1, 2, 0, 1, 2])) == ProblemTypeKeys.MULTICLASS
    assert problem_type(np.linspace(0.0, 1.0, 6)) == ProblemTypeKeys.REGRESSION
    multilabel = np.array([[0, 1], [1, 0], [1, 1], [0, 0], [1, 0], [0, 1]])
    assert problem_type(multilabel) == ProblemTypeKeys.MULTILABEL

    trainer = LGBMTrainer((X, np.array([0, 1, 0, 1, 0, 1])), None, output_dir=tmp_path)
    assert trainer.feature_name == ["f0", "f1"]
    assert trainer.eval_sets == []
    assert isinstance(trainer, BaseTrainer)

    with pytest.raises(ValueError, match="same target value"):
        LGBMTrainer((X, np.zeros(6, dtype=int)), [], output_dir=tmp_path)
    with pytest.raises(ValueError, match="not found in feature names"):
        LGBMTrainer(
            (X, np.array([0, 1, 0, 1, 0, 1])),
            [],
            categorical_name=["missing"],
            output_dir=tmp_path,
        )
    with pytest.raises(TypeError, match="X must be"):
        LGBMTrainer(([[1.0, 2.0]], np.array([0])), [], output_dir=tmp_path)
    with pytest.raises(ValueError, match="rows"):
        LGBMTrainer((X, np.array([0, 1])), [], output_dir=tmp_path)
    with pytest.raises(ValueError, match="empty"):
        LGBMTrainer(
            (np.empty((0, 2), dtype=float), np.array([], dtype=int)),
            [],
            output_dir=tmp_path,
        )
    with pytest.raises(RuntimeError, match="not trained"):
        trainer.predict(X)
    with pytest.raises(RuntimeError, match="not trained"):
        trainer.save_model(tmp_path / "untrained.pkl")


def test_lgbm_categorical_codes_are_fitted_on_train(tmp_path: Path) -> None:
    X_train, y_train, X_eval, y_eval = make_binary_frames()
    X_test = pd.DataFrame({"amount": [9.0, 0.5], "city": ["hue", "hanoi"]})
    train_snapshot, eval_snapshot = X_train.copy(), X_eval.copy()

    trainer = LGBMTrainer(
        (X_train, y_train),
        [(X_eval, y_eval)],
        test_set=(X_test, pd.Series([1, 0])),
        categorical_name=["city"],
        output_dir=tmp_path,
        lgb_module=FAKE_LGB,
    )

    # Categories sort to danang=0, hanoi=1, hcm=2; missing and unseen map to -1.
    assert trainer.X_train["city"].tolist() == [1, 2, 0, 1, 2, -1]
    assert trainer.eval_sets[0][0]["city"].tolist() == [2, -1, -1, 0]
    assert trainer.X_test["city"].tolist() == [-1, 1]
    pd.testing.assert_frame_equal(X_train, train_snapshot)
    pd.testing.assert_frame_equal(X_eval, eval_snapshot)

    trainer.model = MagicMock()
    trainer.predict(X_eval)
    trainer.predict_proba(X_eval.to_numpy())
    for call in (
        trainer.model.predict.call_args,
        trainer.model.predict_proba.call_args,
    ):
        assert call.args[0]["city"].tolist() == [2, -1, -1, 0]


def test_lgbm_binary_training_with_empty_eval_sets(
    tmp_path: Path, plotting: SimpleNamespace
) -> None:
    X_train, y_train, _, _ = make_binary_frames()
    mlflow, artifacts = make_mlflow()
    trainer = LGBMTrainer(
        (X_train, y_train),
        [],
        categorical_name=["city"],
        output_dir=tmp_path,
        mlflow_client=mlflow,
        lgb_module=FAKE_LGB,
        random_state=0,
    )

    trainer.train(mlflow_run_name="run-1", mlflow_tracking_uri="http://mlflow:5000")

    mlflow.set_tracking_uri.assert_called_once_with("http://mlflow:5000")
    mlflow.set_experiment.assert_called_once_with("LGBM_Experiment")
    mlflow.start_run.assert_called_once_with(run_name="run-1")
    mlflow.log_params.assert_any_call({"random_state": 0})
    mlflow.log_params.assert_any_call({"train_shape": (6, 2), "train_pos_rate": 0.5})

    assert len(trainer.model.eval_set_) == 1
    assert trainer.model.categorical_feature_ == ["city"]
    assert logged_metric_names(mlflow) == {
        "train_accuracy",
        "train_f1_score",
        "train_auc",
    }
    assert artifacts == [
        ("feature_importance_model.html", "feature_importance", True),
        ("shap_summary_model.png", "shap_plot", True),
    ]
    plotting.pyplot.close.assert_called_once_with()

    mlflow.sklearn.log_model.assert_called_once_with(trainer.model, "sklearn")
    booster, artifact_path = mlflow.lightgbm.log_model.call_args.args
    assert isinstance(booster, FakeBooster)
    assert artifact_path == "lightgbm"

    loaded = trainer.load_model(tmp_path / "model.pkl")
    assert isinstance(loaded, FakeLGBMClassifier)


def test_lgbm_regression_evaluates_with_predict(
    tmp_path: Path, plotting: SimpleNamespace
) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    y = X[:, 0] * 2.0 + 0.5
    mlflow, _ = make_mlflow()
    trainer = LGBMTrainer(
        (X[:20], y[:20]),
        [(X[20:25], y[20:25])],
        test_set=(X[25:], y[25:]),
        output_dir=tmp_path,
        mlflow_client=mlflow,
        lgb_module=FAKE_LGB,
    )

    trainer.train()

    assert trainer.problem_type == ProblemTypeKeys.REGRESSION
    assert not hasattr(trainer.model, "predict_proba")
    assert len(trainer.model.eval_set_) == 2
    assert logged_metric_names(mlflow) == {
        "train_rmse",
        "train_mae",
        "eval_0_rmse",
        "eval_0_mae",
        "test_rmse",
        "test_mae",
    }
    assert mlflow.lightgbm.log_model.call_args.args[1] == "lightgbm"


def test_lgbm_multilabel_training_and_positive_class_probabilities(
    tmp_path: Path, plotting: SimpleNamespace
) -> None:
    X = pd.DataFrame(
        {"a": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "b": [5.0, 3.0, 1.0, 0, 2, 4]}
    )
    y = pd.DataFrame({"low_a": [1, 1, 1, 0, 0, 0], "low_b": [0, 0, 1, 1, 1, 0]})
    mlflow, artifacts = make_mlflow()
    trainer = LGBMTrainer(
        (X, y), [(X, y)], output_dir=tmp_path, mlflow_client=mlflow, lgb_module=FAKE_LGB
    )

    trainer.train()

    proba = trainer.predict_proba(X)
    assert proba.shape == (6, 2)
    # The trees fit the training data exactly, so the positive-class probability of
    # each label equals the label itself (the class maximum would be all ones).
    np.testing.assert_array_equal(proba, y.to_numpy())

    logged = [call.args[1] for call in mlflow.lightgbm.log_model.call_args_list]
    assert logged == ["lightgbm_low_a", "lightgbm_low_b"]
    assert [name for name, _, _ in artifacts] == [
        "feature_importance_low_a.html",
        "shap_summary_low_a.png",
        "feature_importance_low_b.html",
        "shap_summary_low_b.png",
    ]
    assert {"train_auc", "eval_0_f1_score"} <= logged_metric_names(mlflow)
    assert plotting.pyplot.close.call_count == 2


def test_shap_figure_is_closed_when_saving_fails(
    tmp_path: Path, plotting: SimpleNamespace
) -> None:
    X_train, y_train, _, _ = make_binary_frames()
    mlflow, artifacts = make_mlflow()
    trainer = LGBMTrainer(
        (X_train, y_train), [], output_dir=tmp_path, mlflow_client=mlflow
    )
    plotting.pyplot.savefig.side_effect = OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        trainer._log_shap_values(MagicMock(), trainer.X_train)

    plotting.pyplot.close.assert_called_once_with()
    assert artifacts == []


def test_multiclass_shap_values_use_first_class(
    tmp_path: Path, plotting: SimpleNamespace
) -> None:
    X_train, y_train, _, _ = make_binary_frames()
    mlflow, _ = make_mlflow()
    trainer = LGBMTrainer(
        (X_train, y_train), [], output_dir=tmp_path, mlflow_client=mlflow
    )
    explainer = plotting.shap.TreeExplainer.return_value

    explainer.shap_values.side_effect = lambda X: [np.zeros(X.shape), np.ones(X.shape)]
    trainer._log_shap_values(MagicMock(), trainer.X_train)
    explainer.shap_values.side_effect = lambda X: np.zeros((*X.shape, 3))
    trainer._log_shap_values(MagicMock(), trainer.X_train)

    for call in plotting.shap.summary_plot.call_args_list:
        assert call.args[0].shape == trainer.X_train.shape


def test_model_gcs_round_trip_leaves_no_temp_files(tmp_path: Path) -> None:
    X_train, y_train, _, _ = make_binary_frames()
    storage_client = MagicMock()
    blob = storage_client.bucket.return_value.blob.return_value
    uploaded: dict[str, Any] = {}

    def upload(path: str) -> None:
        uploaded["path"] = Path(path)
        uploaded["payload"] = Path(path).read_bytes()

    blob.upload_from_filename.side_effect = upload
    blob.download_to_filename.side_effect = lambda path: Path(path).write_bytes(
        uploaded["payload"]
    )

    trainer = LGBMTrainer(
        (X_train, y_train), [], output_dir=tmp_path, storage_client=storage_client
    )
    trainer.model = {"weights": [1, 2, 3]}

    trainer.save_model("gs://bkt/models/model.pkl")
    storage_client.bucket.assert_called_with("bkt")
    storage_client.bucket.return_value.blob.assert_called_with("models/model.pkl")
    assert pickle.loads(uploaded["payload"]) == {"weights": [1, 2, 3]}
    assert not uploaded["path"].parent.exists()

    assert trainer.load_model("gs://bkt/models/model.pkl") == {"weights": [1, 2, 3]}
    downloaded_to = Path(blob.download_to_filename.call_args.args[0])
    assert not downloaded_to.parent.exists()

    def failing_upload(path: str) -> None:
        uploaded["path"] = Path(path)
        raise ConnectionError("upload failed")

    blob.upload_from_filename.side_effect = failing_upload
    with pytest.raises(ConnectionError, match="upload failed"):
        trainer.save_model("gs://bkt/models/model.pkl")
    assert not uploaded["path"].parent.exists()

    with pytest.raises(ValueError, match="blob name"):
        trainer.save_model("gs://bkt")


def test_catboost_preprocessing_is_consistent_and_non_mutating(
    tmp_path: Path, plotting: SimpleNamespace
) -> None:
    X_train = pd.DataFrame(
        {
            "amount": [1, 2, 3, 4, 5, 6],
            "city": ["hanoi", None, "danang", "hanoi", "hcm", "hcm"],
        }
    )
    y_train = pd.Series([0, 0, 0, 1, 1, 1])
    X_eval = pd.DataFrame({"amount": [2, 5], "city": [None, "hue"]})
    y_eval = pd.Series([0, 1])
    train_snapshot, eval_snapshot = X_train.copy(), X_eval.copy()
    mlflow, _ = make_mlflow()

    trainer = CatboostTrainer(
        (X_train, y_train),
        [(X_eval, y_eval)],
        categorical_name=["city"],
        output_dir=tmp_path,
        mlflow_client=mlflow,
        catboost_module=FAKE_CATBOOST,
        iterations=10,
    )
    pd.testing.assert_frame_equal(X_train, train_snapshot)
    pd.testing.assert_frame_equal(X_eval, eval_snapshot)
    assert trainer.X_train["city"].tolist()[1] == "unknown"
    assert isinstance(trainer.X_train["city"].dtype, pd.CategoricalDtype)
    assert trainer.X_train["amount"].dtype == float

    trainer.train()

    assert trainer.kwargs == {"iterations": 10}
    assert trainer.model.cat_features == [1]
    assert trainer.model.verbose is False
    assert "verbose" not in trainer.model.fit_kwargs_
    assert len(trainer.model.fit_kwargs_["eval_set"]) == 2
    mlflow.set_experiment.assert_called_once_with("Catboost_Experiment")
    mlflow.log_params.assert_any_call({"iterations": 10, "cat_features": [1]})
    mlflow.sklearn.log_model.assert_called_once_with(trainer.model, "model")

    # Caller-specified verbosity parameter is preserved without injecting verbose=False.
    silent_trainer = CatboostTrainer(
        (X_train, y_train),
        [],
        categorical_name=["city"],
        output_dir=tmp_path,
        mlflow_client=make_mlflow()[0],
        catboost_module=FAKE_CATBOOST,
        silent=True,
    )
    silent_trainer.train()
    assert silent_trainer.model.silent is True
    assert silent_trainer.model.verbose is None
    assert "verbose" not in silent_trainer.model.fit_kwargs_

    trainer.model.predict_frames_.clear()
    trainer.predict(X_eval)
    trainer.predict_proba(X_eval)
    for frame in trainer.model.predict_frames_:
        assert frame["city"].tolist() == ["unknown", "hue"]
        assert frame["amount"].dtype == float
    pd.testing.assert_frame_equal(X_eval, eval_snapshot)


def test_catboost_multiclass_and_multilabel_models(
    tmp_path: Path, plotting: SimpleNamespace
) -> None:
    X = pd.DataFrame(
        {"a": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "b": [5.0, 3.0, 1.0, 0, 2, 4]}
    )
    mlflow, _ = make_mlflow()

    multiclass = CatboostTrainer(
        (X, pd.Series([0, 1, 2, 0, 1, 2])),
        [],
        output_dir=tmp_path,
        mlflow_client=mlflow,
        catboost_module=FAKE_CATBOOST,
    )
    multiclass.train()
    assert multiclass.model.loss_function == "MultiClass"

    custom_loss = CatboostTrainer(
        (X, pd.Series([0, 1, 2, 0, 1, 2])),
        [],
        output_dir=tmp_path,
        mlflow_client=make_mlflow()[0],
        catboost_module=FAKE_CATBOOST,
        loss_function="MultiClassOneVsAll",
    )
    custom_loss.train()
    assert custom_loss.model.loss_function == "MultiClassOneVsAll"
    assert multiclass.kwargs == {}

    y = pd.DataFrame({"x": [1, 1, 1, 0, 0, 0], "y": [0, 0, 1, 1, 1, 0]})
    multilabel = CatboostTrainer(
        (X, y),
        [],
        output_dir=tmp_path,
        mlflow_client=mlflow,
        catboost_module=FAKE_CATBOOST,
    )
    multilabel.train()
    for estimator in multilabel.model.estimators_:
        assert estimator.fit_kwargs_ == {}
        assert estimator.verbose is False
    proba = multilabel.predict_proba(X)
    assert proba.shape == (6, 2)
    np.testing.assert_allclose(proba[:, 0], np.linspace(0.1, 0.9, 6))

    explicit = CatboostTrainer(
        (X, y),
        [],
        output_dir=tmp_path,
        mlflow_client=mlflow,
        catboost_module=FAKE_CATBOOST,
        loss_function="Logloss",
    )
    explicit.train()
    assert explicit.model.estimators_[0].verbose is False

    regression = CatboostTrainer(
        (X, pd.Series([0.1, 0.4, 0.2, 0.9, 0.7, 0.3])),
        [],
        output_dir=tmp_path,
        mlflow_client=mlflow,
        catboost_module=FAKE_CATBOOST,
    )
    regression.train()
    assert isinstance(regression.model, FakeCatBoostRegressor)
    assert {"train_rmse", "train_mae"} <= logged_metric_names(mlflow)


class FakeDataset:
    def __init__(
        self,
        data: pd.DataFrame,
        label: Any = None,
        categorical_feature: Any = "auto",
        reference: Any = None,
    ) -> None:
        self.data = data
        self.label = label
        self.categorical_feature = categorical_feature
        self.reference = reference


class FakeLgbBooster:
    best_iteration = 7

    def __init__(self, features: list[str]) -> None:
        self._features = features

    def feature_name(self) -> list[str]:
        return self._features

    def feature_importance(self, importance_type: str = "split") -> np.ndarray:
        # Later features are less important, so they are dropped first.
        return np.arange(len(self._features), 0, -1, dtype=float)

    def predict(self, X: pd.DataFrame, num_iteration: int | None = None) -> np.ndarray:
        return (X["f0"].to_numpy() + 1.0) / 12.0


def make_fake_lgb() -> SimpleNamespace:
    fake = SimpleNamespace(Dataset=FakeDataset, datasets=[])

    def train(params: dict, train_set: FakeDataset, **kwargs: Any) -> FakeLgbBooster:
        fake.datasets.append((train_set, kwargs["valid_sets"][1]))
        return FakeLgbBooster(list(train_set.data.columns))

    fake.train = train
    fake.log_evaluation = MagicMock()
    return fake


def make_selector_frames() -> tuple[pd.DataFrame, pd.Series]:
    data = pd.DataFrame({f"f{i}": np.arange(10, dtype=float) + i for i in range(5)})
    data["segment"] = ["a", "b"] * 5
    label = pd.Series([0, 1, 0, 0, 1, 0, 1, 1, 0, 1], name="label")
    return data, label


def test_feature_selector_runs_without_leaking_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    data, label = make_selector_frames()
    valid = data.assign(segment=["a", "zzz"] * 5)
    snapshot = valid.copy()
    mlflow, artifacts = make_mlflow()
    mlflow.get_experiment_by_name.return_value = None
    fake_lgb = make_fake_lgb()

    selector = LGBMFeatureSelector(
        lgbm_params={"objective": "binary"},
        train_set=(data, label),
        eval_set=(valid, label),
        test_set=(data, label),
        feature_importance_type="lgbm",
        drop_perc=0.2,
        min_features=4,
        run_name="fsel",
        experiment_name="fsel-exp",
        tracking_uri="http://mlflow:5000",
        disable_display=True,
        mlflow_client=mlflow,
        lgb_module=fake_lgb,
    )

    mlflow.create_experiment.assert_called_once_with("fsel-exp")
    assert selector.categorical_columns == ["segment"]
    pd.testing.assert_frame_equal(valid, snapshot)
    # Validation categories come from the training set; unseen values are missing.
    assert selector.valid_data["segment"].cat.categories.tolist() == ["a", "b"]
    assert selector.valid_data["segment"].isna().sum() == 5

    output_dir = tmp_path / "out"
    summary = selector.run(output_dir=output_dir, verbose_eval=10)

    assert summary["Start Num Features"].tolist() == [6, 5, 4]
    assert summary["End Num Features"].tolist() == [5, 4, 3]
    assert summary["Start Num Cat Features"].tolist() == [1, 0, 0]
    assert summary["Best Iter"].tolist() == [7, 7, 7]
    assert {"Train_AUC", "Valid_AUC_PR", "Test_Log_Loss"} <= set(summary.columns)

    train_dataset, valid_dataset = fake_lgb.datasets[0]
    assert train_dataset.categorical_feature == ["segment"]
    assert valid_dataset.reference is train_dataset
    fake_lgb.log_evaluation.assert_called_with(10, show_stdv=True)

    metadata = LGBMFeatureSelector.load_metadata(output_dir / "metadata.pkl")
    assert [log["features_end"] for log in metadata["turn_logs"]] == [
        ["f0", "f1", "f2", "f3", "f4"],
        ["f0", "f1", "f2", "f3"],
        ["f0", "f1", "f2"],
    ]
    assert mlflow.lightgbm.log_model.call_count == 3
    assert mlflow.log_dict.call_args.args[1] == "metadata.json"
    assert artifacts == [("summary.csv", None, True)]
    assert list(cwd.iterdir()) == []


def test_feature_selector_shap_importance_and_validation(
    tmp_path: Path, plotting: SimpleNamespace
) -> None:
    data, label = make_selector_frames()
    features = data.drop(columns="segment")
    mlflow, _ = make_mlflow()

    selector = LGBMFeatureSelector(
        train_set=(features.to_numpy(), label.to_numpy()),
        eval_set=(features.to_numpy(), label.to_numpy()),
        test_set=(features.to_numpy(), label.to_numpy()),
        feature_columns=list(features.columns),
        min_features=5,
        disable_display=True,
        mlflow_client=mlflow,
        lgb_module=make_fake_lgb(),
    )
    assert selector.lgbm_params == DEFAULT_LGBM_PARAMS
    assert selector.lgbm_params is not DEFAULT_LGBM_PARAMS
    assert selector.train_label.name == "label"
    mlflow.set_tracking_uri.assert_not_called()
    mlflow.create_experiment.assert_not_called()
    mlflow.set_experiment.assert_not_called()

    # The validation set is smaller than the SHAP sample size.
    summary = selector.run(output_dir=tmp_path / "out")
    assert summary["End Num Features"].tolist() == [4]
    (shap_input,) = plotting.shap.TreeExplainer.return_value.shap_values.call_args.args
    assert len(shap_input) == 10

    with pytest.raises(ValueError, match="required"):
        LGBMFeatureSelector(train_set=(features, label), mlflow_client=mlflow)
    with pytest.raises(ValueError, match="'shap' or 'lgbm'"):
        LGBMFeatureSelector(
            train_set=(features, label),
            eval_set=(features, label),
            test_set=(features, label),
            feature_importance_type="gain",
            mlflow_client=mlflow,
        )
    for bad_drop in (0.0, -0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="drop_perc"):
            LGBMFeatureSelector(
                train_set=(features, label),
                eval_set=(features, label),
                test_set=(features, label),
                drop_perc=bad_drop,
                mlflow_client=mlflow,
            )

    # Non-feature string columns in train_data are excluded from categorical inference.
    train_with_id = features.assign(row_id=[f"id_{i}" for i in range(len(features))])
    subset_selector = LGBMFeatureSelector(
        train_set=(train_with_id, label),
        eval_set=(features, label),
        test_set=(features, label),
        feature_columns=list(features.columns),
        mlflow_client=mlflow,
        lgb_module=make_fake_lgb(),
    )
    assert subset_selector.categorical_columns == []


def test_shap_importance_handles_2d_and_3d_arrays(
    plotting: SimpleNamespace,
) -> None:
    data = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    model = FakeLgbBooster(["a", "b"])

    importance, shap_values = fsel_module._get_shap_importance(model, data)
    assert importance["feature"].tolist() == ["a", "b"]
    assert shap_values.shape == (2, 2)

    # 3-D SHAP arrays (n_samples, n_features, n_classes) are reduced to 2-D.
    plotting.shap.TreeExplainer.return_value.shap_values.side_effect = None
    plotting.shap.TreeExplainer.return_value.shap_values.return_value = np.zeros(
        (2, 2, 3)
    )
    imp_3d, vals_3d = fsel_module._get_shap_importance(model, data)
    assert imp_3d["feature"].tolist() == ["a", "b"]
    assert vals_3d.shape == (2, 2)
