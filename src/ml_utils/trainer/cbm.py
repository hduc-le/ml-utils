from __future__ import annotations

from typing import Any

import pandas as pd

from ml_utils.trainer.base import BaseTrainer, ProblemTypeKeys

MISSING_CATEGORY = "unknown"
_VERBOSITY_PARAMS = frozenset({"verbose", "verbose_eval", "silent", "logging_level"})


class CatboostTrainer(BaseTrainer):
    """Train CatBoost models with MLflow logging.

    Categorical features have missing values replaced by ``"unknown"`` and are cast
    to ``category``; integer features are cast to float. The same preprocessing is
    applied to training, evaluation, test, and inference data without mutating the
    caller's frames.

    ``catboost_module`` replaces the lazily imported ``catboost`` module.
    """

    default_experiment_name = "Catboost_Experiment"

    def __init__(self, *args: Any, catboost_module: Any = None, **kwargs: Any) -> None:
        self._catboost_module = catboost_module
        super().__init__(*args, **kwargs)

    @property
    def _catboost(self) -> Any:
        if self._catboost_module is None:
            import catboost

            self._catboost_module = catboost
        return self._catboost_module

    def _handle_cat_features(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self.categorical_name:
            values = X[col].astype(object)
            X[col] = values.where(values.notna(), MISSING_CATEGORY).astype("category")
        return X

    @staticmethod
    def _int64_to_float64(X: pd.DataFrame) -> pd.DataFrame:
        return X.astype({col: "float" for col in X.select_dtypes("int").columns})

    def _prepare_features(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._int64_to_float64(self._handle_cat_features(X))

    def _model_params(self) -> dict[str, Any]:
        params = dict(self.kwargs)
        if self.categorical_name:
            params["cat_features"] = [
                self.feature_name.index(col) for col in self.categorical_name
            ]
        if self.problem_type == ProblemTypeKeys.MULTICLASS:
            params.setdefault("loss_function", "MultiClass")
        return params

    def _fit_model(self) -> Any:
        catboost = self._catboost
        params = self._model_params()
        if _VERBOSITY_PARAMS.isdisjoint(params):
            params["verbose"] = False

        if self.problem_type == ProblemTypeKeys.MULTILABEL:
            from sklearn.multioutput import MultiOutputClassifier

            model = MultiOutputClassifier(catboost.CatBoostClassifier(**params))
            model.fit(self.X_train, self.y_train)
            return model

        if self.problem_type == ProblemTypeKeys.REGRESSION:
            model = catboost.CatBoostRegressor(**params)
        else:
            model = catboost.CatBoostClassifier(**params)
        model.fit(
            self.X_train,
            self.y_train,
            eval_set=[(self.X_train, self.y_train), *self.eval_sets],
        )
        return model

    def _log_model(self) -> None:
        self._mlflow.sklearn.log_model(self.model, "model")

    def _feature_importance(self, estimator: Any) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "feature": getattr(estimator, "feature_names_", self.feature_name),
                "importance": estimator.get_feature_importance(),
            }
        )
