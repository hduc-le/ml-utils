from __future__ import annotations

from typing import Any

import pandas as pd
from pandas.api.types import is_numeric_dtype

from ml_utils.trainer.base import BaseTrainer, ProblemTypeKeys


class LGBMTrainer(BaseTrainer):
    """Train LightGBM models through the sklearn API with MLflow logging.

    Non-numeric categorical features are replaced by integer codes. The category
    order is learned from the training set and reused for evaluation, test, and
    inference data; missing values and categories unseen during training map to
    ``-1``.

    ``lgb_module`` replaces the lazily imported ``lightgbm`` module.
    """

    default_experiment_name = "LGBM_Experiment"

    def __init__(self, *args: Any, lgb_module: Any = None, **kwargs: Any) -> None:
        self._lgb_module = lgb_module
        self._categories: dict[str, pd.Index] = {}
        super().__init__(*args, **kwargs)

    @property
    def _lgb(self) -> Any:
        if self._lgb_module is None:
            import lightgbm

            self._lgb_module = lightgbm
        return self._lgb_module

    def _fit_preprocessing(self, X_train: pd.DataFrame) -> None:
        self._categories = {
            col: X_train[col].astype("category").cat.categories
            for col in self.categorical_name
            if col in X_train.columns and not is_numeric_dtype(X_train[col])
        }

    def _prepare_features(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, categories in self._categories.items():
            if col in X.columns:
                # get_indexer returns -1 for values absent from the fitted categories.
                X[col] = categories.get_indexer(X[col])
        return X

    def _fit_model(self) -> Any:
        lgb = self._lgb
        fit_kwargs: dict[str, Any] = {}
        if self.categorical_name:
            fit_kwargs["categorical_feature"] = list(self.categorical_name)

        if self.problem_type == ProblemTypeKeys.MULTILABEL:
            from sklearn.multioutput import MultiOutputClassifier

            model = MultiOutputClassifier(lgb.LGBMClassifier(**self.kwargs))
            model.fit(self.X_train, self.y_train, **fit_kwargs)
            return model

        if self.problem_type == ProblemTypeKeys.REGRESSION:
            model = lgb.LGBMRegressor(**self.kwargs)
        else:
            model = lgb.LGBMClassifier(**self.kwargs)
        model.fit(
            self.X_train,
            self.y_train,
            eval_set=[(self.X_train, self.y_train), *self.eval_sets],
            **fit_kwargs,
        )
        return model

    def _log_model(self) -> None:
        mlflow = self._mlflow
        mlflow.sklearn.log_model(self.model, "sklearn")
        for label, estimator in self._labelled_estimators():
            artifact_path = f"lightgbm_{label}" if label else "lightgbm"
            mlflow.lightgbm.log_model(estimator.booster_, artifact_path)

    def _feature_importance(self, estimator: Any) -> pd.DataFrame:
        booster = estimator.booster_
        return pd.DataFrame(
            {
                "feature": booster.feature_name(),
                "importance": booster.feature_importance(importance_type="gain"),
            }
        )
