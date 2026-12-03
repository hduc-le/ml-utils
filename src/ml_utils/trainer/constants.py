from __future__ import annotations

import copy
from typing import Any

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "num_iterations": 2000,
    "metric": ["auc", "binary_logloss"],
    "boosting_type": "gbdt",
    "learning_rate": 0.2,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.6,
    "bagging_freq": 4,
    "max_depth": 3,
    "num_threads": -1,
    "tree_learner": "feature",
    "lambda_l2": 0.05,
    "path_smooth": 128,
    "early_stopping_round": 100,
    "feature_pre_filter": False,
    "verbose_eval": 10,
    "first_metric_only": True,
}


def get_default_lgbm_params(**overrides: Any) -> dict[str, Any]:
    """Return an independent copy of ``DEFAULT_LGBM_PARAMS`` with ``overrides``."""
    return {**copy.deepcopy(DEFAULT_LGBM_PARAMS), **overrides}
