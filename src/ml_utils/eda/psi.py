from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

BucketType = Literal["bins", "quantiles"]
_EPSILON = 1e-4


def _single_psi(
    expected_array: np.ndarray,
    actual_array: np.ndarray,
    buckettype: BucketType,
    buckets: int,
) -> float:
    exp = np.asarray(expected_array, dtype=float)
    act = np.asarray(actual_array, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if exp.size == 0 or act.size == 0:
        raise ValueError("expected and actual must contain at least one finite value.")

    exp_min = float(np.min(exp))
    exp_max = float(np.max(exp))
    if exp_max == exp_min:
        return 0.0

    if buckettype == "bins":
        breakpoints = np.linspace(exp_min, exp_max, buckets + 1)
    else:
        percentiles = np.linspace(0.0, 100.0, buckets + 1)
        breakpoints = np.percentile(exp, percentiles)
        breakpoints = np.unique(breakpoints)
        if breakpoints.size < 2:
            return 0.0

    expected_fractions = np.histogram(exp, bins=breakpoints)[0] / exp.size
    actual_fractions = np.histogram(act, bins=breakpoints)[0] / act.size

    e_perc = np.where(expected_fractions == 0, _EPSILON, expected_fractions)
    a_perc = np.where(actual_fractions == 0, _EPSILON, actual_fractions)
    return float(np.sum((e_perc - a_perc) * np.log(e_perc / a_perc)))


def calculate_psi(
    expected: ArrayLike,
    actual: ArrayLike,
    buckettype: BucketType = "bins",
    buckets: int = 10,
    axis: int = 0,
) -> float | np.ndarray:
    """Calculate the Population Stability Index (PSI) for 1-D or 2-D arrays.

    Args:
        expected: Reference distribution array (1-D or 2-D).
        actual: Target distribution array (1-D or 2-D).
        buckettype: ``"bins"`` (equal-width) or ``"quantiles"`` (quantile bins).
        buckets: Number of buckets (must be >= 1).
        axis: Sample axis for 2-D arrays (``0`` for vertical columns, ``1`` for rows).

    Returns:
        A single float for 1-D inputs, or a 1-D ndarray of PSI values per variable
        for 2-D inputs.
    """
    if buckettype not in ("bins", "quantiles"):
        raise ValueError(
            f"buckettype must be 'bins' or 'quantiles', got '{buckettype}'."
        )
    if buckets < 1:
        raise ValueError(f"buckets must be >= 1, got {buckets}.")
    if axis not in (0, 1):
        raise ValueError(f"axis must be 0 or 1, got {axis}.")

    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)
    if exp_arr.ndim != act_arr.ndim or exp_arr.ndim not in (1, 2):
        raise ValueError(
            "expected and actual must both be 1-D or both be 2-D arrays, "
            f"got shapes {exp_arr.shape} and {act_arr.shape}."
        )
    if exp_arr.size == 0 or act_arr.size == 0:
        raise ValueError("expected and actual must be non-empty.")

    if exp_arr.ndim == 1:
        return _single_psi(exp_arr, act_arr, buckettype=buckettype, buckets=buckets)

    n_vars = exp_arr.shape[1 - axis]
    if act_arr.shape[1 - axis] != n_vars:
        raise ValueError(
            f"Mismatched variable count along axis {1 - axis}: "
            f"{n_vars} vs {act_arr.shape[1 - axis]}."
        )

    psi_values = np.empty(n_vars, dtype=float)
    for idx in range(n_vars):
        if axis == 0:
            psi_values[idx] = _single_psi(
                exp_arr[:, idx], act_arr[:, idx], buckettype=buckettype, buckets=buckets
            )
        else:
            psi_values[idx] = _single_psi(
                exp_arr[idx, :], act_arr[idx, :], buckettype=buckettype, buckets=buckets
            )
    return psi_values
