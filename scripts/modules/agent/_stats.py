# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The one statistics summary every toolkit result with a ``mean`` gives."""

from __future__ import annotations

__all__ = (
    "SUMMARY_KEYS",
    "summary",
    "weighted_percentiles",
)

import numpy as np
import numpy.typing as npt

SUMMARY_KEYS: tuple[str, ...] = ("count", "min", "max", "mean", "median", "p5", "p95", "p99", "stdev")


def summary(values: npt.ArrayLike, weights: npt.ArrayLike | None = None) -> dict[str, float | int | None]:
    """
    ``{"count", "min", "max", "mean", "median", "p5", "p95", "p99", "stdev"}`` of ``values``
    (flattened): percentiles interpolate linearly (numpy's default), ``stdev`` is the
    population one (``ddof=0``). With no values, ``count`` is 0 and the rest None.

    :param weights: One non-negative weight per value (such as face areas): the mean, stdev and
        percentiles are then weighted, the percentiles as ``weighted_percentiles``.
    """
    data = np.asarray(values, dtype=np.float64).ravel()
    if data.size == 0:
        return {"count": 0, **dict.fromkeys(SUMMARY_KEYS[1:])}
    if weights is None:
        p5, median, p95, p99 = (float(v) for v in np.percentile(data, (5.0, 50.0, 95.0, 99.0)))
        mean, stdev = float(data.mean()), float(data.std())
    else:
        weight = np.asarray(weights, dtype=np.float64).ravel()
        if weight.shape != data.shape or not np.all(weight >= 0.0) or weight.sum() <= 0.0:
            raise ValueError(f"weights must be {data.size} non-negative values, not all 0")
        p5, median, p95, p99 = weighted_percentiles(data, weight, (5.0, 50.0, 95.0, 99.0))
        mean = float(np.average(data, weights=weight))
        stdev = float(np.sqrt(np.average((data - mean) ** 2, weights=weight)))
    return {
        "count": int(data.size),
        "min": float(data.min()),
        "max": float(data.max()),
        "mean": mean,
        "median": median,
        "p5": p5,
        "p95": p95,
        "p99": p99,
        "stdev": stdev,
    }


def weighted_percentiles(values: npt.ArrayLike, weights: npt.ArrayLike, percents: tuple[float, ...]) -> list[float]:
    """
    Percentiles of ``values`` where each counts in proportion to its weight (numpy's
    ``inverted_cdf``: the median is the value below which half the weight lies), for results
    whose ``mean`` is weighted too.
    """
    found = np.percentile(np.asarray(values, dtype=np.float64), percents,
                          weights=np.asarray(weights, dtype=np.float64), method="inverted_cdf")
    return [float(v) for v in np.atleast_1d(found)]
