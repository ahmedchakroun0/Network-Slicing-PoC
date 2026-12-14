"""Statistics shared by every metric family."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson interval of a proportion. Treats observations as independent,
    which consecutive records of one slice are not: read it as a lower bound
    on the uncertainty."""
    if n == 0:
        return None
    p = successes / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(successes: int, n: int) -> dict[str, Any]:
    interval = wilson(successes, n)
    return {"count": successes, "n": n, "rate": successes / n if n else None,
            "ci95": list(interval) if interval else None}


def distribution(values: list[float | None]) -> dict[str, Any]:
    """n, mean, median, p95, max (None values are dropped)."""
    series = pd.Series([v for v in values if v is not None], dtype=float)
    if series.empty:
        return {"n": 0}
    return {"n": len(series), "mean": series.mean(), "median": series.median(),
            "p95": series.quantile(0.95), "max": series.max()}


def spread(values: list[float | None]) -> dict[str, Any]:
    """n, mean, std, min, max, coefficient of variation (std / mean) and a 95%
    CI of the mean across the values (e.g. one per seed). The CI is a
    normal-approximation half-width z*std/sqrt(n); it needs n > 1."""
    series = pd.Series([v for v in values if v is not None], dtype=float)
    if series.empty:
        return {"n": 0}
    n = len(series)
    mean = series.mean()
    std = series.std(ddof=1) if n > 1 else 0.0
    half = 1.96 * std / math.sqrt(n) if n > 1 else None
    return {"n": n, "mean": mean, "std": std, "min": series.min(),
            "max": series.max(), "cv": std / mean if mean else None,
            "ci95": [mean - half, mean + half] if half is not None else None}
