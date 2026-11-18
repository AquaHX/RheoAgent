"""Shared route geometry helpers for Transport environments."""

from __future__ import annotations

import math

import numpy as np


def centered_route_x_pairs(
    *,
    num_routes: int,
    distance: float,
    position_range_x: tuple[float, float],
    center_x: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return left-to-right X endpoints symmetric about ``center_x``."""
    if num_routes < 0:
        raise ValueError("num_routes must be non-negative")
    distance = float(distance)
    center_x = float(center_x)
    low, high = map(float, position_range_x)
    if not math.isfinite(distance) or distance <= 0.0:
        raise ValueError("fixed route distance must be finite and positive")
    if not all(math.isfinite(value) for value in (low, high, center_x)):
        raise ValueError("route range and table center must be finite")
    if low > high:
        raise ValueError("route position range must be ordered")

    start_x = center_x - 0.5 * distance
    target_x = center_x + 0.5 * distance
    if start_x < low or target_x > high:
        raise ValueError(
            f"fixed route distance {distance:g} does not fit around table "
            f"center x={center_x:g} inside route range ({low:g}, {high:g})"
        )
    return (
        np.full(num_routes, start_x, dtype=np.float32),
        np.full(num_routes, target_x, dtype=np.float32),
    )


__all__ = ["centered_route_x_pairs"]
