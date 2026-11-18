"""Deterministic paired cup positions for Pouring evaluation."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def generate_paired_positions(
    *,
    base_sample_count: int,
    rows_per_group: int,
    seed: int,
    agent_x_range: Tuple[float, float],
    agent_y_range: Tuple[float, float],
    agent_z_range: Tuple[float, float],
    target_x_range: Tuple[float, float],
    target_y: float,
    target_z_range: Tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one cup-position pair per Saltelli base group.

    The returned arrays are expanded to parameter-row order, so all rows in a
    Saltelli group share the same positions. A local RNG makes the mapping
    independent of vector-environment completion order and model runtime.
    """
    if base_sample_count <= 0:
        raise ValueError("base_sample_count must be positive")
    if rows_per_group <= 0:
        raise ValueError("rows_per_group must be positive")

    rng = np.random.default_rng(seed)
    unit = rng.random((base_sample_count, 5))

    def scale(column: int, value_range: Tuple[float, float]) -> np.ndarray:
        low, high = value_range
        return low + (high - low) * unit[:, column]

    agent_by_group = np.column_stack(
        (
            scale(0, agent_x_range),
            scale(1, agent_y_range),
            scale(2, agent_z_range),
        )
    ).astype(np.float32)
    target_by_group = np.column_stack(
        (
            scale(3, target_x_range),
            np.full(base_sample_count, target_y),
            scale(4, target_z_range),
        )
    ).astype(np.float32)

    return (
        np.repeat(agent_by_group, rows_per_group, axis=0),
        np.repeat(target_by_group, rows_per_group, axis=0),
    )
