"""Dashed 3D visualization geometry for simulation workspace bounds."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class WorkspaceBoundsMesh:
    vertices: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    colors: np.ndarray


def _validated_bounds(lower, upper) -> tuple[np.ndarray, np.ndarray]:
    lower_array = np.asarray(lower, dtype=np.float32)
    upper_array = np.asarray(upper, dtype=np.float32)
    if lower_array.shape != (3,) or upper_array.shape != (3,):
        raise ValueError("workspace bounds must each contain three coordinates")
    if not np.isfinite(lower_array).all() or not np.isfinite(upper_array).all():
        raise ValueError("workspace bounds must be finite")
    if np.any(lower_array >= upper_array):
        raise ValueError("workspace lower bounds must be below upper bounds")
    return lower_array, upper_array


def dashed_aabb_segments(
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    dash_length: float,
    gap_length: float,
) -> np.ndarray:
    """Return line segments forming dashed versions of all 12 AABB edges."""
    lower_array, upper_array = _validated_bounds(lower, upper)
    dash = float(dash_length)
    gap = float(gap_length)
    if not np.isfinite(dash) or dash <= 0.0:
        raise ValueError("dash_length must be finite and positive")
    if not np.isfinite(gap) or gap < 0.0:
        raise ValueError("gap_length must be finite and non-negative")

    segments = []
    for axis in range(3):
        fixed_axes = tuple(index for index in range(3) if index != axis)
        edge_length = float(upper_array[axis] - lower_array[axis])
        for sides in product((0, 1), repeat=2):
            edge_start = lower_array.copy()
            for fixed_axis, side in zip(fixed_axes, sides):
                edge_start[fixed_axis] = (
                    lower_array[fixed_axis] if side == 0 else upper_array[fixed_axis]
                )

            cursor = 0.0
            while cursor < edge_length:
                end_cursor = min(cursor + dash, edge_length)
                start = edge_start.copy()
                end = edge_start.copy()
                start[axis] += cursor
                end[axis] += end_cursor
                segments.append((start, end))
                cursor += dash + gap

    return np.asarray(segments, dtype=np.float32)


_BOX_CORNERS = np.asarray(tuple(product((0, 1), repeat=3)), dtype=np.int32)
_BOX_FACES = np.asarray(
    (
        (0, 2, 3), (0, 3, 1),
        (4, 5, 7), (4, 7, 6),
        (0, 1, 5), (0, 5, 4),
        (2, 6, 7), (2, 7, 3),
        (0, 4, 6), (0, 6, 2),
        (1, 3, 7), (1, 7, 5),
    ),
    dtype=np.int32,
)
_BOX_NORMALS = (_BOX_CORNERS.astype(np.float32) * 2.0 - 1.0) / np.sqrt(3.0)


def build_dashed_aabb_mesh(
    *,
    lower: Sequence[float],
    upper: Sequence[float],
    dash_length: float,
    gap_length: float,
    line_width: float,
    color: Sequence[float],
) -> WorkspaceBoundsMesh:
    """Build thin box geometry for a visible dashed workspace outline."""
    width = float(line_width)
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError("line_width must be finite and positive")
    color_array = np.asarray(color, dtype=np.float32)
    if color_array.shape != (4,) or not np.isfinite(color_array).all():
        raise ValueError("workspace boundary color must be finite RGBA")

    segments = dashed_aabb_segments(
        lower,
        upper,
        dash_length=dash_length,
        gap_length=gap_length,
    )
    vertices = []
    normals = []
    faces = []
    half_width = 0.5 * width
    for start, end in segments:
        axis = int(np.argmax(np.abs(end - start)))
        box_lower = np.minimum(start, end)
        box_upper = np.maximum(start, end)
        for fixed_axis in range(3):
            if fixed_axis != axis:
                box_lower[fixed_axis] -= half_width
                box_upper[fixed_axis] += half_width

        base = len(vertices)
        box_vertices = np.where(_BOX_CORNERS == 0, box_lower, box_upper)
        vertices.extend(box_vertices)
        normals.extend(_BOX_NORMALS)
        faces.extend(_BOX_FACES + base)

    vertices_array = np.asarray(vertices, dtype=np.float32)
    return WorkspaceBoundsMesh(
        vertices=vertices_array,
        normals=np.asarray(normals, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        colors=np.tile(color_array, (len(vertices_array), 1)),
    )


__all__ = [
    "WorkspaceBoundsMesh",
    "build_dashed_aabb_mesh",
    "dashed_aabb_segments",
]
