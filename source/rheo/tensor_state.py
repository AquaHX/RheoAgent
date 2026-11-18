"""Helpers for explicitly managed tensor-backed runtime state."""

from __future__ import annotations

from typing import Optional, Sequence

import torch


def compatible_tensor_state(
    value: Optional[torch.Tensor],
    *,
    reference: torch.Tensor,
    shape: Optional[Sequence[int]] = None,
    dtype: Optional[torch.dtype] = None,
) -> Optional[torch.Tensor]:
    """Return existing state only when shape, dtype, and device are compatible."""
    if value is None or value.device != reference.device:
        return None
    if shape is not None and tuple(value.shape) != tuple(shape):
        return None
    if dtype is not None and value.dtype != dtype:
        return None
    return value


def ensure_tensor_state(
    value: Optional[torch.Tensor],
    *,
    shape: Sequence[int],
    reference: torch.Tensor,
    dtype: torch.dtype,
    fill_value: float | int | bool = 0,
) -> torch.Tensor:
    """Return state matching the reference tensor's concrete device."""
    expected_shape = tuple(shape)
    value = compatible_tensor_state(
        value,
        shape=expected_shape,
        reference=reference,
        dtype=dtype,
    )
    if value is None:
        return torch.full(
            expected_shape,
            fill_value,
            dtype=dtype,
            device=reference.device,
        )
    return value
