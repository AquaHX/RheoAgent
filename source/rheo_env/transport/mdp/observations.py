"""Transport-specific observation terms."""

from __future__ import annotations

import torch


TRANSPORT_POSITION_CENTER = (1.0, 0.2, 0.5)
TRANSPORT_POSITION_SCALE = (0.9, 0.2, 0.2)


def normalize_transport_position(
    position: torch.Tensor,
    center=TRANSPORT_POSITION_CENTER,
    scale=TRANSPORT_POSITION_SCALE,
) -> torch.Tensor:
    """Apply the same world-position normalization used by the agent pose."""
    center_t = torch.as_tensor(center, dtype=position.dtype, device=position.device)
    scale_t = torch.as_tensor(scale, dtype=position.dtype, device=position.device)
    return (position - center_t) / scale_t


def target_position(env, **_) -> torch.Tensor:
    """Return normalized target-bowl XYZ positions for every environment."""
    target = torch.as_tensor(
        env._target_positions,
        dtype=torch.float32,
        device=env.device,
    )
    if target.shape != (env.num_envs, 3):
        raise ValueError(
            "Transport target positions must have shape "
            f"{(env.num_envs, 3)}, got {tuple(target.shape)}"
        )
    actions = getattr(getattr(env, "cfg", None), "actions", None)
    return normalize_transport_position(
        target,
        center=getattr(
            actions, "position_normalization_center", TRANSPORT_POSITION_CENTER
        ),
        scale=getattr(
            actions, "position_normalization_scale", TRANSPORT_POSITION_SCALE
        ),
    )


__all__ = [
    "TRANSPORT_POSITION_CENTER",
    "TRANSPORT_POSITION_SCALE",
    "normalize_transport_position",
    "target_position",
]
