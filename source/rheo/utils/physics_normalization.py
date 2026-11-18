"""Physics observation normalization derived from domain randomization."""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch


PHYSICS_PARAMETER_NAMES = (
    "rho",
    "mu",
    "yield_stress",
    "flow_index",
    "friction",
)

_DEFAULT_RANGES = {
    "rho": (1000.0, 2000.0),
    "mu": (0.001, 200.0),
    "yield_stress": (0.0, 200.0),
    "flow_index": (0.5, 1.2),
    "friction": (0.0, 0.5),
}


def _validated_range(name: str, values: Sequence[float]) -> Tuple[float, float]:
    low, high = float(values[0]), float(values[1])
    if not np.isfinite(low) or not np.isfinite(high) or high < low:
        raise ValueError(f"Invalid {name} normalization range: {values}")
    return low, high


def get_friction_range(cfg=None) -> Tuple[float, float]:
    dr_cfg = getattr(cfg, "domain_randomization", None) if cfg is not None else None
    actions = getattr(cfg, "actions", None) if cfg is not None else None
    is_slip_model = getattr(actions, "kinematic_boundary_friction_model", "") in (
        "navier", "hb_wall_traction"
    )
    values = (
        getattr(dr_cfg, "slip_length_range", None)
        if dr_cfg is not None and is_slip_model
        else getattr(dr_cfg, "friction_range", None) if dr_cfg is not None else None
    )
    return _validated_range("friction", values or _DEFAULT_RANGES["friction"])


def get_friction_log_scale(cfg=None) -> bool:
    dr_cfg = getattr(cfg, "domain_randomization", None) if cfg is not None else None
    if dr_cfg is None:
        return False
    actions = getattr(cfg, "actions", None) if cfg is not None else None
    if getattr(actions, "kinematic_boundary_friction_model", "") in (
        "navier", "hb_wall_traction"
    ):
        return bool(
            getattr(dr_cfg, "slip_length_log_scale", False)
        )
    return bool(getattr(dr_cfg, "friction_log_scale", False))


def get_physics_parameter_ranges(
    cfg=None,
    friction_range: Optional[Sequence[float]] = None,
) -> Dict[str, Tuple[float, float]]:
    dr_cfg = getattr(cfg, "domain_randomization", None) if cfg is not None else None
    ranges = {}
    for name in PHYSICS_PARAMETER_NAMES[:-1]:
        values = getattr(dr_cfg, f"{name}_range", None) if dr_cfg is not None else None
        ranges[name] = _validated_range(name, values or _DEFAULT_RANGES[name])
    ranges["friction"] = _validated_range(
        "friction",
        friction_range if friction_range is not None else get_friction_range(cfg),
    )
    return ranges


def get_mu_log_scale(cfg=None) -> bool:
    dr_cfg = getattr(cfg, "domain_randomization", None) if cfg is not None else None
    return bool(getattr(dr_cfg, "mu_log_scale", True))


def get_physics_normalization_parameters(
    cfg=None,
    friction_range: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    ranges = get_physics_parameter_ranges(cfg, friction_range)
    mu_log_scale = get_mu_log_scale(cfg)
    lower = np.asarray([ranges[name][0] for name in PHYSICS_PARAMETER_NAMES], dtype=np.float64)
    upper = np.asarray([ranges[name][1] for name in PHYSICS_PARAMETER_NAMES], dtype=np.float64)

    if mu_log_scale:
        if lower[1] <= 0.0:
            raise ValueError(f"Log-scale mu range must be positive: {ranges['mu']}")
        lower[1] = np.log(lower[1])
        upper[1] = np.log(upper[1])
    friction_log_scale = get_friction_log_scale(cfg)
    if friction_log_scale:
        if lower[4] <= 0.0:
            raise ValueError(f"Log-scale slip length range must be positive: {ranges['friction']}")
        lower[4] = np.log(lower[4])
        upper[4] = np.log(upper[4])

    center = (lower + upper) * 0.5
    half = (upper - lower) * 0.5
    half = np.where(half > 0.0, half, 1.0)
    return center, half, mu_log_scale


def normalize_physics_numpy(
    values,
    cfg=None,
    friction_range: Optional[Sequence[float]] = None,
) -> np.ndarray:
    raw = np.asarray(values, dtype=np.float32)
    if raw.shape[-1] != len(PHYSICS_PARAMETER_NAMES):
        raise ValueError(f"Expected physics values with final dimension 5, got {raw.shape}")

    center, half, mu_log_scale = get_physics_normalization_parameters(cfg, friction_range)
    friction_log_scale = get_friction_log_scale(cfg)
    transformed = raw.copy()
    if mu_log_scale:
        transformed[..., 1] = np.log(
            np.maximum(transformed[..., 1], np.finfo(transformed.dtype).tiny)
        )
    if friction_log_scale:
        transformed[..., 4] = np.log(
            np.maximum(transformed[..., 4], np.finfo(transformed.dtype).tiny)
        )
    return ((transformed - center) / half).astype(np.float32)


def normalize_physics_tensor(
    values: torch.Tensor,
    cfg=None,
    friction_range: Optional[Sequence[float]] = None,
) -> torch.Tensor:
    if values.shape[-1] != len(PHYSICS_PARAMETER_NAMES):
        raise ValueError(f"Expected physics values with final dimension 5, got {values.shape}")

    center, half, mu_log_scale = get_physics_normalization_parameters(cfg, friction_range)
    friction_log_scale = get_friction_log_scale(cfg)
    center_t = torch.as_tensor(center, dtype=values.dtype, device=values.device)
    half_t = torch.as_tensor(half, dtype=values.dtype, device=values.device)
    columns = [values[..., index] for index in range(values.shape[-1])]
    if mu_log_scale:
        columns[1] = torch.log(columns[1].clamp(min=torch.finfo(values.dtype).tiny))
    if friction_log_scale:
        columns[4] = torch.log(columns[4].clamp(min=torch.finfo(values.dtype).tiny))
    transformed = torch.stack(columns, dim=-1)
    return (transformed - center_t) / half_t


def get_physics_midpoints(
    cfg=None,
    friction_range: Optional[Sequence[float]] = None,
) -> np.ndarray:
    center, _, mu_log_scale = get_physics_normalization_parameters(cfg, friction_range)
    midpoint = center.copy()
    if mu_log_scale:
        midpoint[1] = np.exp(midpoint[1])
    if get_friction_log_scale(cfg):
        midpoint[4] = np.exp(midpoint[4])
    return midpoint.astype(np.float32)
