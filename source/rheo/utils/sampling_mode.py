"""Helpers for unified physics sampling mode selection."""

from __future__ import annotations

from typing import Any


VALID_SAMPLING_METHODS = (
    "fixed",
    "domain_rand",
    "lhs",
    "sobol",
    "adaptive_dr",
)


def canonicalize_sampling_method(method: Any) -> str:
    """Normalize user-facing sampling method names to a canonical value."""
    normalized = str(method or "").strip().lower()
    if normalized not in VALID_SAMPLING_METHODS:
        raise ValueError(
            f"未知 sampling_method={method!r}，可选：{VALID_SAMPLING_METHODS}"
        )
    return normalized


def resolve_sampling_method(dr_cfg: Any) -> str:
    """Resolve the sampling method from the sole public configuration object."""
    if dr_cfg is None:
        return "fixed"
    return canonicalize_sampling_method(dr_cfg.sampling_method)


def sampling_method_uses_dr(method: str) -> bool:
    """Return whether the method randomizes physics parameters."""
    return canonicalize_sampling_method(method) != "fixed"


def sampling_method_uses_adaptive(method: str) -> bool:
    """Return whether the method relies on AdaptiveSampler."""
    return canonicalize_sampling_method(method) == "adaptive_dr"


def sampling_method_to_strategy(method: str) -> str:
    """Map the public sampling method to a PhysicsSampler strategy."""
    method = canonicalize_sampling_method(method)
    if method == "fixed":
        return "uniform"
    if method == "domain_rand":
        return "uniform"
    if method == "adaptive_dr":
        return "uniform"
    return method
