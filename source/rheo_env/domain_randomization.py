"""Shared domain-randomization configuration for all Rheo environments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


SamplingMethod = Literal["fixed", "domain_rand", "lhs", "sobol", "adaptive_dr"]


@dataclass
class DomainRandomizationCfg:
    """Single public configuration interface for physics sampling."""

    sampling_method: SamplingMethod = "fixed"

    rho_range: tuple[float, float] = (1000.0, 2000.0)
    mu_range: tuple[float, float] = (0.001, 100.0)
    mu_log_scale: bool = True
    yield_stress_range: tuple[float, float] = (0.0, 100.0)
    flow_index_range: tuple[float, float] = (0.5, 1.1)
    # Generic legacy fifth physics slot. Pouring maps this slot to wall
    # slip length b; Gather/SweepOff continue to use Coulomb friction.
    friction_range: tuple[float, float] = (0.0, 1.0)
    friction_log_scale: bool = False
    # Pouring-only wall slip length lambda (m). Gather/SweepOff use friction_range.
    slip_length_range: tuple[float, float] | None = None
    slip_length_log_scale: bool = False
    force_friction: float | None = None
    force_slip_length: float | None = None

    physics_pool_size: int = 256
    physics_pool_refresh_rollouts: int = 1

    # Adaptive DR settings, used only when sampling_method == "adaptive_dr".
    exploration_ratio: float = 0.3
    buffer_size: int = 4000
    update_interval: int = 50
    error_threshold: float = 0.02
    n_components: int = 10
    target_collection_rate: float = 0.99
    dynamic_target_collection_rate: bool = True
    dynamic_target_window: int = 200
    dynamic_target_margin: float = 0.05
    dynamic_target_min: float = 0.10
    min_samples_for_gmm: int = 50
    log_interval: int = 100
    gmm_weight_smoothing: float = 0.2
    max_component_weight: float = 0.25
    adaptive_exploration: bool = True
    high_error_alarm: float = 0.3
    max_exploration_ratio: float = 0.6
    buffer_decay_halflife: int = 1000
    gmm_reg_covar: float = 1e-3
    min_sampling_std: float = 0.05
