"""Compile user-facing environment configs into canonical runtime configs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from rheo.utils.sampling_mode import (
    resolve_sampling_method,
    sampling_method_to_strategy,
    sampling_method_uses_adaptive,
    sampling_method_uses_dr,
)


@dataclass(frozen=True)
class ResolvedSamplingConfig:
    """Canonical physics-sampling settings used by the runtime."""

    method: str
    strategy: str
    domain_randomization_enabled: bool
    adaptive_sampling_enabled: bool


@dataclass(frozen=True)
class ResolvedEnvConfig:
    """Immutable, normalized view of a user-facing environment config."""

    source: Any
    dim: int
    max_episode_length: int
    particle_density: float
    n_obs_ptcls_per_body: int
    gravity: tuple[float, float, float]
    mpm_domain_min: tuple[float, float, float]
    mpm_domain_max: tuple[float, float, float]
    mpm_grid_cell_size: float
    simulator_step_time: float
    mpm_dt_safety_factor: float
    mpm_max_viscosity: float
    mpm_liquid_j_bounds: tuple[float, float] | None
    mpm_min_density: float | None
    mpm_max_dynamic_viscosity: float | None
    mpm_implicit_viscosity_enabled: bool
    mpm_implicit_viscosity_iterations: int
    mpm_implicit_viscosity_theta: float
    mpm_flip_pic_damping_rate: float | None
    mpm_particle_redistribution_iterations: int
    num_envs: int
    seed: int
    decimation: int
    loss_type: str
    loss_enabled: bool
    ckpt_dest: str
    is_finite_horizon: bool
    sampling: ResolvedSamplingConfig


class ConfigCompiler:
    """Normalize public config objects at the runtime boundary."""

    @classmethod
    def compile(cls, cfg: Any) -> ResolvedEnvConfig:
        if isinstance(cfg, ResolvedEnvConfig):
            return cfg
        if cfg is None:
            raise TypeError("cfg must be an environment config, not None")

        domain_randomization = getattr(cfg, "domain_randomization", None)
        method = resolve_sampling_method(domain_randomization)
        sampling = ResolvedSamplingConfig(
            method=method,
            strategy=sampling_method_to_strategy(method),
            domain_randomization_enabled=sampling_method_uses_dr(method),
            adaptive_sampling_enabled=sampling_method_uses_adaptive(method),
        )
        viscous_cfl_enabled = bool(getattr(cfg, "mpm_viscous_cfl_enabled", False))
        implicit_viscosity_enabled = bool(
            getattr(cfg, "mpm_implicit_viscosity_enabled", False)
        )
        implicit_iterations = int(
            getattr(cfg, "mpm_implicit_viscosity_iterations", 8)
        )
        implicit_theta = float(
            getattr(cfg, "mpm_implicit_viscosity_theta", 1.0)
        )
        flip_pic_damping_rate = getattr(cfg, "mpm_flip_pic_damping_rate", None)
        if flip_pic_damping_rate is not None:
            flip_pic_damping_rate = float(flip_pic_damping_rate)
            if not math.isfinite(flip_pic_damping_rate) or flip_pic_damping_rate < 0.0:
                raise ValueError(
                    "mpm_flip_pic_damping_rate must be finite and non-negative"
                )
        if implicit_iterations < 1:
            raise ValueError("mpm_implicit_viscosity_iterations must be positive")
        if not math.isfinite(implicit_theta) or not 0.0 < implicit_theta <= 1.0:
            raise ValueError("mpm_implicit_viscosity_theta must be in (0, 1]")
        from rheo.simulators.particle_redistribution import validate_redistribution_iterations

        redistribution_iterations = validate_redistribution_iterations(
            getattr(cfg, "mpm_particle_redistribution_iterations", 0)
        )
        if redistribution_iterations and cfg.dim != 3:
            raise ValueError("particle redistribution requires dim=3")
        max_viscosity = float(getattr(cfg, "mpm_max_viscosity", 200.0))
        if not math.isfinite(max_viscosity) or max_viscosity <= 0.0:
            raise ValueError("mpm_max_viscosity must be finite and positive")
        min_density = None
        max_dynamic_viscosity = None
        if viscous_cfl_enabled and not implicit_viscosity_enabled:
            if domain_randomization is None:
                raise ValueError(
                    "mpm_viscous_cfl_enabled requires domain_randomization ranges"
                )
            min_density = float(min(domain_randomization.rho_range))
            max_dynamic_viscosity = max_viscosity

        return ResolvedEnvConfig(
            source=cfg,
            dim=cfg.dim,
            max_episode_length=cfg.max_episode_length,
            particle_density=cfg.particle_density,
            n_obs_ptcls_per_body=cfg.n_obs_ptcls_per_body,
            gravity=tuple(cfg.gravity),
            mpm_domain_min=tuple(cfg.mpm_domain_min),
            mpm_domain_max=tuple(cfg.mpm_domain_max),
            mpm_grid_cell_size=cfg.mpm_grid_cell_size,
            simulator_step_time=cfg.simulator_step_time,
            mpm_dt_safety_factor=cfg.mpm_dt_safety_factor,
            mpm_max_viscosity=max_viscosity,
            mpm_liquid_j_bounds=(None if getattr(cfg, "mpm_liquid_j_bounds", None) is None
                                 else tuple(float(v) for v in cfg.mpm_liquid_j_bounds)),
            mpm_min_density=min_density,
            mpm_max_dynamic_viscosity=max_dynamic_viscosity,
            mpm_implicit_viscosity_enabled=implicit_viscosity_enabled,
            mpm_implicit_viscosity_iterations=implicit_iterations,
            mpm_implicit_viscosity_theta=implicit_theta,
            mpm_flip_pic_damping_rate=flip_pic_damping_rate,
            mpm_particle_redistribution_iterations=redistribution_iterations,
            num_envs=cfg.num_envs,
            seed=cfg.seed,
            decimation=cfg.decimation,
            loss_type=cfg.loss_type,
            loss_enabled=cfg.loss_enabled,
            ckpt_dest=cfg.ckpt_dest,
            is_finite_horizon=cfg.is_finite_horizon,
            sampling=sampling,
        )
