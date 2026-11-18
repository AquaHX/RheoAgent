"""Shared wall-parameter behavior for fluid container tasks."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


class ContainerSlipWallBehaviorMixin:
    """Interpret the shared fifth physics parameter as wall slip length."""

    def _get_friction_range(self) -> Tuple[float, float]:
        dr_cfg = getattr(self.cfg, "domain_randomization", None)
        if dr_cfg is not None:
            return tuple(dr_cfg.slip_length_range or dr_cfg.friction_range)
        return (0.0, 0.1) if self._uses_fixed_slip_wall_model() else (0.0, 0.5)

    def _physics_wall_parameter_name(self) -> str:
        return "slip_length"

    def _get_wall_parameter_log_scale(self) -> bool:
        dr_cfg = getattr(self.cfg, "domain_randomization", None)
        return bool(getattr(dr_cfg, "slip_length_log_scale", False))

    def _uses_fixed_slip_wall_model(self) -> bool:
        return getattr(
            self.cfg.actions, "kinematic_boundary_friction_model", "coulomb"
        ) in ("navier", "hb_wall_traction")

    def _apply_friction(self, env_ids_np: np.ndarray, friction: np.ndarray):
        if self._uses_fixed_slip_wall_model():
            self.taichi_env.simulator.set_slip_length(
                env_ids=env_ids_np, slip_length=friction
            )
            return
        mesh = self._container_mesh()
        if mesh is not None:
            mesh.set_friction(env_ids=env_ids_np, friction=friction)

    def _read_friction_values(self) -> np.ndarray:
        if self._uses_fixed_slip_wall_model():
            values = self.taichi_env.simulator.get_slip_length(env_ids=None)
            return np.asarray(values, dtype=np.float32)

        dr_cfg = getattr(self.cfg, "domain_randomization", None)
        friction_range = dr_cfg.friction_range if dr_cfg is not None else (0.0, 0.5)
        default = float(sum(friction_range) / 2.0)
        mesh = self._container_mesh()
        if mesh is None:
            return np.full(self.num_envs, default, dtype=np.float32)
        friction = mesh.get_friction(env_ids=None)
        if np.isscalar(friction):
            return np.full(self.num_envs, friction, dtype=np.float32)
        return np.asarray(friction, dtype=np.float32)

    def _get_force_friction(self) -> Optional[float]:
        dr_cfg = getattr(self.cfg, "domain_randomization", None)
        forced = getattr(dr_cfg, "force_slip_length", None) if dr_cfg else None
        if forced is not None:
            return float(forced)
        if self._uses_fixed_slip_wall_model() and self._sampling_method == "fixed":
            material_slip = self._material_slip_length()
            if material_slip is not None:
                return material_slip
            return float(self.cfg.actions.kinematic_boundary_slip_length)
        return None

    def _material_slip_length(self) -> Optional[float]:
        """Probe-inferred slip length of the selected --material (rheo.macros.SLIP_LENGTH), if any."""
        from rheo.macros import LIQUID_BY_SYMBOL, SLIP_LENGTH

        material_id = LIQUID_BY_SYMBOL.get(str(self._resolve_material_name()).upper())
        if material_id is None or material_id not in SLIP_LENGTH:
            return None
        return float(SLIP_LENGTH[material_id])

    def _container_mesh(self):
        if self.agent is None or not self.agent.effectors:
            return None
        return self.agent.effectors[0].mesh


__all__ = ["ContainerSlipWallBehaviorMixin"]
