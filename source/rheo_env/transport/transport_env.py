"""Container transport environment."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from rheo.env_base import RheoEnvBase
from rheo.macros import *
from rheo_env.task_definitions import TRANSPORT_TASK
from rheo_env.container_slip_wall_behavior import ContainerSlipWallBehaviorMixin
from rheo_env.transport.mdp.terminations import compute_terminations
from rheo_env.transport.route_sampling import centered_route_x_pairs

from .transport_env_cfg import TransportEnvCfg


def sample_route_pairs(
    *,
    num_routes: int,
    position_range_x: tuple[float, float],
    position_range_z: tuple[float, float],
    min_distance: float,
    height: float,
    rng=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample independent start/target positions with a minimum separation."""
    if num_routes < 0:
        raise ValueError("num_routes must be non-negative")
    x_low, x_high = map(float, position_range_x)
    z_low, z_high = map(float, position_range_z)
    if x_low > x_high or z_low > z_high:
        raise ValueError("route position range lower bounds must not exceed upper bounds")
    max_distance = float(np.hypot(x_high - x_low, z_high - z_low))
    if min_distance < 0.0 or min_distance >= max_distance:
        raise ValueError("min_distance must be non-negative and geometrically feasible")
    rng = np.random if rng is None else rng
    lower = np.asarray((x_low, z_low), dtype=np.float64)
    upper = np.asarray((x_high, z_high), dtype=np.float64)
    start_xz = rng.uniform(lower, upper, size=(num_routes, 2))
    target_xz = rng.uniform(lower, upper, size=(num_routes, 2))
    unresolved = np.linalg.norm(target_xz - start_xz, axis=1) < float(min_distance)
    for _ in range(1000):
        if not unresolved.any():
            break
        target_xz[unresolved] = rng.uniform(
            lower,
            upper,
            size=(int(unresolved.sum()), 2),
        )
        unresolved = np.linalg.norm(target_xz - start_xz, axis=1) < float(min_distance)
    if unresolved.any():
        raise RuntimeError("failed to sample separated transport endpoints")
    starts = np.column_stack((start_xz[:, 0], np.full(num_routes, height), start_xz[:, 1]))
    targets = np.column_stack((target_xz[:, 0], np.full(num_routes, height), target_xz[:, 1]))
    return starts.astype(np.float32), targets.astype(np.float32)


def sample_wall_positions(
    *,
    starts: np.ndarray,
    targets: np.ndarray,
    endpoint_clearance: float,
    wall_height: float,
    rng=None,
) -> np.ndarray:
    """Sample one wall center strictly between each pair of route endpoints."""
    starts = np.asarray(starts, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    if starts.ndim != 2 or starts.shape[1] != 3 or targets.shape != starts.shape:
        raise ValueError("starts and targets must have matching shape (routes, 3)")

    clearance = float(endpoint_clearance)
    height = float(wall_height)
    if not math.isfinite(clearance) or clearance <= 0.0:
        raise ValueError("endpoint_clearance must be finite and positive")
    if not math.isfinite(height) or height <= 0.0:
        raise ValueError("wall_height must be finite and positive")

    route_delta = targets[:, [0, 2]] - starts[:, [0, 2]]
    route_distance = np.linalg.norm(route_delta, axis=1)
    if np.any(route_distance <= 2.0 * clearance):
        raise ValueError("route separation must exceed twice the wall clearance")

    rng = np.random if rng is None else rng
    lower = clearance / route_distance
    upper = 1.0 - lower
    interpolation = rng.uniform(lower, upper).astype(np.float32)
    wall_xz = starts[:, [0, 2]] + interpolation[:, None] * route_delta
    return np.column_stack(
        (
            wall_xz[:, 0],
            np.full(len(starts), 0.5 * height, dtype=np.float32),
            wall_xz[:, 1],
        )
    ).astype(np.float32)


def build_wall_observation_offsets(
    *,
    wall_thickness: float,
    wall_depth: float,
    cell_size: float,
    device,
) -> torch.Tensor:
    """Build a top-down point cloud covering the wall footprint."""
    thickness = float(wall_thickness)
    depth = float(wall_depth)
    cell = float(cell_size)
    if not all(
        math.isfinite(value) and value > 0.0
        for value in (thickness, depth, cell)
    ):
        raise ValueError("wall dimensions and cell_size must be finite and positive")

    x_samples = max(2, math.ceil(thickness / cell) + 1)
    z_samples = max(2, math.ceil(depth / cell) + 1)
    obstacle_x = torch.linspace(
        -0.5 * thickness, 0.5 * thickness, x_samples, device=device
    )
    obstacle_z = torch.linspace(-0.5 * depth, 0.5 * depth, z_samples, device=device)
    mesh_x, mesh_z = torch.meshgrid(obstacle_x, obstacle_z, indexing="ij")
    return torch.stack(
        (
            mesh_x.reshape(-1),
            torch.zeros_like(mesh_x).reshape(-1),
            mesh_z.reshape(-1),
        ),
        dim=1,
    )


class TransportEnv(ContainerSlipWallBehaviorMixin, RheoEnvBase):
    """Move a fluid-filled bowl to a target region."""

    cfg_class = TransportEnvCfg
    task_definition = TRANSPORT_TASK

    def __init__(
        self,
        cfg: Optional[TransportEnvCfg] = None,
        render_mode: Optional[str] = None,
        **kwargs,
    ):
        self.material = kwargs.pop("material", None)
        self._custom_target_path = kwargs.pop("target_particles_path", None)
        self._normalized_particles = np.empty((0, 3), dtype=np.float32)
        self._target_positions = np.empty((0, 3), dtype=np.float32)
        self._wall_positions = np.empty((0, 3), dtype=np.float32)
        self._target_particles_torch_cache = {}
        self.transport_state = None
        self._transport_last_target_distance_batch = None
        self._target_region_last_count_batch = None
        self._spill_max_count_batch = None
        super().__init__(cfg=cfg or TransportEnvCfg(), render_mode=render_mode, **kwargs)
        self._target_positions = np.tile(
            np.asarray((0.75, self.cfg.task.target_height, 0.50), dtype=np.float32),
            (self.num_envs, 1),
        )
        self._set_target_positions(range(self.num_envs), self._target_positions.copy())
        self._wall_positions = np.tile(
            np.asarray(
                (0.50, 0.5 * self.cfg.task.wall_height, 0.50), dtype=np.float32
            ),
            (self.num_envs, 1),
        )
        sensor_cell_size = float(
            self.cfg.observations.policy.grid_sensor_2d.params.get("cell_size", 0.02)
        )
        self._obstacle_sensor_offsets = build_wall_observation_offsets(
            wall_thickness=self.cfg.task.wall_thickness,
            wall_depth=self.cfg.task.wall_depth,
            cell_size=sensor_cell_size,
            device=self.device,
        )
        initial_starts = np.tile(
            np.asarray(self.cfg.actions.init_pos, dtype=np.float32),
            (self.num_envs, 1),
        )
        self._set_wall_positions(
            range(self.num_envs),
            self._midpoint_wall_positions(initial_starts, self._target_positions),
        )
        self._cache_done_collection_rates_enabled = True

    def _get_default_target_file(self) -> str:
        return ""

    # ------------------------------------------------------------------ #
    # Scene construction
    # ------------------------------------------------------------------ #

    def setup_statics(self):
        for static_cfg in self.cfg.scene.statics:
            material = static_cfg.material
            if isinstance(material, str):
                material = globals().get(material, RIGID)
            self.taichi_env.add_static(
                file=static_cfg.file,
                file_vis=static_cfg.file_vis,
                pos=static_cfg.pos,
                euler=static_cfg.euler,
                scale=static_cfg.scale,
                material=material,
                has_dynamics=static_cfg.has_dynamics,
                sdf_res=static_cfg.sdf_res,
                sdf_cell_size=static_cfg.sdf_cell_size,
                softness=static_cfg.softness,
            )

    def _post_build_setup(self):
        super()._post_build_setup()
        if len(self.taichi_env.statics) == 0:
            return
        env_ids = np.arange(self.num_envs, dtype=np.int32)
        friction = np.full(
            self.num_envs,
            float(self.cfg.scene.table_friction),
            dtype=np.float32,
        )
        self.taichi_env.statics[0].set_friction(
            env_ids=env_ids,
            friction=friction,
        )

    def setup_bodies(self):
        for body_cfg in self.cfg.scene.bodies:
            if body_cfg.type != "from_file":
                raise ValueError(
                    f"Transport only supports from_file bodies, got {body_cfg.type!r}"
                )
            project_root = Path(__file__).resolve().parents[3]
            file_path = project_root / body_cfg.file
            if not file_path.exists():
                raise FileNotFoundError(f"Transport particle file not found: {file_path}")
            data = np.load(file_path)
            self._normalized_particles = np.asarray(data["particles"], dtype=np.float32)
            if "particle_volume_m3" in data:
                expected_volume = (0.5 * float(self.cfg.mpm_grid_cell_size)) ** 3
                actual_volume = float(data["particle_volume_m3"])
                if not np.isclose(actual_volume, expected_volume, rtol=1e-5, atol=0.0):
                    raise ValueError(
                        f"Transport particle asset uses p_vol={actual_volume:.9g}, "
                        f"expected {expected_volume:.9g}"
                    )
            material_name = self.material or body_cfg.material
            material = globals().get(str(material_name).upper(), WATER)
            self.taichi_env.add_body(
                type="from_file",
                file=str(file_path),
                material=material,
                agent_relative=True,
                agent_offset=tuple(self._agent_init_pos),
            )

    # ------------------------------------------------------------------ #
    # Reset and target placement
    # ------------------------------------------------------------------ #

    def _randomize_on_reset(self, env_ids: Optional[List[int]] = None):
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        task_cfg = self.cfg.task
        if task_cfg.fixed_route_distance is None:
            starts, targets = sample_route_pairs(
                num_routes=len(env_ids),
                position_range_x=task_cfg.route_position_range_x,
                position_range_z=task_cfg.route_position_range_z,
                min_distance=task_cfg.min_route_distance,
                height=task_cfg.target_height,
            )
        else:
            table_center = self.cfg.scene.statics[0].pos
            start_x, target_x = centered_route_x_pairs(
                num_routes=len(env_ids),
                distance=task_cfg.fixed_route_distance,
                position_range_x=task_cfg.route_position_range_x,
                center_x=table_center[0],
            )
            route_y = np.full(
                len(env_ids), task_cfg.target_height, dtype=np.float32
            )
            route_z = np.full(len(env_ids), table_center[2], dtype=np.float32)
            starts = np.column_stack((start_x, route_y, route_z))
            targets = np.column_stack((target_x, route_y, route_z))
        self._set_agent_and_particles_positions(env_ids, starts)
        self._set_target_positions(env_ids, targets)
        walls = sample_wall_positions(
            starts=starts,
            targets=targets,
            endpoint_clearance=task_cfg.wall_endpoint_clearance,
            wall_height=task_cfg.wall_height,
        )
        self._set_wall_positions(env_ids, walls)
        self._randomize_physical_params(env_ids)

    def _set_agent_and_particles_positions(self, env_ids, positions) -> None:
        env_ids = list(env_ids)
        positions_t = torch.as_tensor(
            positions, dtype=torch.float32, device=self.device
        )
        if tuple(positions_t.shape) != (len(env_ids), 3):
            raise ValueError(
                f"agent positions must have shape {(len(env_ids), 3)}, "
                f"got {tuple(positions_t.shape)}"
            )

        effector = self.agent.effectors[0]
        env_ids_t = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        checkpoint = effector.get_ckpt(env_ids=env_ids_t, device=self.device)
        checkpoint["pos"].copy_(positions_t)
        checkpoint["quat"][:] = torch.as_tensor(
            (1.0, 0.0, 0.0, 0.0),
            dtype=checkpoint["quat"].dtype,
            device=self.device,
        )
        checkpoint["v"].zero_()
        checkpoint["w"].zero_()
        effector.set_ckpt(checkpoint, env_ids=env_ids_t)
        effector.update_latest_pos(env_ids_t)
        if effector.mesh is not None:
            effector.mesh.update_vertices(env_ids_t)

        n_sim = self.taichi_env.simulator.n_particles
        n_active = min(len(self._normalized_particles), n_sim)
        all_x = np.tile(np.asarray(NOWHERE, dtype=np.float32), (len(env_ids), n_sim, 1))
        all_used = np.zeros((len(env_ids), n_sim), dtype=np.int32)
        local = self._normalized_particles[:n_active]
        for index, position in enumerate(positions_t.detach().cpu().numpy()):
            all_x[index, :n_active] = local + position
            all_used[index, :n_active] = 1
        self.taichi_env.simulator.reset_env_with_particles(
            np.asarray(env_ids, dtype=np.int32), all_x, all_used
        )

    def _set_target_positions(self, env_ids, positions) -> None:
        env_ids = np.asarray(list(env_ids), dtype=np.int32)
        positions = np.asarray(positions, dtype=np.float32)
        if positions.shape != (len(env_ids), 3):
            raise ValueError(
                f"target positions must have shape {(len(env_ids), 3)}, "
                f"got {positions.shape}"
            )
        self.region_manager.set_positions(env_ids=env_ids, positions=positions)
        if self._target_positions.shape != (self.num_envs, 3):
            self._target_positions = np.zeros((self.num_envs, 3), dtype=np.float32)
        self._target_positions[env_ids] = positions
        for env_id in env_ids:
            stale_keys = [
                key for key in self._target_particles_torch_cache if key[0] == int(env_id)
            ]
            for key in stale_keys:
                del self._target_particles_torch_cache[key]

    def _midpoint_wall_positions(self, starts, targets) -> np.ndarray:
        starts = np.asarray(starts, dtype=np.float32)
        targets = np.asarray(targets, dtype=np.float32)
        if starts.shape != targets.shape or starts.ndim != 2 or starts.shape[1] != 3:
            raise ValueError("starts and targets must have matching shape (routes, 3)")
        walls = 0.5 * (starts + targets)
        walls[:, 1] = 0.5 * float(self.cfg.task.wall_height)
        return walls

    def _set_wall_positions(self, env_ids, positions) -> None:
        env_ids = np.asarray(list(env_ids), dtype=np.int32)
        positions = np.asarray(positions, dtype=np.float32)
        if positions.shape != (len(env_ids), 3):
            raise ValueError(
                f"wall positions must have shape {(len(env_ids), 3)}, got {positions.shape}"
            )
        if not np.isfinite(positions).all():
            raise ValueError("wall positions must be finite")
        wall_index = int(self.cfg.scene.wall_static_index)
        if wall_index >= len(self.taichi_env.statics):
            raise IndexError(f"wall_static_index {wall_index} is not present in scene statics")
        self.taichi_env.statics[wall_index].set_position(
            env_ids=env_ids,
            position=positions,
        )
        if self._wall_positions.shape != (self.num_envs, 3):
            self._wall_positions = np.zeros((self.num_envs, 3), dtype=np.float32)
        self._wall_positions[env_ids] = positions

    def set_episode_initial_positions(
        self,
        env_ids,
        agent_positions,
        target_positions,
        wall_positions=None,
    ):
        """Set deterministic route endpoints for evaluation."""
        self._set_agent_and_particles_positions(env_ids, agent_positions)
        self._set_target_positions(env_ids, target_positions)
        walls = (
            self._midpoint_wall_positions(agent_positions, target_positions)
            if wall_positions is None
            else wall_positions
        )
        self._set_wall_positions(env_ids, walls)

    def _get_target_particles(self) -> torch.Tensor:
        local = torch.as_tensor(
            self._normalized_particles, dtype=torch.float32, device=self.device
        )
        targets = torch.as_tensor(
            self._target_positions, dtype=torch.float32, device=self.device
        )
        return local.unsqueeze(0) + targets.unsqueeze(1)

    def _get_target_particles_for_env(self, env_id: int) -> np.ndarray:
        return self._normalized_particles + self._target_positions[int(env_id)]

    def _get_obstacle_particles(self) -> torch.Tensor:
        centers = torch.as_tensor(
            self._wall_positions, dtype=torch.float32, device=self.device
        )
        return self._obstacle_sensor_offsets.unsqueeze(0) + centers.unsqueeze(1)

    # ------------------------------------------------------------------ #
    # MDP delegation and reset state
    # ------------------------------------------------------------------ #

    def compute_rewards(self) -> torch.Tensor:
        from rheo_env.transport.mdp.rewards import compute_rewards

        return compute_rewards(self, self._reward_terms)

    def check_terminations(self):
        return compute_terminations(self, self._termination_terms)

    def _on_full_reset_clear_caches(self):
        self._transport_last_target_distance_batch = None
        self._target_region_last_count_batch = None
        self._spill_max_count_batch = None
        self.transport_state = None
        self._target_particles_torch_cache.clear()

    def _on_partial_reset_clear_caches(self, env_ids: List[int], env_ids_t: torch.Tensor):
        for state in (
            self._transport_last_target_distance_batch,
            self._target_region_last_count_batch,
            self._spill_max_count_batch,
        ):
            if state is not None:
                state[env_ids_t] = float("nan")
        if self.transport_state is not None:
            self.transport_state.reset(env_ids_t)
        for env_id in env_ids:
            stale_keys = [
                key for key in self._target_particles_torch_cache if key[0] == int(env_id)
            ]
            for key in stale_keys:
                del self._target_particles_torch_cache[key]


__all__ = [
    "TransportEnv",
    "build_wall_observation_offsets",
    "sample_route_pairs",
    "sample_wall_positions",
]
