"""Reusable table-fluid task behavior shared without task inheritance."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

import rheo.macros as macros
from rheo.macros import NOWHERE, WATER


class TableFluidBehaviorMixin:
    """Behavior component for tasks using a table, board, and gathered fluid."""
    def _get_friction_range(self) -> Tuple[float, float]:
        dr_cfg = getattr(self.cfg, 'domain_randomization', None)
        if dr_cfg is not None:
            return tuple(dr_cfg.friction_range)
        return (0.0, 0.5)

    def _apply_friction(self, env_ids_np: np.ndarray, friction: np.ndarray):
        if len(self.taichi_env.statics) > 0:
            self.taichi_env.statics[0].set_friction(env_ids=env_ids_np, friction=friction)

    def _read_friction_values(self) -> np.ndarray:
        if len(self.taichi_env.statics) > 0:
            friction = self.taichi_env.statics[0].get_friction(env_ids=None)
            if np.isscalar(friction):
                return np.full(self.num_envs, friction, dtype=np.float32)
            return friction
        return np.full(self.num_envs, 0.5, dtype=np.float32)

    def _get_force_friction(self) -> Optional[float]:
        dr_cfg = getattr(self.cfg, 'domain_randomization', None)
        return dr_cfg.force_friction if dr_cfg is not None else None

    # ------------------------------------------------------------------ #
    # 场景构建（Gather 专属）
    # ------------------------------------------------------------------ #

    def setup_bodies(self):
        for body_cfg in self.cfg.scene.bodies:
            material = self.material or body_cfg.material
            material_const = (
                getattr(macros, material.upper(), WATER)
                if isinstance(material, str)
                else material
            )
            if body_cfg.type == 'from_file':
                self._load_body_from_file(body_cfg, material_const)
            elif body_cfg.type == 'cube':
                self.taichi_env.add_body(
                    type='cube', lower=body_cfg.lower, upper=body_cfg.upper,
                    material=material_const,
                )
            elif body_cfg.type == 'cylinder':
                self.taichi_env.add_body(
                    type='cylinder', center=body_cfg.center,
                    height=body_cfg.height, radius=body_cfg.radius,
                    material=material_const,
                )
            elif body_cfg.type == 'ball':
                self.taichi_env.add_body(
                    type='ball', center=body_cfg.center,
                    radius=body_cfg.radius, material=material_const,
                )
            else:
                raise ValueError(f"Unsupported body type: {body_cfg.type}")

    def _load_body_from_file(self, body_cfg, material_const):
        asset_dir = Path(__file__).parent.parent / "rheo_asset" / "targets"
        target_file = asset_dir / body_cfg.file
        if not target_file.exists():
            raise FileNotFoundError(
                f"预生成流体文件不存在: {target_file}\n"
                f"请先运行: python script/generate_gather_target.py"
            )
        loaded = np.load(target_file)
        self._pregenerated_particles = loaded['particles']
        print(f"[流体] 从文件加载: {target_file} ({len(self._pregenerated_particles)} 粒子)")
        self.taichi_env.add_body(
            type='nowhere', material=material_const,
            n_particles=len(self._pregenerated_particles),
        )

    def _randomize_agent(self, env_ids: Optional[List[int]] = None):
        """向量化随机化 agent 初始位置。"""
        if env_ids is None:
            env_ids = list(range(self.num_envs))
        n_envs = len(env_ids)
        if n_envs == 0:
            return

        actions_cfg = self.cfg.actions
        if getattr(actions_cfg, 'randomize_agent_pos', False):
            x = torch.empty(n_envs, device=self.device).uniform_(*actions_cfg.agent_pos_range_x)
            y = torch.empty(n_envs, device=self.device).uniform_(*actions_cfg.agent_pos_range_y)
            z = torch.empty(n_envs, device=self.device).uniform_(*actions_cfg.agent_pos_range_z)
            all_positions = torch.stack([x, y, z], dim=1)
        else:
            all_positions = (
                torch.tensor(self._agent_init_pos, dtype=torch.float32, device=self.device)
                .unsqueeze(0).expand(n_envs, -1).contiguous()
            )

        if self.agent is not None and len(self.agent.effectors) > 0:
            effector = self.agent.effectors[0]
            env_ids_t = torch.tensor(env_ids, dtype=torch.long, device=self.device)
            all_states = effector.get_state(env_ids=None, device=self.device)
            new_states = all_states[env_ids_t].clone()
            new_states[:, :3] = all_positions
            effector.set_state(new_states, env_ids=env_ids_t)
            if hasattr(effector, 'mesh') and effector.mesh is not None:
                effector.mesh.update_vertices(env_ids_t)

    def _randomize_fluid(self, env_ids: Optional[List[int]] = None):
        """流体位置随机化（支持 from_file 预生成分布和动态生成两种模式）。"""
        scene_cfg = self.cfg.scene
        if not getattr(scene_cfg, 'randomize_fluid_pos', False) or not self.taichi_env.has_particles:
            return
        if env_ids is None:
            env_ids = list(range(self.num_envs))
        if not env_ids:
            return

        if self._pregenerated_particles is not None:
            self._randomize_fluid_pregenerated(env_ids)
        else:
            self._randomize_fluid_dynamic(env_ids)

    def _randomize_fluid_pregenerated(self, env_ids: List[int]):
        """使用预生成分布进行全向量化流体随机化。"""
        scene_cfg = self.cfg.scene
        n_envs = len(env_ids)
        n_sim = self.taichi_env.simulator.n_particles
        n_pre = len(self._pregenerated_particles)
        n_p = min(n_pre, n_sim)
        fluid_y = getattr(scene_cfg, 'fluid_pos_y', 0.38)

        rx = np.random.uniform(*scene_cfg.fluid_pos_range_x, size=n_envs).astype(np.float32)
        rz = np.random.uniform(*scene_cfg.fluid_pos_range_z, size=n_envs).astype(np.float32)
        offsets = np.stack([rx, np.full(n_envs, fluid_y, dtype=np.float32), rz], axis=1)

        all_x = np.zeros((n_envs, n_sim, 3), dtype=np.float32)
        all_x[:, :n_p] = self._pregenerated_particles[np.newaxis, :n_p, :] + offsets[:, np.newaxis, :]
        if n_p < n_sim:
            all_x[:, n_p:] = np.array(NOWHERE, dtype=np.float32)

        all_used = np.zeros((n_envs, n_sim), dtype=np.int32)
        all_used[:, :n_p] = 1

        if not self._fluid_positions is not None:
            self._fluid_positions = {}
        for i, env_id in enumerate(env_ids):
            self._fluid_positions[env_id] = offsets[i]

        self.taichi_env.simulator.reset_env_with_particles(
            np.array(env_ids, dtype=np.int32), all_x, all_used
        )

    def _randomize_fluid_dynamic(self, env_ids: List[int]):
        """基于初始粒子分布映射到新随机位置。"""
        scene_cfg = self.cfg.scene
        n_envs = len(env_ids)
        n_sim = self.taichi_env.simulator.n_particles
        fluid_size = getattr(scene_cfg, 'fluid_size', (0.1, 0.04, 0.1))
        fluid_y = getattr(scene_cfg, 'fluid_pos_y', 0.38)

        x_pos = np.random.uniform(*scene_cfg.fluid_pos_range_x, size=n_envs).astype(np.float32)
        z_pos = np.random.uniform(*scene_cfg.fluid_pos_range_z, size=n_envs).astype(np.float32)
        centers = np.stack([x_pos, np.full(n_envs, fluid_y, dtype=np.float32), z_pos], axis=1)
        half_size = np.array(fluid_size, dtype=np.float32) / 2.0

        init_p = self._init_state['state']['x']
        init_p = init_p[0] if init_p.ndim == 3 else init_p
        init_lo, init_hi = init_p.min(axis=0), init_p.max(axis=0)
        init_range = np.where(init_hi - init_lo == 0, 1.0, init_hi - init_lo)

        all_x = np.zeros((n_envs, n_sim, 3), dtype=np.float32)
        all_used = np.zeros((n_envs, n_sim), dtype=np.int32)
        if not self._fluid_positions is not None:
            self._fluid_positions = {}

        for i, env_id in enumerate(env_ids):
            center = centers[i]
            lower, upper = center - half_size, center + half_size
            new_particles = lower + (init_p - init_lo) / init_range * (upper - lower)
            n_p = min(len(new_particles), n_sim)
            all_x[i, :n_p] = new_particles[:n_p]
            all_used[i, :n_p] = 1
            if n_p < n_sim:
                all_x[i, n_p:] = np.array(NOWHERE, dtype=np.float32)
            self._fluid_positions[env_id] = center

        self.taichi_env.simulator.reset_env_with_particles(
            np.array(env_ids, dtype=np.int32), all_x, all_used
        )

    def _on_step_update(self):
        if self._eval_enabled:
            self._update_eval_trackers()

    def _on_step_pre_reset(
        self, done_env_ids: List[int], done_mask: torch.Tensor, invalid_env_mask=None
    ):
        super()._on_step_pre_reset(done_env_ids, done_mask, invalid_env_mask)
        if self._eval_enabled:
            valid_done_mask = done_mask
            if invalid_env_mask is not None:
                valid_done_mask = done_mask & ~invalid_env_mask
            self._eval_log = self._collect_eval_metrics(
                valid_done_mask.nonzero(as_tuple=False).squeeze(-1)
            )

    def _on_step_build_info(self, info: dict, reset_env_ids: List[int], done_mask):
        if self._eval_enabled and done_mask is not None and self._eval_log:
            log_dict = info.get("log", {}) if isinstance(info.get("log"), dict) else {}
            log_dict.update(self._eval_log)
            info["log"] = log_dict
            self._eval_log = {}

    def _on_full_reset_clear_caches(self):
        self._last_obs_t = None
        self._target_region_last_count_batch = None
        self._gather_last_distance_batch = None
        self._gather_initial_distance_batch = None
        self._action_history_batch = None
        if self._gather_complete_counters_tensor is not None:
            self._gather_complete_counters_tensor.zero_()

        if self._eval_enabled:
            self._eval_collection_rate_sum.zero_()
            self._eval_step_count.zero_()
            self._eval_milestone_steps.fill_(-1)
            self._eval_distance_sum.zero_()
            self._eval_distance_steps.zero_()
            self._eval_initial_distance.fill_(float('nan'))
            self._eval_last_distance.fill_(float('nan'))

    def _on_partial_reset_clear_caches(self, env_ids: List[int], env_ids_t: torch.Tensor):
        for batch in (
            self._target_region_last_count_batch,
            self._gather_last_distance_batch,
            self._gather_initial_distance_batch,
        ):
            if batch is not None:
                batch[env_ids_t] = float('nan')
        if self._action_history_batch is not None:
            self._action_history_batch[env_ids_t] = 0.0
        if self._gather_complete_counters_tensor is not None:
            self._gather_complete_counters_tensor[env_ids_t] = 0

        if self._eval_enabled:
            self._eval_collection_rate_sum[env_ids_t] = 0.0
            self._eval_step_count[env_ids_t] = 0
            self._eval_milestone_steps[env_ids_t] = -1
            self._eval_distance_sum[env_ids_t] = 0.0
            self._eval_distance_steps[env_ids_t] = 0
            self._eval_initial_distance[env_ids_t] = float('nan')
            self._eval_last_distance[env_ids_t] = float('nan')

    # ------------------------------------------------------------------ #
    # 评估指标追踪（Gather 专属）
    # ------------------------------------------------------------------ #

    def _init_eval_trackers(self):
        eval_cfg = getattr(self.cfg, 'evaluation', None)
        self._eval_enabled = eval_cfg is not None and eval_cfg.enable
        if not self._eval_enabled:
            return

        self._eval_milestones = tuple(eval_cfg.milestones)
        terminal_ratio = self.cfg.terminations.gather_complete.params.get('particle_ratio', 0.97)
        self._eval_all_milestones = self._eval_milestones + (terminal_ratio,)
        n_ms = len(self._eval_all_milestones)

        self._eval_collection_rate_sum = torch.zeros(self.num_envs, device=self.device)
        self._eval_step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._eval_milestone_steps = torch.full(
            (self.num_envs, n_ms), -1, dtype=torch.long, device=self.device
        )
        self._eval_distance_sum = torch.zeros(self.num_envs, device=self.device)
        self._eval_distance_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._eval_initial_distance = torch.full(
            (self.num_envs,), float('nan'), device=self.device
        )
        self._eval_last_distance = torch.full(
            (self.num_envs,), float('nan'), device=self.device
        )

    def _update_eval_trackers(self):
        cr = self._current_collection_rate_batch
        if cr is None:
            return

        self._eval_step_count += 1
        self._eval_collection_rate_sum += cr

        cur_step = self._eval_step_count
        for i, threshold in enumerate(self._eval_all_milestones):
            not_reached = self._eval_milestone_steps[:, i] < 0
            mask = not_reached & (cr >= threshold)
            if mask.any():
                self._eval_milestone_steps[mask, i] = cur_step[mask]

        dist_batch = self._gather_last_distance_batch
        if dist_batch is not None:
            valid = ~torch.isnan(dist_batch)
            if valid.any():
                self._eval_distance_sum[valid] += dist_batch[valid]
                self._eval_distance_steps[valid] += 1
                first_seen = valid & torch.isnan(self._eval_initial_distance)
                if first_seen.any():
                    self._eval_initial_distance[first_seen] = dist_batch[first_seen]
                self._eval_last_distance[valid] = dist_batch[valid]

    def _collect_eval_metrics(self, done_indices: torch.Tensor) -> dict:
        cr = self._current_collection_rate_batch
        if cr is None:
            return {}

        log = {}
        steps = self._eval_step_count[done_indices].float().clamp(min=1)
        log["eval/final_collection_rate"] = cr[done_indices].clone()
        log["eval/avg_collection_rate"] = (
            self._eval_collection_rate_sum[done_indices] / steps
        ).clone()
        log["eval/trajectory_length"] = steps.clone()

        ms_steps = self._eval_milestone_steps[done_indices]
        for i, threshold in enumerate(self._eval_all_milestones):
            col = ms_steps[:, i].float()
            col = torch.where(col < 0, steps, col)
            pct_label = "final" if threshold == self._eval_all_milestones[-1] else f"{int(threshold * 100)}"
            log[f"eval/steps_to_{pct_label}pct"] = col.clone()

        d_steps = self._eval_distance_steps[done_indices].float().clamp(min=1)
        init_d = self._eval_initial_distance[done_indices]
        last_d = self._eval_last_distance[done_indices]
        avg_d = self._eval_distance_sum[done_indices] / d_steps
        log["eval/avg_distance"] = torch.nan_to_num(avg_d, nan=0.0).clone()
        log["eval/final_distance"] = torch.nan_to_num(last_d, nan=0.0).clone()
        log["eval/initial_distance"] = torch.nan_to_num(init_d, nan=0.0).clone()
        log["eval/distance_reduction"] = torch.nan_to_num(init_d - last_d, nan=0.0).clone()

        return log

    # ------------------------------------------------------------------ #
    # 其他
    # ------------------------------------------------------------------ #
