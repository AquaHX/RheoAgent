# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Pouring 环境 - 流体倾倒任务

子类职责（仅保留 Pouring 特有逻辑）：
  - 摩擦力接口：作用于 agent cup mesh（effector.mesh）
  - 场景构建：目标杯子（statics）、流体粒子（from_file）
  - 随机化：agent+粒子 → target cup → physics
  - 目标占用观测：在目标杯（statics[0]）位置绘制杯口实心圆（俯视最大外围轮廓），投影到 grid_sensor target 通道
  - 部分重置时的 per-env 缓存清理

通用功能均已由 RheoEnvBase 实现：
  step / reset / _get_obs / _get_physics_params / _randomize_physical_params /
  _sample_physics_batch / _log_physics_pool / _record_adaptive_sampler /
  _clip_action_at_boundary / setup_agent / setup_boundary / setup_renderer /
  set_physical_props / set_rollout_length / set_log_dir 等。
"""

from typing import Optional, Dict, Tuple, List
import numpy as np
import torch
from pathlib import Path

from rheo.env_base import RheoEnvBase
from rheo_env.task_definitions import POURING_TASK
from rheo_env.container_slip_wall_behavior import ContainerSlipWallBehaviorMixin
from rheo.macros import *

from .pouring_env_cfg import PouringEnvCfg
from rheo_env.pouring.mdp.terminations import compute_terminations


def validate_particle_asset_grid_compatibility(data, grid_cell_size, asset_name):
    """Reject NPZ assets whose reference volume does not match the MPM grid."""
    if 'particle_volume_m3' not in data:
        return
    asset_particle_volume = float(data['particle_volume_m3'])
    expected_particle_volume = (0.5 * float(grid_cell_size)) ** 3
    if not np.isclose(
        asset_particle_volume,
        expected_particle_volume,
        rtol=1e-5,
        atol=0.0,
    ):
        raise ValueError(
            f"Particle asset {asset_name} was generated for "
            f"p_vol={asset_particle_volume:.9g} m^3, but the current "
            f"MPM grid requires p_vol={expected_particle_volume:.9g} m^3 "
            f"(dx={float(grid_cell_size):.9g} m)."
        )


class PouringEnv(ContainerSlipWallBehaviorMixin, RheoEnvBase):
    """Pouring 环境 - 流体倾倒任务。
    
    控制 agent（倾倒杯）将流体倒入目标杯子。
    所有操作统一处理为 (num_envs, ...) 形状。
    """
    
    cfg_class = PouringEnvCfg
    task_definition = POURING_TASK
    
    def __init__(
        self,
        cfg: Optional[PouringEnvCfg] = None,
        render_mode: Optional[str] = None,
        **kwargs,
    ):
        # 在 super().__init__() 之前设置 material 和自定义目标路径，
        # 因为 build_env() 在 super().__init__() 内部调用，需要这两个属性。
        self.material = kwargs.pop('material', None)
        self._custom_target_path = kwargs.pop('target_particles_path', None)
        self._target_positions = {}
        self._target_disk_norm = None
        self._pour_over_counters_tensor = None
        self._completion_bonus_given_batch = None
        self._sinkhorn_last_loss_batch = None
        self._target_region_last_count_batch = None
        self._spillage_last_count_batch = None
        self._action_history_batch = None
        if cfg is None:
            cfg = PouringEnvCfg()
        
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        self._bind_runtime_state()
        
        # Pouring 专属：物理参数归一化调试
        self._physics_debug_enabled = False
        self._physics_debug_samples: list = []

    def _get_default_target_file(self) -> str:
        # Pour 不再使用预生成的粒子云作为 target：
        #   - 没有任何奖励项消费目标粒子（sinkhorn 已禁用，区域奖励用 mesh SDF，pour_over 用高度阈值）
        #   - grid_sensor 的 "target" 通道改为在目标杯位置绘制杯口实心圆（见 _build_target_disk）
        # 返回空串 → 基类不加载 pour_target.npz 作为 target_particles（target_particles 保持 None）。
        # 注意：pour_target.npz 仍作为“初始流体”通过 scene.bodies 配置加载，与此处无关。
        return ""

    # ------------------------------------------------------------------ #
    # 场景构建（Pouring 专属）
    # ------------------------------------------------------------------ #
    
    def setup_statics(self):
        statics_cfg = self.cfg.scene.statics
        
        for i, static_cfg in enumerate(statics_cfg):
            material = static_cfg.material
            if isinstance(material, str):
                material = globals().get(material, RIGID)
            
            pos = list(static_cfg.pos)
            if i == 0:
                scene_cfg = self.cfg.scene
                if getattr(scene_cfg, 'randomize_target_pos', False):
                    pos[0] = np.random.uniform(*scene_cfg.target_pos_range_x)
                    pos[1] = scene_cfg.target_pos_range_y
                    pos[2] = np.random.uniform(*scene_cfg.target_pos_range_z)
                    if self.target_particles is not None:
                        offset = (
                            np.array(pos, dtype=np.float32)
                            - np.array(static_cfg.pos, dtype=np.float32)
                        )
                        self.target_particles = (
                            self.target_particles
                            + torch.from_numpy(offset).to(self.device)
                        )
            
            self.taichi_env.add_static(
                file=static_cfg.file,
                file_vis=getattr(static_cfg, 'file_vis', None),
                pos=tuple(pos),
                euler=static_cfg.euler,
                scale=static_cfg.scale,
                material=material,
                has_dynamics=static_cfg.has_dynamics,
                sdf_res=getattr(static_cfg, 'sdf_res', 128),
                sdf_cell_size=getattr(static_cfg, 'sdf_cell_size', 0.003),
                softness=getattr(static_cfg, 'softness', 0.0),
            )
        
        if self.target_particles is not None:
            self._setup_target_visualization()

        # 在目标杯位置缓存“杯口实心圆(disk)”，作为 grid_sensor 'target' 通道占用源
        self._build_target_disk()

    def _build_target_disk(self, step_ratio: float = 0.125):
        """缓存目标杯“杯口实心圆(disk)”点（相对杯子原点），作为 grid_sensor 'target' 通道占用源。

        半径取 statics[0] 可视化 mesh 的 xz 包围盒半径（mesh_bounds 已含 scale）；在该圆内
        以方格点阵采样并裁剪成圆（步长 step_ratio*radius 远小于 grid cell=0.02m），确保投影
        到占用图后内部像素被完整填充而非只有轮廓。grid_sensor 仅用 xz 足迹光栅化、忽略 y，
        故 y 取杯口（mesh 顶）高度仅为语义清晰。运行时（_get_target_particles）按各 env 实际
        杯子位置平移回世界系，即“随 pour 位置移动的杯口实心圆”。
        """
        self._target_disk_norm = None
        if len(self.taichi_env.statics) == 0:
            return
        static0 = self.taichi_env.statics[0]
        mesh_min, mesh_max = static0.mesh_bounds                       # 世界系、基准位置（已 scale）
        base_pos = np.asarray(static0.get_position(env_ids=0), dtype=np.float32)
        rx = 0.5 * float(mesh_max[0] - mesh_min[0])                    # xz 半径 = 杯口外缘
        rz = 0.5 * float(mesh_max[2] - mesh_min[2])
        radius = 0.5 * (rx + rz)
        y_rim = float(mesh_max[1] - base_pos[1])                       # 杯口高度（相对杯子原点）
        step = max(radius * step_ratio, 1e-4)                         # 点阵步长，远小于 grid cell
        lin = np.arange(-radius, radius + step, step, dtype=np.float32)
        gx, gz = np.meshgrid(lin, lin)
        mask = (gx * gx + gz * gz) <= (radius * radius)               # 裁剪成圆 → 实心 disk
        px = gx[mask]
        pz = gz[mask]
        disk = np.stack([px, np.full_like(px, y_rim), pz], axis=1).astype(np.float32)
        self._target_disk_norm = torch.from_numpy(
            np.ascontiguousarray(disk)
        ).to(dtype=DTYPE_TC, device=self.device)

    def _setup_target_visualization(self):
        if self.target_particles is None:
            return
        if hasattr(self.taichi_env, 'renderer') and self.taichi_env.renderer is not None:
            self.taichi_env.renderer.set_target_particles(
                self.target_particles.cpu().numpy(),
                color=[0.0, 1.0, 0.0, 0.6],
            )
    
    def setup_bodies(self):
        """加载流体粒子（仅支持 from_file 模式）。"""
        for body_cfg in self.cfg.scene.bodies:
            material = self.material or body_cfg.material
            material_const = globals().get(
                material.upper() if isinstance(material, str) else str(material), WATER
            )
            if body_cfg.type != 'from_file':
                raise ValueError(f"Only 'from_file' body type is supported. Got: {body_cfg.type}")
            
            project_root = Path(__file__).parent.parent.parent.parent
            file_path = project_root / body_cfg.file
            if not file_path.exists():
                raise FileNotFoundError(f"Particle file not found: {file_path}")
            
            data = np.load(file_path)
            self._normalized_particles = data['particles'].astype(np.float32)
            validate_particle_asset_grid_compatibility(
                data, self.cfg.mpm_grid_cell_size, file_path.name
            )
            agent_pos = self._agent_init_pos
            material_name = material.upper() if isinstance(material, str) else str(material)
            print(
                f"[PouringEnv] Loading particles from: {file_path.name} (material: {material_name})\n"
                f"             Particles: {len(self._normalized_particles)}\n"
                f"             Agent pos: ({agent_pos[0]:.3f}, {agent_pos[1]:.3f}, {agent_pos[2]:.3f})"
            )
            self.taichi_env.add_body(
                type='from_file',
                file=str(file_path),
                material=material_const,
                agent_relative=body_cfg.agent_relative,
                agent_offset=tuple(agent_pos),
            )
    
    # ------------------------------------------------------------------ #
    # 随机化（Pouring 专属顺序：agent+粒子 → target cup → physics）
    # ------------------------------------------------------------------ #
    
    def _randomize_on_reset(self, env_ids: Optional[List[int]] = None):
        if env_ids is None:
            env_ids = list(range(self.num_envs))
        self._randomize_agent_and_particles(env_ids)
        self._randomize_target(env_ids)
        self._randomize_physical_params(env_ids)
    
    def _randomize_agent_and_particles(self, env_ids: Optional[List[int]] = None):
        """向量化随机化 agent 位置并将粒子重置到 agent 附近。"""
        if env_ids is None:
            env_ids = list(range(self.num_envs))
        n_envs = len(env_ids)
        if n_envs == 0:
            return
        
        actions_cfg = self.cfg.actions
        if getattr(actions_cfg, 'randomize_agent_pos', False):
            all_positions = torch.stack([
                torch.tensor([
                    np.random.uniform(*actions_cfg.agent_pos_range_x),
                    np.random.uniform(*actions_cfg.agent_pos_range_y),
                    np.random.uniform(*actions_cfg.agent_pos_range_z),
                ], dtype=torch.float32, device=self.device)
                for _ in range(n_envs)
            ])
        else:
            all_positions = (
                torch.tensor(self._agent_init_pos, dtype=torch.float32, device=self.device)
                .unsqueeze(0).expand(n_envs, -1)
            )

        self._set_agent_and_particles_positions(env_ids, all_positions)

    def _set_agent_and_particles_positions(self, env_ids, positions):
        """Set source-cup positions and reset each lane's particles with it."""
        env_ids = list(env_ids)
        n_envs = len(env_ids)
        if n_envs == 0:
            return
        all_positions = torch.as_tensor(
            positions, dtype=torch.float32, device=self.device
        )
        if tuple(all_positions.shape) != (n_envs, 3):
            raise ValueError(
                f"agent positions must have shape {(n_envs, 3)}, "
                f"got {tuple(all_positions.shape)}"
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
        
        if not self.taichi_env.has_particles:
            return
        
        n_sim = self.taichi_env.simulator.n_particles
        n_settled = len(self._normalized_particles)
        padding = (
            np.tile(np.array(NOWHERE, dtype=np.float32), (n_sim - n_settled, 1))
            if n_settled < n_sim else None
        )
        base_used = np.zeros(n_sim, dtype=np.int32)
        base_used[:min(n_settled, n_sim)] = 1

        all_x = np.zeros((n_envs, n_sim, 3), dtype=np.float32)
        all_used = np.tile(base_used, (n_envs, 1))
        
        for i, pos in enumerate(all_positions):
            pos_np = pos.cpu().numpy() if isinstance(pos, torch.Tensor) else pos
            settled = self._normalized_particles + pos_np
            if n_settled < n_sim:
                all_x[i] = np.vstack([settled, padding])
            elif n_settled > n_sim:
                all_x[i] = settled[:n_sim]
            else:
                all_x[i] = settled
        
        self.taichi_env.simulator.reset_env_with_particles(
            np.array(env_ids, dtype=np.int32), all_x, all_used
        )
    
    def _randomize_target(self, env_ids: Optional[List[int]] = None):
        """随机化目标杯子（statics[0]）位置，并同步 region manager。"""
        scene_cfg = self.cfg.scene
        if not getattr(scene_cfg, 'randomize_target_pos', False):
            return
        if env_ids is None:
            env_ids = list(range(self.num_envs))
        n_envs = len(env_ids)
        if n_envs == 0:
            return
        
        all_positions = np.stack([
            np.array([
                np.random.uniform(*scene_cfg.target_pos_range_x),
                scene_cfg.target_pos_range_y,
                np.random.uniform(*scene_cfg.target_pos_range_z),
            ], dtype=np.float32)
            for _ in range(n_envs)
        ])

        self._set_target_positions(env_ids, all_positions)

    def _set_target_positions(self, env_ids, positions):
        """Set target-cup positions and synchronize its containment region."""
        env_ids = list(env_ids)
        n_envs = len(env_ids)
        if n_envs == 0:
            return
        all_positions = np.asarray(positions, dtype=np.float32)
        if all_positions.shape != (n_envs, 3):
            raise ValueError(
                f"target positions must have shape {(n_envs, 3)}, "
                f"got {all_positions.shape}"
            )

        env_ids_np = np.array(env_ids, dtype=np.int32)
        if len(self.taichi_env.statics) > 0:
            self.taichi_env.statics[0].set_position(env_ids=env_ids_np, position=all_positions)
        
        if self.region_manager is not None:
            self.region_manager.sync_positions(env_ids=env_ids_np)
        
        if self._target_positions is None:
            self._target_positions = {}
        for i, env_id in enumerate(env_ids):
            self._target_positions[env_id] = all_positions[i]

    def set_episode_initial_positions(
        self,
        env_ids,
        agent_positions,
        target_positions,
    ):
        """Set deterministic source/target positions for freshly reset lanes."""
        env_ids = list(env_ids)
        self._set_agent_and_particles_positions(env_ids, agent_positions)
        self._set_target_positions(env_ids, target_positions)
    
    # ------------------------------------------------------------------ #
    # 观测（Pouring 专属：target 通道 = 目标杯杯口实心圆，随 statics[0] 位置移动）
    # ------------------------------------------------------------------ #

    def _get_target_particles(self) -> torch.Tensor:
        """返回 (num_envs, n_points, 3)：随各 env 杯子位置平移的杯口实心圆(disk)。

        即目标杯在垂直投影下的最大外围轮廓（实际俯视感知）。供 grid_sensor 'target'
        通道光栅化（仅用 xz 足迹）。不再依赖预生成粒子云。
        """
        disk = self._target_disk_norm
        if disk is None:
            # 退化：无目标杯 → 返回单个零点，使 target 通道为空而非崩溃
            return torch.zeros((self.num_envs, 1, 3), dtype=DTYPE_TC, device=self.device)
        if len(self.taichi_env.statics) > 0:
            all_pos = self.taichi_env.statics.get_position(0, env_ids=None)
            all_pos_t = torch.from_numpy(all_pos).to(dtype=DTYPE_TC, device=self.device)
        else:
            default_pos = np.array(self.cfg.scene.statics[0].pos, dtype=np.float32)
            all_pos_t = (
                torch.from_numpy(default_pos).to(self.device)
                .unsqueeze(0).expand(self.num_envs, -1)
            )
        return disk.unsqueeze(0) + all_pos_t.unsqueeze(1)

    def _get_target_particles_for_env(self, env_id: int) -> Optional[np.ndarray]:
        """单个环境的目标点（供奖励计算；当前 sinkhorn 已禁用）。同样使用杯口实心圆(disk)。"""
        if len(self.taichi_env.statics) > 0:
            target_pos = self.taichi_env.statics.get_position(0, env_ids=env_id)
        elif self._target_positions is not None and env_id in self._target_positions:
            target_pos = self._target_positions[env_id]
        else:
            target_pos = np.array(self.cfg.scene.statics[0].pos, dtype=np.float32)

        disk = self._target_disk_norm
        if disk is not None:
            return disk.cpu().numpy() + np.asarray(target_pos, dtype=np.float32)
        return None

    # ------------------------------------------------------------------ #
    # MDP 委托
    # ------------------------------------------------------------------ #

    def compute_rewards(self) -> torch.Tensor:
        from rheo_env.pouring.mdp.rewards import compute_rewards
        return compute_rewards(self, self._reward_terms)

    def check_terminations(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return compute_terminations(self, self._termination_terms)

    # ------------------------------------------------------------------ #
    # Reset 钩子（Pouring 专属：清理 per-env 缓存）
    # ------------------------------------------------------------------ #

    def _on_full_reset_clear_caches(self):
        self._last_obs_t = None
        self._sinkhorn_last_loss_batch = None
        self._target_region_last_count_batch = None
        self._spillage_last_count_batch = None
        self._action_history_batch = None
        for cache in (
            self._spillage_last_count_per_env,
            self._action_history_per_env,
            self._target_region_last_count_per_env,
            self._sinkhorn_last_loss_per_env,
            self._target_particles_tensor_cache,
            self._target_particles_torch_cache,
        ):
            cache.clear()
        if self._pour_over_counters_tensor is not None:
            self._pour_over_counters_tensor.zero_()

    def _on_partial_reset_clear_caches(self, env_ids: List[int], env_ids_t: torch.Tensor):
        for batch in (
            self._sinkhorn_last_loss_batch,
            self._target_region_last_count_batch,
            self._spillage_last_count_batch,
        ):
            if batch is not None:
                batch[env_ids_t] = float('nan')
        if self._action_history_batch is not None:
            self._action_history_batch[env_ids_t] = 0.0
        if self._pour_over_counters_tensor is not None:
            self._pour_over_counters_tensor[env_ids_t] = 0
        if self._completion_bonus_given_batch is not None:
            self._completion_bonus_given_batch[env_ids_t] = False

        for env_id in env_ids:
            for cache in (
                self._sinkhorn_last_loss_per_env,
                self._target_region_last_count_per_env,
                self._spillage_last_count_per_env,
                self._action_history_per_env,
                self._completion_bonus_given,
            ):
                if cache and env_id in cache:
                    del cache[env_id]
            if self._target_particles_torch_cache is not None:
                keys_to_del = [k for k in self._target_particles_torch_cache if k[0] == env_id]
                for k in keys_to_del:
                    del self._target_particles_torch_cache[k]
            if (self._target_particles_tensor_cache is not None
                    and env_id in self._target_particles_tensor_cache):
                del self._target_particles_tensor_cache[env_id]

    def _bind_runtime_state(self):
        super()._bind_runtime_state()
        shared_state = self.task_context.runtime.shared
        for state_name in (
            "spillage_last_count_per_env",
            "action_history_per_env",
            "completion_bonus_given",
            "target_particles_torch_cache",
            "target_particles_tensor_cache",
        ):
            shared_state.setdefault(state_name, {})
        self._spillage_last_count_per_env = shared_state["spillage_last_count_per_env"]
        self._action_history_per_env = shared_state["action_history_per_env"]
        self._completion_bonus_given = shared_state["completion_bonus_given"]
        self._target_particles_torch_cache = shared_state["target_particles_torch_cache"]
        self._target_particles_tensor_cache = shared_state["target_particles_tensor_cache"]

    # ------------------------------------------------------------------ #
    # 调试工具（物理参数归一化验证）
    # ------------------------------------------------------------------ #

    def enable_physics_debug(self, enable: bool = True):
        self._physics_debug_enabled = enable
        if enable:
            self._physics_debug_samples = []
            print("[PhysicsDebug] 调试模式已启用")
        else:
            print("[PhysicsDebug] 调试模式已禁用")
    
    def print_physics_debug_stats(self):
        print(f"\n{'=' * 70}")
        print("[ObsDebug] 观测空间归一化统计")
        print(f"{'=' * 70}")

        if self._physics_debug_samples:
            raw_data = np.array([s['raw'] for s in self._physics_debug_samples])
            norm_data = np.array([s['normalized'] for s in self._physics_debug_samples])
            param_names = ['rho', 'mu', 'yield_stress', 'flow_index', 'slip_length']
            norm_param_names = ['rho_norm', 'log_mu_norm', 'ys_norm', 'fi_norm', 'fr_norm']
            
            print(f"\n[物理参数] 样本数: {len(self._physics_debug_samples)}")
            print(f"\n{'参数':<15} {'均值':>12} {'标准差':>12} {'最小值':>12} {'最大值':>12}")
            print("-" * 63)
            for i, name in enumerate(param_names):
                col = raw_data[:, i]
                print(f"{name:<15} {col.mean():>12.4f} {col.std():>12.4f} {col.min():>12.4f} {col.max():>12.4f}")
            print("\n归一化后:")
            print(f"{'参数':<15} {'均值':>12} {'标准差':>12} {'最小值':>12} {'最大值':>12}")
            print("-" * 63)
            for i, name in enumerate(norm_param_names):
                col = norm_data[:, i]
                print(f"{name:<15} {col.mean():>12.4f} {col.std():>12.4f} {col.min():>12.4f} {col.max():>12.4f}")
        else:
            print("\n[物理参数] 没有收集到样本")
        
        print(f"\n{'=' * 70}\n")

    # ------------------------------------------------------------------ #
    # 其他
    # ------------------------------------------------------------------ #

    def demo_policy(self, user_input=False):
        from rheo.utils.keyboard import KeyboardPolicy_6DOF
        if not user_input:
            raise NotImplementedError
        return KeyboardPolicy_6DOF(v_lin=1, v_ang=1)
