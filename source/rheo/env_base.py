# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""RheoAgent 环境基类 (Vectorization-First, Inference-Only)

所有操作统一处理为 (num_envs, ...) 形状，num_envs=1 视为 batch_size=1。

子类只需实现以下内容：
  摩擦力 DR 接口（3 个方法）：
    _get_friction_range()      → 返回 (low, high) 元组，从 cfg 读
    _apply_friction()          → 将摩擦力写入对应对象（agent cup / table）
    _read_friction_values()    → 从对应对象读回摩擦力值（用于 obs）
  任务专属方法：
    _get_default_target_file() → 目标粒子 npz 文件名（相对于 rheo_asset/targets/）
    _get_target_particles()    → 返回 (num_envs, n_target, 3) 目标粒子张量
    _randomize_on_reset()      → reset 时的随机化逻辑
    compute_rewards()          → 调用 mdp.rewards
    check_terminations()       → 调用 mdp.terminations
  场景构建（按需 override）：
    setup_statics / setup_bodies / setup_renderer
"""

import numpy as np
import torch
from dataclasses import fields
from gymnasium.spaces import Box
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Union, List
from yacs.config import CfgNode

from rheo.macros import *
from rheo.taichi_env import TaichiEnv, init_taichi
from rheo.utils.misc import set_random_seed, should_render, is_headless
from rheo.utils.mpm_domain import MPMDomain
from rheo.utils.physics_normalization import normalize_physics_tensor
from rheo.utils.sampling import PhysicsSampler
from rheo.utils.sampling_mode import (
    resolve_sampling_method,
    sampling_method_to_strategy,
    sampling_method_uses_adaptive,
    sampling_method_uses_dr,
)
from rheo.config_compiler import ConfigCompiler
from rheo.env_cfg import RheoEnvCfg, RewTermCfg, DoneTermCfg
from rheo.runtime_context import TaskContext
from rheo.vector_env import RheoVectorEnv


class RheoEnvBase(RheoVectorEnv):
    """流体仿真环境基类 - Vectorization-First 设计

    所有输出统一为:
    - observations: (num_envs, obs_dim)
    - rewards: (num_envs, 1)
    - terminated: (num_envs, 1)
    - truncated: (num_envs, 1)
    """

    is_vector_env: bool = True
    cfg_class: type = RheoEnvCfg
    _cache_done_collection_rates_enabled: bool = False
    # 每个物理步之后调用的只读钩子 hook(env)，用于录制状态等，不影响仿真；None 表示关闭
    physics_step_hook = None

    def __init__(
        self,
        cfg: Optional[RheoEnvCfg] = None,
        render_mode: Optional[str] = None,
        device: str = 'cuda',
        **kwargs
    ):
        super().__init__()

        if cfg is None:
            cfg = self.cfg_class()

        requested_renderer_type = kwargs.pop("renderer_type", None)
        self._renderer_type = self._resolve_renderer_type(cfg, requested_renderer_type)
        self._headless = is_headless()
        if self._headless:
            # Headless always wins: do not initialize GL or Blender even if a
            # config or CLI renderer type requested one.
            self._renderer_type = None
        elif requested_renderer_type is not None:
            self._set_renderer_backend(cfg, self._renderer_type)

        self.cfg = cfg
        self.resolved_cfg = ConfigCompiler.compile(cfg)
        self.device = torch.device(device)

        self.num_envs = kwargs.get('num_envs', self.resolved_cfg.num_envs)
        seed = kwargs.get('seed', self.resolved_cfg.seed)
        self.task_context = TaskContext(cfg=cfg, num_envs=self.num_envs, device=self.device)
        self.material = self.__dict__.get('material')
        self._custom_target_path = self.__dict__.get('_custom_target_path')
        self.grid_sensor = None
        self.region_manager = None
        self.region = None
        self._total_steps = 0
        self._tb_writer = None
        self._critic_min_distance = None
        self._cached_rl_state = None
        self._exclude_physics_params = ()
        self._boundary_lower_t = None
        self._boundary_upper_t = None
        self._last_actions_tensor = None
        self._last_executed_action_sequence = None
        shared_state = self.task_context.runtime.shared
        shared_state["sinkhorn_last_loss_per_env"] = {}
        shared_state["target_region_last_count_per_env"] = {}
        shared_state["pour_over_counters"] = {}
        self._sinkhorn_last_loss_per_env = shared_state["sinkhorn_last_loss_per_env"]
        self._target_region_last_count_per_env = shared_state["target_region_last_count_per_env"]
        self._pour_over_counters = shared_state["pour_over_counters"]

        if seed is not None:
            set_random_seed(seed)

        init_taichi(num_envs=self.num_envs)

        self.max_episode_length = self.resolved_cfg.max_episode_length
        self._effective_episode_length = self.max_episode_length

        self.target_file = None
        self._n_obs_ptcls_per_body = self.resolved_cfg.n_obs_ptcls_per_body
        self.loss_enabled = self.resolved_cfg.loss_enabled
        self.loss_type = self.resolved_cfg.loss_type

        if self._headless:
            self.render_mode = None
        elif render_mode is None:
            self.render_mode = 'human' if should_render() else None
        else:
            self.render_mode = render_mode

        self.decimation = self.resolved_cfg.decimation

        self._obs_buffer: Optional[torch.Tensor] = None
        self._reward_buffer: Optional[torch.Tensor] = None
        self._terminated_buffer: Optional[torch.Tensor] = None
        self._truncated_buffer: Optional[torch.Tensor] = None
        self._obs_dim: Optional[int] = None
        # 视频录制接口
        self._video_recording: bool = False
        self._video_frames: List[np.ndarray] = []
        self._video_fps: int = 30
        self._video_speed: float = 1.0
        self._video_frame_counter: int = 0
        self._video_frame_skip: int = 1

        self.taichi_env = TaichiEnv(
            dim=self.resolved_cfg.dim,
            domain_min=self.resolved_cfg.mpm_domain_min,
            domain_max=self.resolved_cfg.mpm_domain_max,
            grid_cell_size=self.resolved_cfg.mpm_grid_cell_size,
            particle_density=self.resolved_cfg.particle_density,
            gravity=self.resolved_cfg.gravity,
            max_episode_steps=self.max_episode_length,
            num_envs=self.num_envs,
            simulator_step_time=self.resolved_cfg.simulator_step_time,
            mpm_dt_safety_factor=self.resolved_cfg.mpm_dt_safety_factor,
            mpm_max_viscosity=self.resolved_cfg.mpm_max_viscosity,
            mpm_liquid_j_bounds=self.resolved_cfg.mpm_liquid_j_bounds,
            mpm_min_density=self.resolved_cfg.mpm_min_density,
            mpm_max_dynamic_viscosity=self.resolved_cfg.mpm_max_dynamic_viscosity,
            mpm_implicit_viscosity_enabled=self.resolved_cfg.mpm_implicit_viscosity_enabled,
            mpm_implicit_viscosity_iterations=self.resolved_cfg.mpm_implicit_viscosity_iterations,
            mpm_implicit_viscosity_theta=self.resolved_cfg.mpm_implicit_viscosity_theta,
            mpm_flip_pic_damping_rate=self.resolved_cfg.mpm_flip_pic_damping_rate,
            mpm_particle_redistribution_iterations=self.resolved_cfg.mpm_particle_redistribution_iterations,
        )

        self.build_env()
        self._setup_gym_spaces()
        self._allocate_gpu_buffers()

        # 构建后初始化（依赖 build_env 完成的属性）
        self._reward_terms = self._collect_reward_terms()
        self._termination_terms = self._collect_termination_terms()

        self._env_step_counters = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._env_done_flags = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # 物性池状态（与 PPO rollout 周期对齐）
        self._physics_pool = None
        self._physics_pool_source = "uniform"
        self._physics_pool_sources = None
        self._rollout_length: Optional[int] = None
        self._rollout_step_counter: int = 0
        self._rollouts_since_pool_refresh: int = 0
        self._physics_pool_calls_since_refresh = 0

        self._sampling_method = self.resolved_cfg.sampling.method

        # Adaptive Sampler
        self._adaptive_sampler = None
        self._adaptive_sampler_record_error_reported = False
        self._init_adaptive_sampler()

        # Physics Sampler（LHS / Sobol / Uniform）
        sampling_strategy = self.resolved_cfg.sampling.strategy
        self._physics_sampler = PhysicsSampler(strategy=sampling_strategy, seed=seed)

    # ------------------------------------------------------------------ #
    # 构建流程
    # ------------------------------------------------------------------ #

    @staticmethod
    def _renderer_config(cfg):
        scene = getattr(cfg, "scene", None)
        renderer = getattr(scene, "renderer", None) if scene is not None else None
        return renderer if renderer is not None else getattr(cfg, "renderer", None)

    @classmethod
    def _resolve_renderer_type(cls, cfg, requested):
        value = requested
        if value is None:
            config = cls._renderer_config(cfg)
            value = getattr(config, "backend", "gl") if config is not None else "gl"
        value = str(value).lower()
        if value == "blender_offline":
            value = "blender"
        if value not in {"gl", "blender"}:
            raise ValueError("renderer_type must be one of: gl, blender")
        return value

    @classmethod
    def _set_renderer_backend(cls, cfg, renderer_type):
        renderer = cls._renderer_config(cfg)
        if renderer is None:
            from rheo.env_cfg import RendererCfg

            scene = getattr(cfg, "scene", None)
            if scene is not None:
                renderer = RendererCfg()
                setattr(scene, "renderer", renderer)
            elif hasattr(cfg, "renderer"):
                renderer = RendererCfg()
                setattr(cfg, "renderer", renderer)
        if renderer is not None:
            setattr(renderer, "backend", renderer_type)

    def build_env(self):
        self._pre_build_setup()
        self.setup_agent()
        self.setup_statics()
        self.setup_bodies()
        self.setup_boundary()

        if should_render() or self._offline_renderer_requested():
            self.setup_renderer()

        if self.loss_enabled:
            self.setup_loss()

        self.taichi_env.build()
        self._init_state = self.taichi_env.get_state()
        self._post_build_setup()

    def _pre_build_setup(self):
        """构建前初始化：网格传感器、目标粒子、区域管理器占位。"""
        self._init_grid_sensor_early(self.cfg)
        self._load_target_particles(self._custom_target_path, self.cfg)
        self.region_manager = None

    def _post_build_setup(self):
        """构建后初始化：绑定网格传感器、初始化区域管理器。"""
        if self.grid_sensor is not None:
            self.grid_sensor.build(self.taichi_env.simulator)
        self._setup_region_manager()
        self._setup_workspace_bounds_visualization()

    def _setup_workspace_bounds_visualization(self):
        renderer_cfg = getattr(getattr(self.cfg, "scene", None), "renderer", None)
        if renderer_cfg is None or not getattr(
            renderer_cfg, "workspace_bounds_visible", False
        ):
            return
        renderer = getattr(self.taichi_env, "renderer", None)
        if renderer is None or not hasattr(renderer, "set_workspace_bounds"):
            return
        lower = getattr(renderer_cfg, "workspace_bounds_min", None)
        upper = getattr(renderer_cfg, "workspace_bounds_max", None)
        renderer.set_workspace_bounds(
            lower=tuple(self.cfg.mpm_domain_min if lower is None else lower),
            upper=tuple(self.cfg.mpm_domain_max if upper is None else upper),
            dash_length=float(renderer_cfg.workspace_bounds_dash_length),
            gap_length=float(renderer_cfg.workspace_bounds_gap_length),
            line_width=float(renderer_cfg.workspace_bounds_line_width),
            color=tuple(renderer_cfg.workspace_bounds_color),
        )

    def _init_grid_sensor_early(self, cfg):
        """创建 EgocentricGridSensor2D，从 cfg 读取参数。"""
        from rheo.sensors import EgocentricGridSensor2D

        policy_cfg = getattr(getattr(cfg, 'observations', None), 'policy', None)
        grid_obs_cfg = getattr(policy_cfg, 'grid_sensor_2d', None) if policy_cfg else None

        if grid_obs_cfg and getattr(grid_obs_cfg, 'params', None):
            params = grid_obs_cfg.params
            grid_size = params.get('grid_size', (50, 50))
            cell_size = params.get('cell_size', 0.02)
            self._grid_sensor_visualize = params.get('visualize', False)
            tags = params.get('tags', ["fluid", "target"])
            min_distance = params.get('min_distance', 0.0)
            # Critic can optionally use a different near-field crop than actor.
            self._critic_min_distance = params.get('critic_min_distance', None)
            min_height = params.get('min_height', 0.0)
        else:
            grid_size = getattr(getattr(cfg, 'observations', None), 'grid_sensor_size', (50, 50))
            cell_size = getattr(getattr(cfg, 'observations', None), 'grid_cell_size', 0.02)
            self._grid_sensor_visualize = False
            tags = ["fluid", "target"]
            min_distance = 0.0
            self._critic_min_distance = None
            min_height = 0.0

        self.grid_sensor = EgocentricGridSensor2D(
            grid_size=grid_size,
            cell_size=cell_size,
            device='cuda',
            tags=tags,
            min_distance=min_distance,
            min_height=min_height,
        )

    def _load_target_particles(self, custom_path: Optional[str] = None, cfg=None):
        """加载目标粒子分布（.npz）。文件路径由 _get_default_target_file() 提供。"""
        self.target_particles = None
        self.target_particles_normalized = None

        if custom_path is not None:
            target_path = Path(custom_path)
        else:
            default_file = self._get_default_target_file()
            if not default_file:
                return
            project_root = Path(__file__).parent.parent.parent
            target_path = project_root / "source" / "rheo_asset" / "targets" / default_file

        if target_path.exists():
            data = np.load(target_path)
            self.target_particles_normalized = torch.from_numpy(data['particles']).float().to(self.device)
            self.target_particles = self.target_particles_normalized
        else:
            print(f"[Warning] Target particles not found: {target_path}")

    def _get_default_target_file(self) -> str:
        """返回目标粒子文件名（相对于 rheo_asset/targets/）。子类按需 override。"""
        return ""

    def _setup_target_visualization(self):
        """目标粒子可视化。子类按需 override。"""
        pass

    def _setup_region_manager(self):
        """初始化区域管理器（支持链接模式和独立模式）。

        - link_to_static_idx >= 0：链接到 statics[idx]（RegionManager 跟踪 static 位置）
        - link_to_static_idx < 0：独立模式，Region 位置由外部管理
        """
        region_cfg = getattr(getattr(self.cfg, 'scene', None), 'region', None)
        if region_cfg is None:
            return

        link_idx = getattr(region_cfg, 'link_to_static_idx', 0)

        if link_idx < 0:
            from rheo.meshes import Region
            from rheo.region_manager import RegionManager
            scene_cfg = self.cfg.scene
            initial_pos = (0.5, getattr(scene_cfg, 'target_pos_y', 0.5), 0.5)
            self.region = Region(
                num_envs=self.num_envs,
                file=region_cfg.mesh_file,
                file_vis=getattr(region_cfg, 'mesh_file_vis', None),
                material=region_cfg.material,
                pos=initial_pos,
                euler=(0.0, 0.0, 0.0),
                scale=region_cfg.scale,
                sdf_res=region_cfg.sdf_res,
                sdf_cell_size=region_cfg.sdf_cell_size,
                visual=region_cfg.visual,
            )
            self.region_manager = RegionManager.from_region(self.region, self.num_envs)
            if (region_cfg.visual and hasattr(self.taichi_env, 'renderer')
                    and self.taichi_env.renderer is not None):
                self.taichi_env.renderer.set_region_mesh(self.region)
        else:
            if len(self.taichi_env.statics) <= link_idx:
                print(f"[Warning] RegionManager: link_to_static_idx={link_idx} "
                      f"but only {len(self.taichi_env.statics)} statics.")
                return

            from rheo.region_manager import RegionManager
            self.region_manager = RegionManager.from_linked_static(
                region_cfg=region_cfg,
                num_envs=self.num_envs,
                statics=self.taichi_env.statics,
            )
            if region_cfg.visual and hasattr(self.taichi_env, 'renderer') and self.taichi_env.renderer is not None:
                self.taichi_env.renderer.set_region_mesh(self.region_manager.get_region())

    def _init_adaptive_sampler(self):
        """初始化 Adaptive Sampler（如果配置启用）。"""
        dr_cfg = getattr(self.cfg, 'domain_randomization', None)
        method = resolve_sampling_method(dr_cfg)
        if sampling_method_uses_adaptive(method) and dr_cfg is not None:
            from rheo_env.adaptive_sampler import AdaptiveSampler
            self._adaptive_sampler = AdaptiveSampler(dr_cfg)

    # ------------------------------------------------------------------ #
    # 场景构建（子类 override）
    # ------------------------------------------------------------------ #

    def setup_agent(self):
        """从 cfg.actions 构建 agent（通用实现）。"""
        actions_cfg = self.cfg.actions
        agent_cfg = CfgNode(new_allowed=True)
        agent_cfg.type = actions_cfg.agent_type
        agent_cfg.params = CfgNode()
        agent_cfg.params.collide_type = actions_cfg.collide_type
        agent_cfg.params.kinematic_boundary_enabled = getattr(actions_cfg, 'kinematic_boundary_enabled', False)
        agent_cfg.params.kinematic_boundary_geometry = getattr(actions_cfg, 'kinematic_boundary_geometry', 'analytic_frustum')
        agent_cfg.params.kinematic_boundary_friction_model = getattr(actions_cfg, 'kinematic_boundary_friction_model', 'coulomb')
        agent_cfg.params.kinematic_boundary_slip_length = getattr(actions_cfg, 'kinematic_boundary_slip_length', 0.0)
        agent_cfg.params.kinematic_boundary_subgrid_diffusion_coefficient = getattr(actions_cfg, 'kinematic_boundary_subgrid_diffusion_coefficient', 0.1)
        agent_cfg.params.kinematic_boundary_contact_distance = getattr(actions_cfg, 'kinematic_boundary_contact_distance', 0.0)
        agent_cfg.params.kinematic_boundary_interior_offset = getattr(actions_cfg, 'kinematic_boundary_interior_offset', 0.0)
        agent_cfg.params.kinematic_boundary_weak_form_wall_force = bool(getattr(actions_cfg, 'kinematic_boundary_weak_form_wall_force', False))

        init_pos = list(actions_cfg.init_pos)
        if getattr(actions_cfg, 'randomize_agent_pos', False):
            init_pos[0] = np.random.uniform(*actions_cfg.agent_pos_range_x)
            init_pos[1] = np.random.uniform(*actions_cfg.agent_pos_range_y)
            init_pos[2] = np.random.uniform(*actions_cfg.agent_pos_range_z)

        self._agent_init_pos = np.array(init_pos, dtype=np.float32)

        effector = {
            'type': actions_cfg.effector_type,
            'params': {
                'init_pos': tuple(init_pos),
                'init_euler': actions_cfg.init_euler,
                'action_dim': actions_cfg.action_dim,
                'action_scale_v': actions_cfg.action_scale_v,
            },
            'mesh': {
                'file': actions_cfg.mesh_file,
                'file_vis': actions_cfg.mesh_file_vis,
                'pos': actions_cfg.mesh_pos,
                'scale': actions_cfg.mesh_scale,
                'material': actions_cfg.mesh_material,
                'softness': actions_cfg.mesh_softness,
                'sdf_res': getattr(actions_cfg, 'mesh_sdf_res', 128),
                'sdf_cell_size': getattr(actions_cfg, 'mesh_sdf_cell_size', 0.003),
                'has_dynamics': getattr(actions_cfg, 'mesh_has_dynamics', True),
            } if actions_cfg.mesh_file else None,
            'boundary': {
                'type': actions_cfg.boundary_type,
                'lower': actions_cfg.boundary_lower,
                'upper': actions_cfg.boundary_upper,
            },
        }
        agent_cfg.effectors = [effector]

        self.taichi_env.setup_agent(agent_cfg)
        self.agent = self.taichi_env.agent

        if self.agent is not None and len(self.agent.effectors) > 0:
            effector_obj = self.agent.effectors[0]
            if hasattr(effector_obj, 'enable_static_collision'):
                effector_obj.enable_static_collision = getattr(
                    actions_cfg, 'enable_static_collision', True
                )
            if hasattr(effector_obj, 'static_collision_softness'):
                effector_obj.static_collision_softness = getattr(
                    actions_cfg, 'static_collision_softness', 50.0
                )
            if hasattr(effector_obj, 'static_collision_margin'):
                effector_obj.static_collision_margin = getattr(
                    actions_cfg, 'static_collision_margin', 0.0
                )

    def setup_statics(self):
        pass

    def setup_bodies(self):
        pass

    def setup_boundary(self):
        """从 cfg.scene.boundary 配置边界（通用实现）。"""
        scene_cfg = getattr(self.cfg, 'scene', None)
        boundary_cfg = getattr(scene_cfg, 'boundary', None) if scene_cfg else None
        if boundary_cfg is not None:
            lower = boundary_cfg.lower
            upper = boundary_cfg.upper
            if boundary_cfg.type == 'cube':
                domain = MPMDomain(
                    self.cfg.mpm_domain_min,
                    self.cfg.mpm_domain_max,
                    self.cfg.mpm_grid_cell_size,
                )
                lower, upper = domain.fit_unit_box_bounds(lower, upper)
            self.taichi_env.setup_boundary(
                type=boundary_cfg.type,
                lower=lower,
                upper=upper,
            )

    def setup_renderer(self):
        """从 cfg.scene.renderer 配置渲染器（通用实现）。"""
        from rheo.env_cfg import cfg_to_dict

        renderer_cfg = getattr(getattr(self.cfg, 'scene', None), 'renderer', None)
        if renderer_cfg is None:
            if self.cfg.renderer is not None:
                self.taichi_env.setup_renderer(**cfg_to_dict(self.cfg.renderer))
            return

        backend = getattr(renderer_cfg, 'backend', 'gl')
        if backend in ('blender', 'blender_offline'):
            blender_keys = (
                'output_dir', 'blender_executable', 'resolution', 'samples',
                'engine', 'camera_pos', 'camera_lookat', 'camera_lens', 'auto_camera', 'background',
                'fluid_radius_scale',
                'fluid_grid_spacing', 'fluid_grid_padding', 'fluid_iso_level',
                'fluid_density', 'save_blend', 'render_env_id',
            )
            renderer_kwargs = {'backend': backend}
            for key in blender_keys:
                val = getattr(renderer_cfg, key, None)
                if val is not None:
                    renderer_kwargs[key] = val
            self.taichi_env.setup_renderer(**renderer_kwargs)
            return

        renderer_kwargs = {
            'fov': renderer_cfg.fov,
            'particle_radius': renderer_cfg.particle_radius,
            'fluid_rest_distance': renderer_cfg.fluid_rest_distance,
            'render_particle': renderer_cfg.render_particle,
            'light_fov': renderer_cfg.light_fov,
            'robot_visualization': cfg_to_dict(
                getattr(renderer_cfg, 'robot_visualization', {})
            ),
            'style': getattr(renderer_cfg, 'style', 'default'),
            'props': [cfg_to_dict(p) for p in getattr(renderer_cfg, 'props', [])],
            'hidden_statics': tuple(getattr(renderer_cfg, 'hidden_statics', ())),
            'static_colors': dict(getattr(renderer_cfg, 'static_colors', {})),
            'effector_colors': dict(getattr(renderer_cfg, 'effector_colors', {})),
            'static_opacity': dict(getattr(renderer_cfg, 'static_opacity', {})),
            'effector_opacity': dict(getattr(renderer_cfg, 'effector_opacity', {})),
            'fluid_color': getattr(renderer_cfg, 'fluid_color', None),
            'show_kinematic_boundary': getattr(renderer_cfg, 'show_kinematic_boundary', True),
            'res': tuple(getattr(renderer_cfg, 'resolution', (960, 540))),
        }
        for key in (
            'camera_pos', 'camera_lookat', 'light_pos', 'light_lookat',
            'scene_translation',
            'interactive_camera', 'orbit_sensitivity', 'pan_sensitivity',
            'zoom_sensitivity', 'min_camera_distance', 'max_camera_distance',
            'camera_follow_agent',
        ):
            val = getattr(renderer_cfg, key, None)
            if val is not None:
                renderer_kwargs[key] = val
        env_spacing = getattr(renderer_cfg, 'env_spacing', None)
        if env_spacing:
            renderer_kwargs['env_spacing'] = env_spacing
        self.taichi_env.setup_renderer(**renderer_kwargs)

    def _offline_renderer_requested(self) -> bool:
        """Return whether Blender should be initialized in a headless job."""
        return not self._headless and self._renderer_type == "blender"

    def setup_loss(self):
        pass

    # ------------------------------------------------------------------ #
    # Gym Spaces & Buffers
    # ------------------------------------------------------------------ #

    def _setup_gym_spaces(self):
        policy_cfg = getattr(getattr(self.cfg, 'observations', None), 'policy', None)
        grid_obs_cfg = getattr(policy_cfg, 'grid_sensor_2d', None) if policy_cfg else None
        grid_params = getattr(grid_obs_cfg, 'params', {}) if grid_obs_cfg else {}
        target_position_cfg = (
            getattr(policy_cfg, 'target_position', None) if policy_cfg else None
        )
        pose_dim = 13 + (3 if target_position_cfg is not None else 0)
        grid_size = tuple(grid_params.get('grid_size', (50, 50)))
        grid_channels = len(grid_params.get('tags', ["fluid", "target"]))
        include_physics = getattr(policy_cfg, 'include_physics_params', True)
        exclude_params = getattr(policy_cfg, 'exclude_physics_params', [])

        # 物理段恒为 5 维，保持网络结构与 --no_physics_obs 设置解耦。
        # include_physics_params=False 等价于排除全部 5 个参数；
        # 被排除的列在归一化空间中置 0（= DR 范围中点，等价于"参数取中值"）。
        self._physics_param_names = [
            "rho", "mu", "yield_stress", "flow_index",
            self._physics_wall_parameter_name(),
        ]
        if include_physics:
            wall_name = self._physics_wall_parameter_name()
            self._exclude_physics_params = [
                wall_name if name in ("friction", "slip_length") else name
                for name in exclude_params
            ]
        else:
            self._exclude_physics_params = list(self._physics_param_names)

        self._grid_size = grid_size
        self._grid_channels = grid_channels
        self._pose_dim = pose_dim
        self._target_position_obs_term = target_position_cfg
        self._physics_dim = 5  # 恒为 5；被排除的列在 _get_physics_params 中清零
        self._include_physics_obs = include_physics

        self._obs_dim = grid_size[0] * grid_size[1] * grid_channels + pose_dim + 5

        self.single_observation_space = Box(
            DTYPE_NP(-np.inf), DTYPE_NP(np.inf), (self._obs_dim,), dtype=DTYPE_NP
        )
        self.observation_space = self.single_observation_space

        if self.taichi_env.agent is not None:
            action_dim = self.taichi_env.agent.action_dim
            self.single_action_space = Box(DTYPE_NP(-1.0), DTYPE_NP(1.0), (action_dim,), dtype=DTYPE_NP)
            self.action_space = self.single_action_space
        else:
            self.single_action_space = None
            self.action_space = None

    def _allocate_gpu_buffers(self):
        if self._obs_dim is None:
            return
        self._obs_buffer = torch.zeros((self.num_envs, self._obs_dim), dtype=DTYPE_TC, device=self.device)
        self._reward_buffer = torch.zeros((self.num_envs, 1), dtype=DTYPE_TC, device=self.device)
        self._terminated_buffer = torch.zeros((self.num_envs, 1), dtype=torch.bool, device=self.device)
        self._truncated_buffer = torch.zeros((self.num_envs, 1), dtype=torch.bool, device=self.device)

    # ------------------------------------------------------------------ #
    # MDP 项收集
    # ------------------------------------------------------------------ #

    def _collect_reward_terms(self) -> Dict[str, RewTermCfg]:
        terms = {}
        rewards_cfg = getattr(self.cfg, 'rewards', None)
        if rewards_cfg is None:
            return terms
        for field_info in fields(rewards_cfg):
            term = getattr(rewards_cfg, field_info.name)
            if isinstance(term, RewTermCfg) and term.func is not None:
                terms[field_info.name] = term
        return terms

    def _collect_termination_terms(self) -> Dict[str, DoneTermCfg]:
        terms = {}
        terminations_cfg = getattr(self.cfg, 'terminations', None)
        if terminations_cfg is None:
            return terms
        for field_info in fields(terminations_cfg):
            term = getattr(terminations_cfg, field_info.name)
            if isinstance(term, DoneTermCfg) and term.func is not None:
                terms[field_info.name] = term
        return terms

    # ------------------------------------------------------------------ #
    # 摩擦力抽象接口（子类必须实现）
    # ------------------------------------------------------------------ #

    def _get_friction_range(self) -> Tuple[float, float]:
        """返回摩擦力随机化范围 (low, high)，从 cfg 读取。子类必须实现。"""
        raise NotImplementedError

    def _get_wall_parameter_log_scale(self) -> bool:
        """Return whether the task's fifth wall parameter is sampled logarithmically."""
        dr_cfg = getattr(self.cfg, 'domain_randomization', None)
        return bool(getattr(dr_cfg, 'friction_log_scale', False))

    def _physics_wall_parameter_name(self) -> str:
        """Name of the fifth physics channel for task-facing configuration."""
        return "friction"

    def _apply_friction(self, env_ids_np: np.ndarray, friction: np.ndarray):
        """将摩擦力写入对应对象（agent cup mesh 或 table static）。子类必须实现。"""
        raise NotImplementedError

    def _read_friction_values(self) -> np.ndarray:
        """从对应对象读回当前摩擦力，返回 (num_envs,) float32。子类必须实现。"""
        raise NotImplementedError

    def _get_force_friction(self) -> Optional[float]:
        """返回强制覆盖摩擦力值（None 表示不覆盖）。子类按需 override。"""
        return None

    # ------------------------------------------------------------------ #
    # 物理参数随机化
    # ------------------------------------------------------------------ #

    def _randomize_physical_params(self, env_ids: Optional[List[int]] = None):
        """物理参数随机化（含物性池逻辑）。摩擦力通过 _apply_friction 委托给子类。"""
        if env_ids is None:
            env_ids = list(range(self.num_envs))

        n_envs = len(env_ids)
        if n_envs == 0:
            return

        env_ids_np = np.array(env_ids, dtype=np.int32)
        dr_cfg = getattr(self.cfg, 'domain_randomization', None)

        if dr_cfg is None or not sampling_method_uses_dr(self._sampling_method):
            self._set_material_physics(env_ids_np)
            return

        # 从 DomainRandomizationCfg 读取 physics_pool 配置
        pool_size = int(getattr(dr_cfg, 'physics_pool_size', 0))
        refresh_rollouts = max(1, int(getattr(dr_cfg, 'physics_pool_refresh_rollouts', 1)))
        use_pool = pool_size > 0

        if use_pool:
            if self._physics_pool is None:
                need_refresh = True
            elif self._rollout_length is not None:
                need_refresh = self._rollouts_since_pool_refresh >= refresh_rollouts
            else:
                need_refresh = self._physics_pool_calls_since_refresh >= refresh_rollouts

            if need_refresh:
                pool_rho, pool_mu, pool_ys, pool_fi, pool_fr = self._sample_physics_batch(pool_size, dr_cfg)
                self._physics_pool = {
                    'rho': pool_rho, 'mu': pool_mu,
                    'yield_stress': pool_ys, 'flow_index': pool_fi, 'friction': pool_fr,
                }
                self._log_physics_pool()
                self._rollouts_since_pool_refresh = 0
                self._physics_pool_calls_since_refresh = 0

            if self._rollout_length is None:
                self._physics_pool_calls_since_refresh += 1

            pool_indices = np.random.randint(0, len(self._physics_pool['rho']), size=n_envs)
            all_rho = self._physics_pool['rho'][pool_indices]
            all_mu = self._physics_pool['mu'][pool_indices]
            all_ys = self._physics_pool['yield_stress'][pool_indices]
            all_fi = self._physics_pool['flow_index'][pool_indices]
            all_fr = self._physics_pool['friction'][pool_indices]
        else:
            all_rho, all_mu, all_ys, all_fi, all_fr = self._sample_physics_batch(n_envs, dr_cfg)

        self.set_physical_props(env_ids=env_ids_np, rho=all_rho, mu=all_mu,
                                yield_stress=all_ys, flow_index=all_fi)
        self._apply_friction(env_ids_np, all_fr)

    def _sample_physics_batch(self, n_samples: int, dr_cfg) -> Tuple:
        """采样一批物理参数。按 sampling_method 选择 Adaptive/LHS/Sobol/Uniform。"""
        if self._adaptive_sampler is not None:
            self._physics_pool_source = 'adaptive_sampler'
            rho, mu, ys, fi, fr, sources = self._adaptive_sampler.sample(n_samples, return_source=True)
            self._physics_pool_sources = sources
            force_fr = self._get_force_friction()
            if force_fr is not None:
                fr = np.full(n_samples, float(force_fr), dtype=np.float32)
            return rho, mu, ys, fi, fr

        # 使用 PhysicsSampler（支持 LHS / Sobol / Uniform）
        strategy = self._physics_sampler.strategy
        self._physics_pool_source = strategy
        self._physics_pool_sources = np.array([strategy] * n_samples, dtype=object)

        friction_log_scale = self._get_wall_parameter_log_scale()

        rho, mu, ys, fi, fr = self._physics_sampler.sample(
            n_samples=n_samples,
            rho_range=dr_cfg.rho_range,
            mu_range=dr_cfg.mu_range,
            mu_log_scale=dr_cfg.mu_log_scale,
            yield_stress_range=dr_cfg.yield_stress_range,
            flow_index_range=dr_cfg.flow_index_range,
            friction_range=self._get_friction_range(),
            friction_log_scale=friction_log_scale,
        )

        force_fr = self._get_force_friction()
        if force_fr is not None:
            fr = np.full(n_samples, float(force_fr), dtype=np.float32)

        return rho, mu, ys, fi, fr

    def _set_material_physics(self, env_ids: np.ndarray):
        """DR 关闭时，设置材料原始物理参数（不随机化）。"""
        material_name = self._resolve_material_name()
        material_id = LIQUID_BY_SYMBOL.get(material_name.upper(), globals().get(material_name.upper()))
        if not isinstance(material_id, int) or material_id not in MU:
            raise ValueError(f"unknown material {material_name!r}; measured: {', '.join(LIQUID_BY_SYMBOL)}")

        rho = RHO.get(material_id, 1000.0)
        mu = MU.get(material_id, 0.001)
        yield_stress = YIELD_STRESS.get(material_id, 0.0)
        flow_index = FLOW_INDEX.get(material_id, 1.0)

        force_fr = self._get_force_friction()
        if force_fr is not None:
            friction = float(force_fr)
        else:
            fr_range = self._get_friction_range()
            friction = (fr_range[0] + fr_range[1]) / 2.0

        n_envs = len(env_ids)
        self.set_physical_props(
            env_ids=env_ids,
            rho=np.full(n_envs, rho, dtype=np.float32),
            mu=np.full(n_envs, mu, dtype=np.float32),
            yield_stress=np.full(n_envs, yield_stress, dtype=np.float32),
            flow_index=np.full(n_envs, flow_index, dtype=np.float32),
        )
        self._apply_friction(env_ids, np.full(n_envs, friction, dtype=np.float32))

    def _resolve_material_name(self) -> str:
        """解析材料名：优先 self.material，其次 cfg.scene.bodies[0].material，最后 WATER。"""
        material = self.material
        if material:
            return material
        try:
            bodies_cfg = getattr(getattr(self.cfg, 'scene', None), 'bodies', None)
            if bodies_cfg and hasattr(bodies_cfg[0], 'material'):
                return bodies_cfg[0].material
        except Exception:
            pass
        return "WATER"

    def _log_physics_pool(self):
        """记录 physics pool 刷新（简洁日志 + TensorBoard 直方图）"""
        if self._physics_pool is None:
            return

        pool = self._physics_pool
        pool_size = len(pool['rho'])
        source_text = (
            'AdaptiveSampler(performance-driven)'
            if self._physics_pool_source == 'adaptive_sampler'
            else self._physics_pool_source.upper()
        )

        # 统计 uniform/gmm 来源（仅 AdaptiveSampler 有）
        sources = self._physics_pool_sources
        n_uniform = int(np.sum(sources == 'uniform')) if sources is not None else 0
        n_gmm = int(np.sum(sources == 'gmm')) if sources is not None else 0

        # 获取当前训练步数（用于 TensorBoard）
        step = self._total_steps

        # 1. 简洁终端日志（统计摘要）
        print(f'\n[PhysicsPool] refresh at step {step}: size={pool_size}, source={source_text}')
        if sources is not None:
            print(f'  uniform={n_uniform}, gmm={n_gmm}')

        for param in ['rho', 'mu', 'yield_stress', 'flow_index', 'friction']:
            vals = pool[param]
            print(f'  {param:12s}: [min={vals.min():7.2f}, mean={vals.mean():7.2f}, max={vals.max():7.2f}]')

        # 2. TensorBoard 直方图（保留完整分布）
        writer = self._tb_writer
        if writer is not None:
            try:
                # 记录每个参数的分布
                writer.add_histogram('physics_pool/rho', pool['rho'], step)
                writer.add_histogram('physics_pool/mu_log', np.log(pool['mu']), step)  # log scale
                writer.add_histogram('physics_pool/yield_stress', pool['yield_stress'], step)
                writer.add_histogram('physics_pool/flow_index', pool['flow_index'], step)
                writer.add_histogram('physics_pool/friction', pool['friction'], step)

                # 记录统计标量（趋势）
                writer.add_scalar('physics_pool/rho_mean', pool['rho'].mean(), step)
                writer.add_scalar('physics_pool/mu_mean', pool['mu'].mean(), step)
                writer.add_scalar('physics_pool/yield_stress_mean', pool['yield_stress'].mean(), step)
                writer.add_scalar('physics_pool/flow_index_mean', pool['flow_index'].mean(), step)
                writer.add_scalar('physics_pool/friction_mean', pool['friction'].mean(), step)

                # 记录采样来源比例（如果是 AdaptiveSampler）
                if sources is not None and pool_size > 0:
                    writer.add_scalar('physics_pool/uniform_ratio', n_uniform / pool_size, step)
                    writer.add_scalar('physics_pool/gmm_ratio', n_gmm / pool_size, step)
            except Exception as e:
                # TensorBoard 记录失败不影响训练
                pass

    # ------------------------------------------------------------------ #
    # Adaptive Sampler 记录（依赖 _read_friction_values）
    # ------------------------------------------------------------------ #

    def _record_adaptive_sampler(self, done_env_ids: List[int]):
        """在 episode 结束后记录 (物理参数, 采集率) 到 AdaptiveSampler。"""
        if not done_env_ids or self._adaptive_sampler is None or self.region_manager is None:
            return
        try:
            batch_state = self.taichi_env.simulator.get_rl_state(device=self.device)
            all_x = batch_state.get('x')
            all_used = batch_state.get('used')
            counts = self.region_manager.count_particles_inside_batch(all_x, all_used)
            active_counts = (all_used > 0).sum(dim=1).float()
            props = self.taichi_env.simulator.get_physical_props(env_ids=None)
            all_friction = self._read_friction_values()

            records = []
            for env_id in done_env_ids:
                total = active_counts[env_id].item()
                if total <= 0:
                    continue
                collection_rate = counts[env_id].item() / total
                params = {
                    "rho": float(props['rho'][env_id]),
                    "mu": float(props['mu'][env_id]),
                    "yield_stress": float(props['yield_stress'][env_id]),
                    "flow_index": float(props['flow_index'][env_id]),
                    "friction": float(all_friction[env_id]),
                }
                records.append((params, collection_rate))
            self._adaptive_sampler.record_batch(records)
        except Exception as exc:
            if not self._adaptive_sampler_record_error_reported:
                print(f"[AdaptiveSampler] Failed to record episode: {exc}")
                self._adaptive_sampler_record_error_reported = True

    # ------------------------------------------------------------------ #
    # 观测
    # ------------------------------------------------------------------ #

    def _get_obs(self) -> torch.Tensor:
        """获取观测 (num_envs, obs_dim)。_cached_rl_state 可由 step() 预填以避免重复传输。"""
        batch_state = (self._cached_rl_state
                       or self.taichi_env.simulator.get_rl_state(device=self.device))
        all_x = batch_state.get('x')
        all_used = batch_state.get('used')

        effector = self.agent.effectors[0] if self.agent and self.agent.effectors else None
        if effector:
            ckpt = effector.get_ckpt(env_ids=None, device=self.device)
            all_agent_pos = ckpt['pos']
            all_agent_quat = ckpt['quat']
            all_agent_v = ckpt['v']
            all_agent_w = ckpt['w']
        else:
            all_agent_pos = torch.full((self.num_envs, 3), 0.5, dtype=DTYPE_TC, device=self.device)
            all_agent_quat = torch.zeros((self.num_envs, 4), dtype=DTYPE_TC, device=self.device)
            all_agent_v = torch.zeros((self.num_envs, 3), dtype=DTYPE_TC, device=self.device)
            all_agent_w = torch.zeros((self.num_envs, 3), dtype=DTYPE_TC, device=self.device)

        all_target_particles = self._get_target_particles()

        position_center = getattr(
            self.cfg.actions, "position_normalization_center", (0.5, 0.5, 0.5)
        )
        position_scale = getattr(
            self.cfg.actions, "position_normalization_scale", (0.35, 0.35, 0.35)
        )
        position_center_t = torch.as_tensor(
            position_center, dtype=DTYPE_TC, device=self.device
        )
        position_scale_t = torch.as_tensor(
            position_scale, dtype=DTYPE_TC, device=self.device
        )
        pos_norm = (all_agent_pos - position_center_t) / position_scale_t
        action_scales = torch.as_tensor(
            self.cfg.actions.action_scale_v, dtype=DTYPE_TC, device=self.device
        )
        linear_scale = torch.ones(3, dtype=DTYPE_TC, device=self.device)
        angular_scale = torch.ones(3, dtype=DTYPE_TC, device=self.device)
        linear_count = min(3, action_scales.numel())
        if linear_count:
            linear_scale[:linear_count] = action_scales[:linear_count]
        angular_count = min(3, max(0, action_scales.numel() - 3))
        if angular_count:
            angular_scale[:angular_count] = action_scales[3 : 3 + angular_count]
        linear_scale.clamp_(min=1e-6)
        angular_scale.clamp_(min=1e-6)
        v_norm = all_agent_v / linear_scale.unsqueeze(0)
        w_norm = all_agent_w / angular_scale.unsqueeze(0)
        agent_state_batch = torch.cat([pos_norm, all_agent_quat, v_norm, w_norm], dim=1)

        pose_parts = [agent_state_batch]
        target_position_cfg = self._target_position_obs_term
        if target_position_cfg is not None:
            target_position_batch = target_position_cfg.func(
                self, **target_position_cfg.params
            )
            if tuple(target_position_batch.shape) != (self.num_envs, 3):
                raise ValueError(
                    "target_position observation must have shape "
                    f"{(self.num_envs, 3)}, got {tuple(target_position_batch.shape)}"
                )
            pose_parts.append(target_position_batch)
        pose_batch = torch.cat(pose_parts, dim=1)

        # 物理段恒为 5 维（被屏蔽的列已在 _get_physics_params 内置 0）
        physics_batch = self._get_physics_params()
        tail = torch.cat([pose_batch, physics_batch], dim=1)

        all_obstacle_particles = self._get_obstacle_particles()
        grid_obs = self.grid_sensor.get_obs(
            all_x,
            all_used,
            all_agent_pos,
            all_target_particles,
            obstacle_particles=all_obstacle_particles,
        )
        actor_obs = torch.cat([grid_obs.view(self.num_envs, -1), tail], dim=1)

        if self._grid_sensor_visualize:
            self.grid_sensor.visualize_multi(
                window_name="GridSensor",
                scale=4,
                cols=min(4, self.num_envs),
            )

        critic_md = self._critic_min_distance
        if critic_md is not None:
            crit_grid = self.grid_sensor.get_obs(
                all_x,
                all_used,
                all_agent_pos,
                all_target_particles,
                obstacle_particles=all_obstacle_particles,
                min_distance=critic_md,
            )
            self._critic_obs_buffer = torch.cat([crit_grid.view(self.num_envs, -1), tail], dim=1)
        else:
            self._critic_obs_buffer = None

        return actor_obs

    def _get_target_particles(self) -> torch.Tensor:
        """返回 (num_envs, n_target, 3) 目标粒子张量。子类必须实现。"""
        raise NotImplementedError

    def _get_obstacle_particles(self) -> Optional[torch.Tensor]:
        """Return optional obstacle point clouds with shape (num_envs, n, 3)."""
        return None

    def _get_physics_params(self) -> torch.Tensor:
        """批量获取归一化物理参数观测 (num_envs, physics_dim)。

        通过 _read_friction_values() 和 _get_friction_range() 获取摩擦力，
        实现与具体对象（agent cup / table）的解耦。
        """
        props = self.taichi_env.simulator.get_physical_props(env_ids=None)
        friction = self._read_friction_values()

        raw = np.stack([
            props['rho'], props['mu'], props['yield_stress'],
            props['flow_index'], friction,
        ], axis=1).astype(np.float32)
        raw_t = torch.from_numpy(raw).to(self.device)
        all_normed = normalize_physics_tensor(
            raw_t,
            cfg=self.cfg,
            friction_range=self._get_friction_range(),
        )

        # 被排除的列在归一化空间中置 0（= DR 范围中点，等价于"参数取中值"）
        exclude_set = set(self._exclude_physics_params)
        if exclude_set:
            mask = torch.ones(5, dtype=all_normed.dtype, device=all_normed.device)
            for i, name in enumerate(self._physics_param_names):
                if name in exclude_set:
                    mask[i] = 0.0
            all_normed = all_normed * mask
        return all_normed

    # ------------------------------------------------------------------ #
    # 奖励 & 终止（子类实现 compute_rewards / check_terminations）
    # ------------------------------------------------------------------ #

    def compute_rewards(self) -> torch.Tensor:
        """子类 override，委托给任务专属的 mdp.rewards。"""
        return self._reward_buffer

    def check_terminations(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """子类 override，委托给任务专属的 mdp.terminations。"""
        return self._terminated_buffer, self._truncated_buffer

    def _get_reward(self) -> torch.Tensor:
        if self._reward_terms:
            rewards = self.compute_rewards()
            self._reward_buffer.copy_(rewards)
        else:
            self._reward_buffer.zero_()
        return self._reward_buffer

    # ------------------------------------------------------------------ #
    # 边界截断
    # ------------------------------------------------------------------ #

    def _clip_action_at_boundary(self, action: torch.Tensor) -> torch.Tensor:
        """接近边界时截断朝向边界的动作（全 GPU 实现）。"""
        if self.agent is None or len(self.agent.effectors) == 0:
            return action

        if self._boundary_lower_t is None:
            actions_cfg = self.cfg.actions
            self._boundary_lower_t = torch.tensor(actions_cfg.boundary_lower, dtype=DTYPE_TC, device=self.device)
            self._boundary_upper_t = torch.tensor(actions_cfg.boundary_upper, dtype=DTYPE_TC, device=self.device)

        margin = 0.01
        clipped = action.clone()
        if clipped.dim() == 1:
            clipped = clipped.unsqueeze(0)

        all_pos = self.agent.effectors[0].get_latest_pos(device=self.device)
        near_upper = all_pos >= (self._boundary_upper_t - margin)
        near_lower = all_pos <= (self._boundary_lower_t + margin)

        motion_dim = min(3, clipped.shape[-1])
        near_upper = near_upper[:, :motion_dim]
        near_lower = near_lower[:, :motion_dim]
        clipped[:, :motion_dim] = torch.where(
            near_upper,
            torch.clamp(clipped[:, :motion_dim], max=0.0),
            clipped[:, :motion_dim],
        )
        clipped[:, :motion_dim] = torch.where(
            near_lower,
            torch.clamp(clipped[:, :motion_dim], min=0.0),
            clipped[:, :motion_dim],
        )
        return clipped

    # ------------------------------------------------------------------ #
    # Step
    # ------------------------------------------------------------------ #

    def step(self, action: Union[np.ndarray, torch.Tensor]) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]
    ]:
        """执行一个决策步（含 decimation 次物理仿真步）。"""
        if isinstance(action, np.ndarray):
            action_t = torch.from_numpy(action).to(dtype=DTYPE_TC, device=self.device)
        else:
            action_t = action.to(dtype=DTYPE_TC, device=self.device)

        if action_t.dim() == 1:
            action_t = action_t.unsqueeze(0)

        action_t, invalid_action_mask = self._prepare_action(action_t)
        action_t = self._clip_action_at_boundary(action_t)

        if self._last_actions_tensor is None:
            self._last_actions_tensor = torch.zeros(
                (self.num_envs, action_t.shape[-1]), dtype=DTYPE_TC, device=self.device
            )
        interpolation_steps = max(1, int(getattr(self.cfg, "action_interpolation_steps", 1)))
        previous_action = self._last_actions_tensor.clone()
        executed_sequence = []
        for substep in range(self.decimation):
            if interpolation_steps > 1:
                # Update the command every N simulator steps, ending exactly
                # at the new policy target on the final substep.
                chunk = max(1, self.decimation // interpolation_steps)
                alpha = min(1.0, (substep // chunk + 1) / float(interpolation_steps))
                executed_action = previous_action + alpha * (action_t - previous_action)
            else:
                executed_action = action_t
            self.taichi_env.step(executed_action)
            # 只读钩子（如电影的状态录制），不改变物理；默认 None
            if RheoEnvBase.physics_step_hook is not None:
                RheoEnvBase.physics_step_hook(self)
            if interpolation_steps > 1 and (substep + 1) % chunk == 0:
                executed_sequence.append(executed_action.detach().clone())
            if self.render_mode == 'human':
                self._render_and_maybe_capture()
        self._last_actions_tensor.copy_(action_t)
        self._last_executed_action_sequence = executed_sequence if interpolation_steps > 1 else None

        # 一次性获取 RL state，obs 和 reward 共享，避免重复 GPU→CPU 传输
        self._cached_rl_state = self.taichi_env.simulator.get_rl_state(device=self.device)
        invalid_physics_mask = self._get_invalid_physics_mask(self._cached_rl_state)
        if invalid_physics_mask.any():
            self._sanitize_invalid_physics_state(self._cached_rl_state, invalid_physics_mask)
        obs = self._get_obs()
        self._get_reward()

        self._env_step_counters += 1

        # 钩子：每步额外处理（eval tracking 等）
        self._on_step_update()

        # PPO rollout 边界：物性池按 rollout 周期刷新
        if self._rollout_length is not None:
            self._rollout_step_counter += 1
            if self._rollout_step_counter >= self._rollout_length:
                self._rollout_step_counter = 0
                self._rollouts_since_pool_refresh += 1

        if self._termination_terms:
            terminated, truncated = self.check_terminations()
            self._terminated_buffer.copy_(terminated)
            self._truncated_buffer.copy_(truncated)
        else:
            effective_steps = self._effective_episode_length // self.decimation
            self._terminated_buffer[:, 0] = self._env_step_counters >= effective_steps
            self._truncated_buffer.zero_()
        self._cached_rl_state = None

        nonfinite_reward_mask = ~torch.isfinite(self._reward_buffer).squeeze(-1)
        invalid_env_mask = invalid_action_mask | invalid_physics_mask | nonfinite_reward_mask
        if invalid_env_mask.any():
            self._reward_buffer[invalid_env_mask] = 0.0
            # Keep the action contract consistent with the validation branch:
            # non-finite policy samples (and non-finite rewards they cause) are
            # explicit terminal failures, while independently detected physics
            # corruption is isolated with a neutral reward.
            action_failure_mask = invalid_action_mask | nonfinite_reward_mask
            self._reward_buffer[action_failure_mask] = -1000.0
            self._terminated_buffer[invalid_env_mask] = True

        info = {}
        done_mask = (self._terminated_buffer | self._truncated_buffer).squeeze(-1)
        reset_env_ids = []

        if done_mask.any():
            done_env_ids = done_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
            if isinstance(done_env_ids, int):
                done_env_ids = [done_env_ids]

            # 钩子：重置前记录（adaptive sampler、eval metrics 收集）
            self._on_step_pre_reset(done_env_ids, done_mask, invalid_env_mask)

            self.reset(env_ids=done_env_ids)
            reset_env_ids = done_env_ids

            new_obs = self._get_obs()
            for env_id in done_env_ids:
                obs[env_id] = new_obs[env_id]

        if reset_env_ids:
            info["reset_envs"] = reset_env_ids
        if invalid_env_mask.any():
            info["invalid_envs"] = invalid_env_mask.nonzero(as_tuple=False).squeeze(-1).tolist()

        # 钩子：补充 info（eval log 等）
        self._on_step_build_info(info, reset_env_ids, done_mask if done_mask.any() else None)

        if self._adaptive_sampler is not None and reset_env_ids:
            merged = dict(info.get("log", {}))
            merged.update(self._adaptive_sampler.get_stats())
            info["log"] = merged

        return obs, self._reward_buffer, self._terminated_buffer, self._truncated_buffer, info

    def _prepare_action(self, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sanitize policy samples and enforce the declared action-space contract."""
        invalid = ~torch.isfinite(action).all(dim=-1)
        action = torch.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0)
        return torch.clamp(action, -1.0, 1.0), invalid

    def _get_invalid_physics_mask(self, batch_state: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return environments containing non-finite active particle state."""
        positions = batch_state.get('x')
        velocities = batch_state.get('v')
        used = batch_state.get('used')
        invalid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if positions is None or velocities is None or used is None:
            return invalid

        active = used > 0
        finite = torch.isfinite(positions).all(dim=-1) & torch.isfinite(velocities).all(dim=-1)
        return (active & ~finite).any(dim=1)

    def _sanitize_invalid_physics_state(
        self,
        batch_state: Dict[str, torch.Tensor],
        invalid_env_mask: torch.Tensor,
    ) -> None:
        """Prevent invalid environments from contaminating batched obs/reward kernels."""
        for key in ('x', 'v'):
            value = batch_state.get(key)
            if value is not None:
                value[invalid_env_mask] = 0.0
        used = batch_state.get('used')
        if used is not None:
            used[invalid_env_mask] = 0

    # step 钩子（子类按需 override）

    def _on_step_update(self):
        """每步结束后调用，子类可用于 eval tracking 等。"""
        pass

    def _on_step_pre_reset(
        self,
        done_env_ids: List[int],
        done_mask: torch.Tensor,
        invalid_env_mask: Optional[torch.Tensor] = None,
    ):
        """done 环境重置前调用。默认记录 adaptive sampler。"""
        if self._cache_done_collection_rates_enabled:
            self._cache_done_collection_rates(done_env_ids)
        if invalid_env_mask is None:
            valid_done_env_ids = done_env_ids
        else:
            valid_done_env_ids = [
                env_id for env_id in done_env_ids if not bool(invalid_env_mask[env_id])
            ]
        self._record_adaptive_sampler(valid_done_env_ids)

    def _cache_done_collection_rates(self, done_env_ids: List[int]) -> None:
        """Cache terminal collection rates before partial reset replaces state."""
        self._last_done_collection_rates = {}
        self._last_done_collection_rates_error = None
        if not done_env_ids or self.region_manager is None:
            return

        try:
            batch_state = self.taichi_env.simulator.get_rl_state(device=self.device)
            all_x = batch_state.get("x")
            all_used = batch_state.get("used")
            if all_x is None or all_used is None:
                return
            counts = self.region_manager.count_particles_inside_batch(all_x, all_used)
            active_counts = (all_used > 0).sum(dim=1).float()
            for env_id in done_env_ids:
                total = float(active_counts[env_id].item())
                self._last_done_collection_rates[int(env_id)] = (
                    float(counts[env_id].item()) / total if total > 0.0 else 0.0
                )
        except Exception as exc:
            self._last_done_collection_rates = {}
            self._last_done_collection_rates_error = repr(exc)

    def _on_step_build_info(self, info: dict, reset_env_ids: List[int], done_mask):
        """补充 step 返回的 info 字典，子类可注入 eval log 等。"""
        pass

    # ------------------------------------------------------------------ #
    # Reset
    # ------------------------------------------------------------------ #

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
        env_ids: Optional[List[int]] = None,
    ) -> Union[Tuple[torch.Tensor, Dict[str, Any]], None]:
        """重置环境。

        env_ids=None：完全重置所有环境，返回 (obs, info)。
        env_ids=[...]：部分重置指定环境，返回 None（由调用方统一获取 obs）。
        """
        is_full_reset = env_ids is None

        if is_full_reset:
            super().reset(seed=seed)
            if seed is not None:
                set_random_seed(seed)

            self._reset_runtime_state()

            # 清理通用缓存
            self._sinkhorn_last_loss = None
            for attr in ['_sinkhorn_last_loss_per_env', '_target_region_last_count_per_env',
                         '_pour_over_counters']:
                cache = self.__dict__[attr]
                if cache is not None and hasattr(cache, 'clear'):
                    cache.clear()

            self.taichi_env.set_state(self._init_state['state'])
            env_ids = list(range(self.num_envs))
            self._env_step_counters.zero_()

            self._on_full_reset_clear_caches()
            self._randomize_on_reset(env_ids)
            self._maybe_reset_effector_motion_state(env_ids)

            self.taichi_env.t = 0
            obs = self._get_obs()
            return obs, {}

        # 部分重置
        if not env_ids:
            return None

        env_ids_t = torch.tensor(env_ids, dtype=torch.long, device=self.device)
        self._reset_runtime_state(env_ids)
        self._env_step_counters[env_ids_t] = 0
        if self._last_actions_tensor is not None:
            self._last_actions_tensor[env_ids_t] = 0.0

        # 重置物理状态（从 init_state 提取模板）
        init_state = self._init_state['state']
        for env_id in env_ids:
            single_env_state = {
                k: v[:1, ...].copy() if isinstance(v, np.ndarray) else v
                for k, v in init_state.items()
            }
            self.taichi_env.simulator.set_state(single_env_state, env_ids=env_id)

        self._on_partial_reset_clear_caches(env_ids, env_ids_t)
        self._randomize_on_reset(env_ids)
        self._maybe_reset_effector_motion_state(env_ids)
        return None

    def _maybe_reset_effector_motion_state(self, env_ids: List[int]):
        """新回合开始时让 effector 静止（仅当 cfg.reset_effector_motion 为 True，默认关闭）。

        set_state 与位姿随机化只写位置和朝向：上一回合末的线/角速度会带入新回合，latest_pos 停留在
        上一回合末（或未初始化的 0），首个决策步的边界裁剪随之出错。play.py 打开此开关，与论文采集器
        （pouring_dynamic_backend 自行清零）一致；默认关闭，训练与已有采集脚本的结果不变。
        移植自 feat/paper-studio-render 153f61a。
        """
        if not getattr(self.cfg, 'reset_effector_motion', False):
            return
        if self.agent is None or not getattr(self.agent, 'effectors', None):
            return
        effector = self.agent.effectors[0]
        ids = np.asarray(env_ids, dtype=np.int32)
        if hasattr(effector, 'get_ckpt') and hasattr(effector, 'set_ckpt'):
            ckpt = effector.get_ckpt(env_ids=ids, device=self.device)
            for key in ('v', 'w'):
                if key in ckpt:
                    ckpt[key] = torch.zeros_like(ckpt[key])
            effector.set_ckpt(ckpt, env_ids=ids)
        if hasattr(effector, 'update_latest_pos'):
            effector.update_latest_pos(ids)
        self._cached_rl_state = None

    # reset 钩子（子类按需 override）

    def _on_full_reset_clear_caches(self):
        """完全重置时清理子类专属缓存。"""
        pass

    def _on_partial_reset_clear_caches(self, env_ids: List[int], env_ids_t: torch.Tensor):
        """部分重置时清理子类专属缓存。"""
        pass

    def _bind_runtime_state(self):
        """Bind environment attributes to task-context shared state."""
        shared_state = self.task_context.runtime.shared
        for state_name in (
            "sinkhorn_last_loss_per_env",
            "target_region_last_count_per_env",
            "pour_over_counters",
        ):
            shared_state.setdefault(state_name, {})
        self._sinkhorn_last_loss_per_env = shared_state["sinkhorn_last_loss_per_env"]
        self._target_region_last_count_per_env = shared_state["target_region_last_count_per_env"]
        self._pour_over_counters = shared_state["pour_over_counters"]

    def _reset_runtime_state(self, env_ids: Optional[List[int]] = None):
        """Reset task-context state and refresh shared-state bindings."""
        self.task_context.runtime.reset(env_ids)
        if env_ids is None:
            self._bind_runtime_state()

    def _randomize_on_reset(self, env_ids: Optional[List[int]] = None):
        """Reset 时的随机化。子类 override 实现各自顺序。"""
        pass

    # ------------------------------------------------------------------ #
    # 工具方法
    # ------------------------------------------------------------------ #

    def set_rollout_length(self, n_steps: int):
        """告知 PPO rollout 长度，用于物性池按 rollout 周期刷新。"""
        self._rollout_length = max(1, int(n_steps))
        self._rollout_step_counter = 0
        self._rollouts_since_pool_refresh = 0
        dr_cfg = getattr(self.cfg, 'domain_randomization', None)
        refresh = getattr(dr_cfg, 'physics_pool_refresh_rollouts', 1) if dr_cfg else 1
        print(f'[{self.__class__.__name__}] rollout_length={self._rollout_length}, '
              f'physics pool refreshes every {refresh} rollout(s)')

    def set_tb_writer(self, writer):
        """设置 TensorBoard SummaryWriter（用于记录 physics pool 分布）。

        Args:
            writer: torch.utils.tensorboard.SummaryWriter 实例
        """
        self._tb_writer = writer
        print(f'[{self.__class__.__name__}] TensorBoard writer configured for physics pool logging')

    def set_log_dir(self, log_dir: str):
        """设置 TensorBoard 日志目录（Adaptive Sampler 使用）。"""
        self._log_dir = log_dir
        if self._adaptive_sampler is not None:
            self._adaptive_sampler.set_log_dir(log_dir)

    def get_training_state(self) -> Dict[str, Any]:
        """Return environment-side state required for an exact training resume."""
        state: Dict[str, Any] = {}
        if self._adaptive_sampler is not None:
            state["adaptive_sampler"] = self._adaptive_sampler.state_dict()
        return state

    def load_training_state(self, state: Dict[str, Any]) -> None:
        """Restore environment-side curriculum state from a checkpoint."""
        sampler_state = state.get("adaptive_sampler")
        if sampler_state is not None and self._adaptive_sampler is not None:
            self._adaptive_sampler.load_state_dict(sampler_state)

    def render(self, mode: Optional[str] = None) -> Optional[Union[np.ndarray, str]]:
        if not should_render() and not self._offline_renderer_requested():
            return None
        render_mode = mode or self.render_mode or 'human'
        if render_mode == "rgb_array":
            return self.taichi_env.render('rgb_array')
        frame = self.taichi_env.render('human')
        # Offline Blender has no interactive window, so expose the generated
        # PNG path even for the Gym ``human`` mode.
        return frame if self._renderer_type == "blender" else None

    def close(self):
        pass

    @property
    def t(self) -> int:
        return self.taichi_env.t

    @property
    def action_dim(self) -> int:
        return self.taichi_env.agent.action_dim if self.taichi_env.agent else 0

    # ------------------------------------------------------------------ #
    # Per-Env 物理参数接口（子类无需重复实现）
    # ------------------------------------------------------------------ #

    def set_physical_props(self, env_ids=None, rho=None, mu=None,
                           yield_stress=None, flow_index=None):
        """批量设置 per-environment 物理属性。"""
        self.taichi_env.simulator.set_physical_props(
            env_ids=env_ids, rho=rho, mu=mu,
            yield_stress=yield_stress, flow_index=flow_index,
        )

    def clear_physical_props(self, env_ids=None):
        """清除 per-environment 物理属性。"""
        self.taichi_env.simulator.clear_physical_props(env_ids=env_ids)

    def get_physical_props(self, env_ids=None) -> dict:
        """获取 per-environment 物理属性。"""
        return self.taichi_env.simulator.get_physical_props(env_ids=env_ids)

    # ------------------------------------------------------------------ #
    # 视频录制接口
    # ------------------------------------------------------------------ #

    def _render_and_maybe_capture(self):
        if self._headless:
            # Headless is an absolute contract, including callers that invoke
            # this helper directly instead of going through ``render``.
            return
        if self._video_recording and self._video_frame_counter % self._video_frame_skip == 0:
            frame = self.taichi_env.render('rgb_array')
            if frame is not None:
                self._video_frames.append(frame)
        else:
            self.taichi_env.render('human')
        if self._video_recording:
            self._video_frame_counter += 1

    def start_video_recording(self, fps: int = 30, speed: float = 1.0):
        if self._headless:
            self._video_recording = False
            self._video_frames = []
            self._video_frame_counter = 0
            return
        self._video_recording = True
        self._video_frames = []
        self._video_fps = fps
        self._video_speed = speed
        self._video_frame_counter = 0
        sim = self.taichi_env.simulator
        sim_dt_per_step = sim.dt * sim.n_substeps
        desired_sim_time_per_frame = speed / fps
        self._video_frame_skip = max(1, round(desired_sim_time_per_frame / sim_dt_per_step))

    def stop_video_recording(self):
        self._video_recording = False

    def get_video_frames(self) -> List[np.ndarray]:
        return self._video_frames

    def clear_video_frames(self):
        self._video_frames = []

    def is_video_recording(self) -> bool:
        return self._video_recording
