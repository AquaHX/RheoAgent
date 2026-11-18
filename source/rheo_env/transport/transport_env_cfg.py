"""Configuration for transporting a fluid-filled bowl."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from rheo.env_cfg import (
    AgentCfg,
    BodyCfg,
    BoundaryCfg,
    DoneTermCfg,
    EffectorCfg,
    ObsTermCfg,
    RegionCfg,
    RenderPropCfg,
    RendererCfg,
    RewTermCfg,
    RheoEnvCfg,
    StaticCfg,
)
from rheo_env.domain_randomization import DomainRandomizationCfg
from rheo_env.transport import mdp
from rheo_env.transport.route_sampling import centered_route_x_pairs


BOWL_SCALE = (0.03, 0.03, 0.03)
TARGET_BOWL_SCALE = tuple(value * 1.1 for value in BOWL_SCALE)
TRANSPORT_HEIGHT = 0.15
# Rigid action order: vx, vy, vz, wx, wy, wz.
TRANSPORT_ACTION_SCALE = (1.0, 1.0, 1.0, 0.0, 0.0, 0.0)
TRANSPORT_BOWL_POSITION_LOWER = (0.19, 0.09, 0.50)
TRANSPORT_BOWL_POSITION_UPPER = (1.81, 0.31, 0.50)
TRANSPORT_MPM_DOMAIN_MIN = (0.10, 0.00, 0.30)
TRANSPORT_MPM_DOMAIN_MAX = (1.90, 0.40, 0.70)
TRANSPORT_ROUTE_POSITION_RANGE_X = (0.19, 1.81)
TRANSPORT_ROUTE_POSITION_RANGE_Z = (0.50, 0.50)
# Previous Transport oblique view, retained for quick comparison.
TRANSPORT_OBLIQUE_CAMERA_POS = (2.10, 0.72, 1.12)
TRANSPORT_OBLIQUE_CAMERA_LOOKAT = (1.00, 0.15, 0.50)
# Nearly level side view from -Z, slightly above the tabletop as in the
# reference image. Center the full route and leave the table surface visible.
TRANSPORT_MOTION_PLANE_CAMERA_POS = (1.00, 0.25, -2.00)
TRANSPORT_MOTION_PLANE_CAMERA_LOOKAT = (1.00, 0.16, 0.50)
TRANSPORT_CAMERA_FOV_DEG = 28.0
# 以下只影响渲染，仿真中的空间关系（桌面、碗、挡板、机器人底座）保持不变。
# 物理桌板 table.obj (scale y=0.6) 的上表面 (仿真 y)；仅渲染的木桌桌面与之重合。
TRANSPORT_TABLE_TOP_Y = 0.05
# 与 Pouring 相同的实物桌 (1.0 x 0.5 x 0.35 m)：GL 地面放在桌面下方 0.35 m 处
TRANSPORT_FLOOR_Y = TRANSPORT_TABLE_TOP_Y - 0.35
# UR7e 底座 (仿真坐标)，坐在白色移动底座上
TRANSPORT_ROBOT_BASE_POS = (1.00, -0.21, 0.97)
# 评估范围：实物 x 0~1 m（障碍物在 0.5），对应仿真 x 0.5~1.5，即桌面两端。
# 训练范围 (TRANSPORT_ROUTE_POSITION_RANGE_X) 更宽，不受影响。
TRANSPORT_EVAL_RANGE_X = (0.50, 1.50)
# Change only this value to switch the default Transport MPM resolution.
TRANSPORT_MPM_GRID_SIZE = 64
TRANSPORT_PARTICLE_ASSETS = {
    64: "source/rheo_asset/targets/transport_initial.npz",
    96: "source/rheo_asset/targets/transport_initial_96.npz",
    128: "source/rheo_asset/targets/transport_initial_128.npz",
}
TRANSPORT_MPM_GRID_SIZES = tuple(TRANSPORT_PARTICLE_ASSETS)
if TRANSPORT_MPM_GRID_SIZE not in TRANSPORT_PARTICLE_ASSETS:
    raise ValueError(
        "TRANSPORT_MPM_GRID_SIZE must be one of "
        f"{tuple(TRANSPORT_PARTICLE_ASSETS)}"
    )
TRANSPORT_MPM_GRID_CELL_SIZE = 1.0 / TRANSPORT_MPM_GRID_SIZE


@dataclass
class TransportTaskCfg:
    """Task geometry and time-based completion thresholds."""

    route_position_range_x: Tuple[float, float] = TRANSPORT_ROUTE_POSITION_RANGE_X
    route_position_range_z: Tuple[float, float] = TRANSPORT_ROUTE_POSITION_RANGE_Z
    min_route_distance: float = 0.15
    fixed_route_distance: Optional[float] = None
    target_height: float = TRANSPORT_HEIGHT
    collection_threshold: float = 0.95
    success_hold_seconds: float = 2.0
    spill_height_threshold: float = 0.08
    spill_hold_seconds: float = 0.5
    wall_height: float = 0.18
    wall_thickness: float = 0.02
    wall_depth: float = 0.16
    wall_endpoint_clearance: float = 0.06


@dataclass
class MySceneCfg:
    bodies: List[BodyCfg] = field(default_factory=lambda: [
        BodyCfg(
            type="from_file",
            material="WATER",
            file=TRANSPORT_PARTICLE_ASSETS[TRANSPORT_MPM_GRID_SIZE],
            agent_relative=True,
            agent_offset=(0.25, TRANSPORT_HEIGHT, 0.50),
        )
    ])
    statics: List[StaticCfg] = field(default_factory=lambda: [
        StaticCfg(
            file="table.obj",
            pos=(1.00, -0.01, 0.50),
            scale=(1.00, 0.60, 0.60),
            material="TABLE",
            has_dynamics=True,
        ),
        StaticCfg(
            file="table.obj",
            pos=(1.00, 0.09, 0.50),
            # table.obj is 2.0 x 0.2 x 2.0 m before scaling.
            scale=(0.01, 0.90, 0.08),
            material="TABLE",
            has_dynamics=True,
            sdf_res=64,
            sdf_cell_size=0.002,
        ),
    ])
    table_friction: float = 5.0
    wall_static_index: int = 1
    target_pos_y: float = TRANSPORT_HEIGHT
    boundary: BoundaryCfg = field(default_factory=lambda: BoundaryCfg(
        # MPMDomain.fit_unit_box_bounds interprets these as inset margins in
        # the unit-box convention, yielding the confirmed world-space bounds.
        type="cube",
        lower=(0.025, 0.025, 0.025),
        upper=(0.975, 0.975, 0.975),
    ))
    renderer: RendererCfg = field(default_factory=lambda: RendererCfg(
        fov=TRANSPORT_CAMERA_FOV_DEG,
        particle_radius=0.0075,
        fluid_rest_distance=1.25 * (0.5 * TRANSPORT_MPM_GRID_CELL_SIZE),
        camera_pos=TRANSPORT_MOTION_PLANE_CAMERA_POS,
        camera_lookat=TRANSPORT_MOTION_PLANE_CAMERA_LOOKAT,
        render_particle=True,
        workspace_bounds_visible=True,
    ))
    region: RegionCfg = field(default_factory=lambda: RegionCfg(
        mesh_file="bowl_close.obj",
        mesh_file_vis="bowl.obj",
        scale=TARGET_BOWL_SCALE,
        link_to_static_idx=-1,
        visual=True,
        sdf_res=128,
        sdf_cell_size=0.001,
        material="REGION",
    ))


@dataclass
class ActionsCfg:
    agent_type: str = "AgentRigid"
    collide_type: str = "none"
    kinematic_boundary_enabled: bool = True
    kinematic_boundary_geometry: str = "mesh_sdf"
    kinematic_boundary_friction_model: str = "hb_wall_traction"
    kinematic_boundary_slip_length: float = 0.0
    kinematic_boundary_subgrid_diffusion_coefficient: float = 0.0
    # MPM particles have diameter dx/2; keep their centers one radius off the SDF.
    kinematic_boundary_contact_distance: float = (
        0.25 * TRANSPORT_MPM_GRID_CELL_SIZE
    )
    kinematic_boundary_interior_offset: float = 0.0

    effector_type: str = "Rigid"
    init_pos: Tuple[float, float, float] = (0.25, TRANSPORT_HEIGHT, 0.50)
    init_euler: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    action_dim: int = 6
    action_scale_v: Tuple[float, ...] = TRANSPORT_ACTION_SCALE
    position_normalization_center: Tuple[float, ...] = mdp.TRANSPORT_POSITION_CENTER
    position_normalization_scale: Tuple[float, ...] = mdp.TRANSPORT_POSITION_SCALE
    randomize_agent_pos: bool = False

    mesh_file: str = "bowl.obj"
    mesh_file_vis: Optional[str] = "bowl.obj"
    mesh_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    mesh_scale: Tuple[float, float, float] = BOWL_SCALE
    mesh_material: str = "BOWL"
    mesh_softness: float = 300.0
    mesh_sdf_res: int = 512
    mesh_sdf_cell_size: float = 0.001
    mesh_has_dynamics: bool = True

    boundary_type: str = "cube"
    boundary_lower: Tuple[float, float, float] = TRANSPORT_BOWL_POSITION_LOWER
    boundary_upper: Tuple[float, float, float] = TRANSPORT_BOWL_POSITION_UPPER
    enable_static_collision: bool = True
    static_collision_softness: float = 50.0
    static_collision_margin: float = 0.0


def _transport3d_task_cfg() -> TransportTaskCfg:
    return TransportTaskCfg(
        min_route_distance=0.35,
        wall_height=0.25,
        wall_thickness=0.12,
        # 0.15 - 0.06 wall half-width - 0.0622 target half-width > 0.02 m.
        wall_endpoint_clearance=0.15,
    )


def _transport3d_scene_cfg() -> MySceneCfg:
    scene = MySceneCfg()
    scene.statics[1].pos = (1.00, 0.125, 0.50)
    scene.statics[1].scale = (0.06, 1.25, 0.08)
    # Center the fixed UR7e base on the wider Transport route. Reusing the
    # Pouring x=0.42 base leaves the far endpoint outside the arm's reach.
    scene.renderer.robot_visualization.base_pos = TRANSPORT_ROBOT_BASE_POS
    scene.renderer.scene_translation = (0.0, -TRANSPORT_FLOOR_Y, 0.0)
    # 按实验室实物布置的论文展示画面：仅影响渲染，物理桌板仍参与碰撞
    renderer = scene.renderer
    renderer.style = "studio"
    # 主光覆盖 2 m 宽的桌面（studio 预设的灯位按 Pouring 的 x=0.5 布置）
    renderer.light_pos = (0.4, 2.8, -1.3)
    renderer.light_lookat = (1.0, 0.2, 0.5)
    renderer.light_fov = 70.0
    renderer.props = [
        # 与 Pouring 共用的 1.0 x 0.5 m 木桌，以挡板 / 路线中点 x=1.0 为中心。
        # 仿真路线 (x 0.19-1.81) 比实物桌长，两端会超出桌面。
        RenderPropCfg(file="table_wood_vis.ply",
                      pos=(1.00, TRANSPORT_TABLE_TOP_Y, 0.50), gloss=0.45),
        # 机器人下方的白色移动底座，顶面与 UR 底座齐平
        RenderPropCfg(
            box_size=(0.42, TRANSPORT_ROBOT_BASE_POS[1] - TRANSPORT_FLOOR_Y, 0.42),
            pos=(TRANSPORT_ROBOT_BASE_POS[0],
                 0.5 * (TRANSPORT_ROBOT_BASE_POS[1] + TRANSPORT_FLOOR_Y),
                 TRANSPORT_ROBOT_BASE_POS[2]),
            color=(0.94, 0.94, 0.93, 0.4),
        ),
        # 机器人身后的白墙与深灰踢脚线
        RenderPropCfg(box_size=(8.0, 3.0, 0.04), pos=(1.00, TRANSPORT_FLOOR_Y + 1.5, 1.62),
                      color=(0.95, 0.95, 0.94, 0.1)),
        RenderPropCfg(box_size=(8.0, 0.08, 0.012), pos=(1.00, TRANSPORT_FLOOR_Y + 0.04, 1.594),
                      color=(0.30, 0.30, 0.31, 0.3)),
    ]
    renderer.hidden_statics = (0,)  # 物理桌板由木桌代替显示
    renderer.workspace_bounds_visible = False  # 论文画面不画虚线工作空间轮廓
    renderer.static_colors = {scene.wall_static_index: (0.93, 0.93, 0.92, 0.3)}  # 白色挡板
    return scene


def _transport3d_actions_cfg() -> ActionsCfg:
    return ActionsCfg(static_collision_margin=0.010)


@dataclass
class ObservationsCfg:
    @dataclass
    class PolicyCfg:
        grid_sensor_2d: ObsTermCfg = field(default_factory=lambda: ObsTermCfg(
            func=mdp.grid_sensor_2d,
            params={
                "grid_size": (50, 50),
                "cell_size": 0.02,
                "visualize": False,
                "tags": ["fluid", "target", "obstacle"],
                "min_distance": 3,
                "critic_min_distance": 0.0,
            },
        ))
        agent_state: ObsTermCfg = field(
            default_factory=lambda: ObsTermCfg(func=mdp.agent_state, params={})
        )
        target_position: ObsTermCfg = field(
            default_factory=lambda: ObsTermCfg(func=mdp.target_position, params={})
        )
        physics_params: ObsTermCfg = field(
            default_factory=lambda: ObsTermCfg(func=mdp.physics_params, params={})
        )
        include_physics_params: bool = True
        exclude_physics_params: List[str] = field(default_factory=list)
        enable_corruption: bool = False
        concatenate_terms: bool = True

    policy: PolicyCfg = field(default_factory=PolicyCfg)


@dataclass
class RewardsCfg:
    target_distance_reward: RewTermCfg = field(default_factory=lambda: RewTermCfg(
        func=mdp.target_distance_reward,
        weight=10.0,
        params={"clip_reward": 1.0},
    ))
    target_region_reward: RewTermCfg = field(default_factory=lambda: RewTermCfg(
        func=mdp.target_region_reward,
        weight=50.0,
        params={"use_mesh_region": True, "clip_reward": 1.0},
    ))
    spill_penalty: RewTermCfg = field(default_factory=lambda: RewTermCfg(
        func=mdp.spill_penalty,
        weight=-10.0,
        params={
            "threshold_y": 0.08,
            "clip_penalty": 1.0,
            "debug": False,
        },
    ))
    time_penalty: RewTermCfg = field(default_factory=lambda: RewTermCfg(
        func=mdp.time_penalty,
        weight=-0.1,
        params={"penalty_per_step": 1.0},
    ))


@dataclass
class TerminationsCfg:
    time_out: DoneTermCfg = field(default_factory=lambda: DoneTermCfg(
        func=mdp.time_out, time_out=True, params={}
    ))
    task_complete: DoneTermCfg = field(default_factory=lambda: DoneTermCfg(
        func=mdp.task_complete, time_out=False, params={}
    ))
    fluid_spilled: DoneTermCfg = field(default_factory=lambda: DoneTermCfg(
        func=mdp.fluid_spilled, time_out=False, params={}
    ))


@dataclass
class TransportEnvCfg(RheoEnvCfg):
    scene: MySceneCfg = field(default_factory=_transport3d_scene_cfg)
    task: TransportTaskCfg = field(default_factory=_transport3d_task_cfg)
    actions: ActionsCfg = field(default_factory=_transport3d_actions_cfg)
    observations: ObservationsCfg = field(default_factory=ObservationsCfg)
    rewards: RewardsCfg = field(default_factory=RewardsCfg)
    terminations: TerminationsCfg = field(default_factory=TerminationsCfg)
    domain_randomization: DomainRandomizationCfg = field(
        default_factory=lambda: DomainRandomizationCfg(
            rho_range=(800.0, 1600.0),
            mu_range=(0.001, 100.0),
            mu_log_scale=True,
            yield_stress_range=(0.0, 200.0),
            flow_index_range=(0.25, 1.5),
            slip_length_range=(0.0, 0.1),
        )
    )

    max_episode_length: int = 5000
    decimation: int = 50
    # Keep the policy at 10 Hz while executing linearly interpolated velocity
    # targets at 100 Hz (10 x 0.01 s stages per 0.1 s decision).
    action_interpolation_steps: int = 10
    gravity: Tuple[float, float, float] = (0.0, -9.8, 0.0)
    mpm_domain_min: Tuple[float, float, float] = TRANSPORT_MPM_DOMAIN_MIN
    mpm_domain_max: Tuple[float, float, float] = TRANSPORT_MPM_DOMAIN_MAX
    mpm_grid_size: Optional[int] = None
    mpm_grid_cell_size: float = TRANSPORT_MPM_GRID_CELL_SIZE
    mpm_max_viscosity: float = 200.0
    mpm_viscous_cfl_enabled: bool = True
    mpm_implicit_viscosity_enabled: bool = True
    # 论文 exp10.19-cg8 模型的训练与评估设置：隐式粘度 CG 8 次、FLIP/PIC 阻尼 100/s、
    # 每步 2 次粒子重分布（原默认值为 CG 2、阻尼 2000/s、不重分布）。
    mpm_implicit_viscosity_iterations: int = 8
    mpm_implicit_viscosity_theta: float = 1.0
    mpm_flip_pic_damping_rate: float = 100.0
    mpm_particle_redistribution_iterations: int = 2

    def __post_init__(self):
        grid_cell_size = float(self.mpm_grid_cell_size)
        if not math.isfinite(grid_cell_size) or grid_cell_size <= 0.0:
            raise ValueError("mpm_grid_cell_size must be finite and positive")

        requested_grid_size = self.mpm_grid_size
        if requested_grid_size is None:
            grid_size = round(1.0 / grid_cell_size)
            grid_size_matches = grid_size > 0 and math.isclose(
                grid_cell_size,
                1.0 / grid_size,
                rel_tol=1.0e-9,
                abs_tol=1.0e-12,
            )
            self.mpm_grid_size = (
                grid_size
                if grid_size_matches and grid_size in TRANSPORT_PARTICLE_ASSETS
                else None
            )
        else:
            requested_grid_size_float = float(requested_grid_size)
            if (
                not math.isfinite(requested_grid_size_float)
                or not requested_grid_size_float.is_integer()
            ):
                raise ValueError("mpm_grid_size must be an integer")
            requested_grid_size = int(requested_grid_size_float)
            if requested_grid_size not in TRANSPORT_PARTICLE_ASSETS:
                choices = ", ".join(
                    str(value) for value in TRANSPORT_MPM_GRID_SIZES
                )
                raise ValueError(
                    f"Transport mpm_grid_size must be one of {choices}, "
                    f"got {requested_grid_size}"
                )
            grid_size = requested_grid_size
            self.mpm_grid_size = requested_grid_size
            self.mpm_grid_cell_size = 1.0 / requested_grid_size
            grid_cell_size = float(self.mpm_grid_cell_size)

        fixed_route_distance = self.task.fixed_route_distance
        if fixed_route_distance is not None:
            endpoint_clearance = float(self.task.wall_endpoint_clearance)
            if float(fixed_route_distance) <= 2.0 * endpoint_clearance:
                raise ValueError(
                    "fixed_route_distance must exceed twice "
                    "wall_endpoint_clearance"
                )
            table_center = self.scene.statics[0].pos
            centered_route_x_pairs(
                num_routes=1,
                distance=fixed_route_distance,
                position_range_x=self.task.route_position_range_x,
                center_x=table_center[0],
            )
            route_z = tuple(map(float, self.task.route_position_range_z))
            if not route_z[0] <= float(table_center[2]) <= route_z[1]:
                raise ValueError("table center z must lie inside route_position_range_z")

        particle_spacing = 0.5 * grid_cell_size
        self.actions.kinematic_boundary_contact_distance = 0.5 * particle_spacing
        self.scene.renderer.fluid_rest_distance = 1.25 * particle_spacing

        known_assets = set(TRANSPORT_PARTICLE_ASSETS.values())
        if (
            grid_size in TRANSPORT_PARTICLE_ASSETS
            and math.isclose(grid_cell_size, 1.0 / grid_size)
            and self.scene.bodies
            and self.scene.bodies[0].file in known_assets
        ):
            self.scene.bodies[0].file = TRANSPORT_PARTICLE_ASSETS[grid_size]

        self.bodies = self.scene.bodies
        self.statics = self.scene.statics
        self.boundary = self.scene.boundary
        self.renderer = self.scene.renderer
        self.agent = AgentCfg(
            type=self.actions.agent_type,
            collide_type=self.actions.collide_type,
            kinematic_boundary_enabled=self.actions.kinematic_boundary_enabled,
            kinematic_boundary_geometry=self.actions.kinematic_boundary_geometry,
            kinematic_boundary_friction_model=self.actions.kinematic_boundary_friction_model,
            kinematic_boundary_slip_length=self.actions.kinematic_boundary_slip_length,
            kinematic_boundary_subgrid_diffusion_coefficient=(
                self.actions.kinematic_boundary_subgrid_diffusion_coefficient
            ),
            kinematic_boundary_contact_distance=self.actions.kinematic_boundary_contact_distance,
            kinematic_boundary_interior_offset=self.actions.kinematic_boundary_interior_offset,
            effectors=[EffectorCfg(
                type=self.actions.effector_type,
                init_pos=self.actions.init_pos,
                init_euler=self.actions.init_euler,
                action_dim=self.actions.action_dim,
                action_scale_v=self.actions.action_scale_v,
                mesh_file=self.actions.mesh_file,
                mesh_file_vis=self.actions.mesh_file_vis,
                mesh_pos=self.actions.mesh_pos,
                mesh_scale=self.actions.mesh_scale,
                mesh_material=self.actions.mesh_material,
                mesh_softness=self.actions.mesh_softness,
                mesh_sdf_res=self.actions.mesh_sdf_res,
                mesh_sdf_cell_size=self.actions.mesh_sdf_cell_size,
                mesh_has_dynamics=self.actions.mesh_has_dynamics,
                boundary_type=self.actions.boundary_type,
                boundary_lower=self.actions.boundary_lower,
                boundary_upper=self.actions.boundary_upper,
            )],
        )


__all__ = [
    "ActionsCfg",
    "BOWL_SCALE",
    "TARGET_BOWL_SCALE",
    "MySceneCfg",
    "ObservationsCfg",
    "RewardsCfg",
    "TerminationsCfg",
    "TRANSPORT_ACTION_SCALE",
    "TRANSPORT_BOWL_POSITION_LOWER",
    "TRANSPORT_BOWL_POSITION_UPPER",
    "TRANSPORT_HEIGHT",
    "TRANSPORT_MPM_DOMAIN_MAX",
    "TRANSPORT_MPM_DOMAIN_MIN",
    "TRANSPORT_MPM_GRID_SIZE",
    "TRANSPORT_MPM_GRID_SIZES",
    "TRANSPORT_CAMERA_FOV_DEG",
    "TRANSPORT_MOTION_PLANE_CAMERA_LOOKAT",
    "TRANSPORT_MOTION_PLANE_CAMERA_POS",
    "TRANSPORT_OBLIQUE_CAMERA_LOOKAT",
    "TRANSPORT_OBLIQUE_CAMERA_POS",
    "TRANSPORT_ROUTE_POSITION_RANGE_X",
    "TRANSPORT_ROUTE_POSITION_RANGE_Z",
    "TransportEnvCfg",
    "TransportTaskCfg",
]
