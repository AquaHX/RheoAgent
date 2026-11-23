# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Pouring 环境配置

参考 IsaacLab 的 Manager-Based 配置风格，将配置拆分为模块化组件。
"""

from dataclasses import dataclass, field
from typing import Tuple, List, Optional

from rheo.env_cfg import (
    RheoEnvCfg, 
    BodyCfg, 
    StaticCfg,
    BoundaryCfg,
    RendererCfg,
    RenderPropCfg,
    RegionCfg,
    RobotVisualizationCfg,
    ObsTermCfg,
    RewTermCfg,
    DoneTermCfg,
    CurrTermCfg,
)
from rheo_env.domain_randomization import DomainRandomizationCfg

# 导入 MDP 模块
from rheo_env.pouring import mdp

POURING_PARTICLE_ASSETS = {
    64: "source/rheo_asset/targets/pour_target_L1.npz",
    128: "source/rheo_asset/targets/pour_target_L2.npz",
}
POURING_MPM_GRID_SIZES = tuple(POURING_PARTICLE_ASSETS)
TARGET_CUP_SCALE = 0.8
TARGET_CUP_Y_ON_TABLE = 0.112933
# glass_vis.obj / glass_close.obj 的局部杯沿 y；终止平面随目标杯缩放。

TARGET_REGION_HEIGHT = 0.06333092
# 以下只影响渲染，仿真中的空间关系（桌面、杯子、机器人底座）保持不变。
# 物理桌板 table.obj 的上表面 (仿真 y)；仅渲染的木桌桌面与之重合。
TABLE_TOP_Y = 0.03
# 实物桌高 0.35 m：GL 地面放在桌面下方 0.35 m 处 (仿真 y=-0.32)
REAL_TABLE_HEIGHT = 0.35
FLOOR_Y = TABLE_TOP_Y - REAL_TABLE_HEIGHT
# UR7e 底座 (仿真坐标)，比地面高 0.11 m，坐在白色移动底座上
ROBOT_BASE_POS = RobotVisualizationCfg().base_pos

# Scene definition
@dataclass
class MySceneCfg:
    """场景配置
    
    包含静态物体、流体、边界和渲染器配置。
    """
    # 流体配置 - 使用预生成的稳定粒子分布文件
    # type="from_file" 从 npz 文件加载，粒子坐标是相对于 agent 的归一化坐标
    # 使用通用的 pour_target.npz 文件（与材料类型无关，仅定义几何分布）
    bodies: List[BodyCfg] = field(default_factory=lambda: [
        BodyCfg(
            type="from_file",
            material="WATER",  # 将在运行时被 material 参数覆盖
            file="source/rheo_asset/targets/pour_target_L1.npz",  # Universal particle distribution (~987 particles)
            agent_relative=True,
            agent_offset=(0.5, 0.35, 0.5),  # 默认 agent 位置，运行时会被实际位置覆盖
        )
    ])
    
    # 静态物体 - 目标杯子和桌子
    statics: List[StaticCfg] = field(default_factory=lambda: [
        StaticCfg(
            file="glass_vis.obj",
            file_vis="glass_vis.obj",
            pos=(0.5, TARGET_CUP_Y_ON_TABLE, 0.5),
            euler=(0.0, 0.0, 0.0),
            scale=(TARGET_CUP_SCALE, TARGET_CUP_SCALE, TARGET_CUP_SCALE),
            material="BOTTLE",
            has_dynamics=True,
            sdf_res=512,
            softness=300.0, # 取保液体不会溢出
            sdf_cell_size=0.001,
        ),
        StaticCfg(
            file="table.obj",
            pos=(0.5, -0.01, 0.5),
            euler=(0.0, 0.0, 0.0),
            scale=(0.6, 0.6, 0.6),
            material="TABLE",
            has_dynamics=True,
        ),
    ])
    
    # 随机化配置
    randomize_target_pos: bool = True
    target_pos_range_x: Tuple[float, float] = (0.45, 0.55)
    target_pos_range_y: float = TARGET_CUP_Y_ON_TABLE
    target_pos_range_z: Tuple[float, float] = (0.45, 0.55)
    
    # 边界配置
    boundary: BoundaryCfg = field(default_factory=lambda: BoundaryCfg(
        type="cube",
        lower=(0.05, 0.05, 0.05),
        upper=(0.95, 0.95, 0.95),
    ))
    
    # 渲染器配置 (GL 渲染器)
    renderer: RendererCfg = field(default_factory=lambda: RendererCfg(
        fov=30.0,
        particle_radius=0.0075,
        scene_translation=(0.0, -FLOOR_Y, 0.0),  # 渲染地面 (仿真 y=FLOOR_Y) 移到 GL y=0
        camera_pos=(1.15, 0.9, 1.4),
        camera_lookat=(0.5, 0.4, 0.5),
        # 按实验室实物布置的论文展示画面：仅影响渲染
        style="studio",
        props=[
            # Blender 生成的 1.0 x 0.5 x 0.35 m 胡桃木桌 (script/blender/build_wood_table.py)，
            # 目标杯位于桌面正中央
            RenderPropCfg(file="table_wood_vis.ply", pos=(0.5, TABLE_TOP_Y, 0.5), gloss=0.45),
            # 机器人下方的白色移动底座，顶面与 UR 底座齐平
            RenderPropCfg(
                box_size=(0.42, ROBOT_BASE_POS[1] - FLOOR_Y, 0.42),
                pos=(ROBOT_BASE_POS[0], 0.5 * (ROBOT_BASE_POS[1] + FLOOR_Y), ROBOT_BASE_POS[2]),
                color=(0.94, 0.94, 0.93, 0.4),
            ),
            # 机器人身后的白墙与深灰踢脚线
            RenderPropCfg(box_size=(6.0, 3.0, 0.04), pos=(0.5, FLOOR_Y + 1.5, 1.62),
                          color=(0.93, 0.93, 0.92, 0.1)),
            RenderPropCfg(box_size=(6.0, 0.08, 0.012), pos=(0.5, FLOOR_Y + 0.04, 1.594),
                          color=(0.30, 0.30, 0.31, 0.3)),
        ],
        hidden_statics=(1,),  # 物理桌板 table.obj 由木桌代替显示
        static_colors={0: (0.07, 0.07, 0.075, 0.6)},  # 黑色接液杯
        effector_colors={0: (0.95, 0.95, 0.94, 0.4)},  # 白色倒液杯
        show_kinematic_boundary=False,
    ))
    
    # 区域检测配置 (用于 mesh-based 目标区域奖励)
    region: RegionCfg = field(default_factory=lambda: RegionCfg(
        mesh_file="glass_close.obj",  # 封闭的杯子 mesh (用于 SDF 包含检测)
        scale=(TARGET_CUP_SCALE, TARGET_CUP_SCALE, TARGET_CUP_SCALE),  # 与 statics[0] 的 scale 保持一致
        link_to_static_idx=0,  # 链接到第一个静态物体 (目标杯子)
        visual=False,  # 设为 True 可可视化区域 mesh
        sdf_res=128,
        sdf_cell_size=0.003,
        material="REGION",
    ))

# MDP settings
@dataclass
class ActionsCfg:
    """动作配置
    
    从原 AgentCfg 拆分，包含执行器、Mesh 和边界配置。
    """
    # Agent 类型
    agent_type: str = "AgentRigid"
    collide_type: str = "none"
    kinematic_boundary_enabled: bool = True
    kinematic_boundary_geometry: str = "mesh_sdf"
    kinematic_boundary_friction_model: str = "hb_wall_traction"
    # 杯壁固定滑移长度，单位为米；零表示无滑移基线。
    kinematic_boundary_slip_length: float = 0.0
    # 杯内未解析黏性扩散的固定几何闭合系数，不参与材料随机化。
    kinematic_boundary_subgrid_diffusion_coefficient: float = 0.0
    kinematic_boundary_contact_distance: float = 0.0
    # 杯内解析 collider 标定偏移：0.771 mm。
    kinematic_boundary_interior_offset: float = 0.00077102225
    # 弱形式 HB 壁面剪切：冲量 τ·dx²·N(φ/dx)·dt 按二次 B 样条分到 1.5dx 带内节点并除以节点质量，
    # 亚网格扩散相应从 1.5dx 开始。默认关闭（论文结果）；play.py --weak-form-wall-force 打开。
    kinematic_boundary_weak_form_wall_force: bool = False
    
    # 执行器配置
    effector_type: str = "Rigid"
    init_pos: Tuple[float, float, float] = (0.5, 0.35, 0.5)
    init_euler: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    action_dim: int = 6
    # action_scale_v: 将 tanh 输出 [-1, 1] 缩放为速度 (m/s)
    # 例如 action_scale_v = (0.5, 0.5, 0.5, 1.0, 1.0, 1.0) 表示:
    #   - 线速度最大 0.5 m/s
    #   - 角速度最大 1.0 rad/s
    action_scale_v: Tuple[float, ...] = (0.05, 0.05, 0.05, 0.0, 0.0, 0.75)
    # 随机化配置
    randomize_agent_pos: bool = True
    agent_pos_range_x: Tuple[float, float] = (0.45, 0.55)
    agent_pos_range_y: Tuple[float, float] = (0.35, 0.4)
    agent_pos_range_z: Tuple[float, float] = (0.45, 0.55)
    
    # Mesh 配置
    mesh_file: str = "glass_vis.obj"
    mesh_file_vis: Optional[str] = "glass_vis.obj"
    mesh_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    mesh_scale: Tuple[float, float, float] = (0.8, 0.8, 0.8)
    mesh_material: str = "AGENT_CUP"  # 使用独立材质，支持摩擦力随机化 (0-1)
    # softness 控制碰撞的"软度"，值越低碰撞越硬
    # 666.0 太高导致水穿透杯子底部！降低到 50-100 可以防止穿透
    mesh_softness: float = 300.0
    # SDF 配置：提高分辨率以改善碰撞检测
    mesh_sdf_res: int = 512  # 更高分辨率
    mesh_sdf_cell_size: float = 0.001  # 更小的 cell size (2mm)
    mesh_has_dynamics: bool = True
    
    # Agent 运动边界
    # 参考 kinematic cup 任务范围，XZ 平移到当前 0.5 中心。
    boundary_type: str = "cube"
    boundary_lower: Tuple[float, float, float] = (0.325, 0.35, 0.325)
    boundary_upper: Tuple[float, float, float] = (0.675, 0.4, 0.675)


@dataclass
class ObservationsCfg:
    """观测配置
    
    定义策略使用的观测项。
    
    Multi-Stream Fusion 观测空间:
    - 视觉流: grid_sensor_2d (50x50x2 = 5000 维)
        - channel 0: 液体粒子占用
        - channel 1: 目标粒子占用
    - 本体流: agent_state (13 维: pos(3) + quat(4) + linear_vel(3) + angular_vel(3))
    - 物理流: physics_params (5 维；第5项是壁面滑移长度 lambda) [可选]
    
    总观测维度: 50*50*2 + 13 + (5 if include_physics_params else 0) = 5013 或 5018
    """
    
    @dataclass
    class PolicyCfg:
        """策略观测组配置
        
        观测组成:
        1. grid_sensor_2d: 50x50x2 的 egocentric 俯视图
        2. agent_state: Agent 位置、姿态、线速度、角速度 (13维)
        3. physics_params: Herschel-Bulkley 参数 + 壁面滑移长度 lambda (5维) [可选]
        """
        # 观测项 (保持顺序)
        # GridSensor2D 观测: egocentric 俯视图
        # tags 决定输出通道: ["fluid", "target"] 输出2通道, ["fluid"] 输出1通道
        grid_sensor_2d: ObsTermCfg = field(default_factory=lambda: ObsTermCfg(
            func=mdp.grid_sensor_2d,
            params={
                "grid_size": (50, 50),       # 网格大小 (M, N)
                "cell_size": 0.02,           # 单元格大小（米），50*0.02=1.0m 感知范围
                "visualize": False,          # 是否可视化 grid sensor
                "tags": ["fluid", "target"], # 观测对象列表: "fluid"=液体, "target"=目标
                "min_distance": 0.08,         # actor 最近观测距离（米），液体粒子距 agent 小于此值被忽略
                "critic_min_distance": 0.0,   # 非对称 actor-critic：critic 特权观测无近场裁剪（需配套 obs_groups["critic"]=["critic"]）
            },
        ))
        # Agent 状态观测 (本体感知)
        agent_state: ObsTermCfg = field(default_factory=lambda: ObsTermCfg(
            func=mdp.agent_state,
            params={},
        ))
        # 物理参数观测 (Herschel-Bulkley bulk model; wall slip is fixed)
        physics_params: ObsTermCfg = field(default_factory=lambda: ObsTermCfg(
            func=mdp.physics_params,
            params={},
        ))
        
        # 是否包含物理参数观测
        include_physics_params: bool = True
        
        # 要排除的物理参数列表 (仅在 include_physics_params=True 时生效)
        # 可选值: "rho", "mu", "yield_stress", "flow_index", "slip_length"
        # slip_length 是杯壁 Navier 滑移长度 lambda，单位为米。
        # 例如: ["rho"] 表示只排除 rho，其他4个参数正常输出
        # 空列表 [] 表示不排除任何参数（输出全部5个）
        exclude_physics_params: List[str] = field(
            default_factory=list
        )
        
        # 是否启用噪声
        enable_corruption: bool = False
        # 是否拼接观测
        concatenate_terms: bool = True
    
    # 观测组
    policy: PolicyCfg = field(default_factory=PolicyCfg)


@dataclass
class RewardsCfg:
    """奖励配置
    
    定义任务的奖励项及其权重。
    
    奖励设计原则：
    1. sinkhorn_reward: 主要奖励，驱动液体接近目标分布
    2. target_region_reward: 辅助奖励，奖励粒子进入目标杯子
    3. spillage_penalty: 溢出惩罚，惩罚落在目标杯子外的液体（解决低粘度液体过快倾倒的问题）
    4. action_amplitude_penalty: 动作幅度惩罚，抑制不必要的持续运动
    5. action_smoothness_penalty: 带死区的动作变化惩罚，抑制大加速度和抖动
    """
    # Sinkhorn Divergence 奖励（Wasserstein 距离，完全可微）
    # sinkhorn_reward: RewTermCfg = field(default_factory=lambda: RewTermCfg(
    #     func=mdp.sinkhorn_reward,
    #     weight=10.0,  # 主要奖励
    #     params={
    #         "blur": 0.05,  # 熵正则化参数
    #         "target_offset": (0.0, 0.0, 0.0),  # 目标偏移
    #     },
    # ))
    
    # 目标区域奖励（基于 mesh SDF 检测粒子是否在目标区域内）
    # 使用 glass_close.obj 作为封闭区域 mesh，通过 SDF 判断粒子是否在区域内
    target_region_reward: RewTermCfg = field(default_factory=lambda: RewTermCfg(
        func=mdp.target_region_reward,
        weight=50.0,  # 辅助奖励
        params={
            "use_mesh_region": True,  # 启用 mesh-based 区域检测 (使用 RegionManager)
            "clip_reward": 1.0,       # 奖励裁剪范围
            "debug": False,           # 调试模式（设为True可打印详细信息）
            # 以下参数仅在 use_mesh_region=False 时使用 (圆柱形区域回退)
            "region_radius": 0.0504,   # 圆柱形区域半径（XZ平面）
            "region_height": 0.108,    # 圆柱形区域高度（从杯底向上）
        },
    ))
    
    # 时间惩罚 (Time Penalty) —— 鼓励智能体尽快完成任务
    # 每一步给予固定的负奖励，累积的时间惩罚会驱动智能体学习更高效的策略
    # 权重设置建议：不宜过大，否则智能体可能为了快速结束而牺牲精度
    time_penalty: RewTermCfg = field(default_factory=lambda: RewTermCfg(
        func=mdp.time_penalty,
        weight=-0.01,  # 时间惩罚权重
        params={
            "penalty_per_step": 1.0,  # 每步惩罚值（负数）
            "debug": False,              # 调试模式
        },
    ))
    
    # 完成奖励 (Completion Bonus) —— 一次性大奖励
    # 当粒子收集率超过阈值时给予一次性大奖励，鼓励智能体完成任务
    # 每个 episode 只能获得一次
    completion_bonus: RewTermCfg = field(default_factory=lambda: RewTermCfg(
        func=mdp.completion_bonus,
        weight=0.0,  # 完成奖励权重
        params={
            "threshold": 0.95,   # 收集率阈值（0-1），超过该值触发奖励
            "max_steps": 50,     # 最大步数，奖励 = max_steps - current_step
            "debug": False,      # 调试模式
        },
    ))
    
    # 溢出惩罚 (Spillage Penalty) —— 解决动力学方差的核心
    # 在全随机动力学下，区分"水"和"蜂蜜"的唯一线索就是——"水倒快了会洒出来"
    # 如果不惩罚洒水，智能体就会学到一个"暴力倾倒"的策略
    # spillage_penalty: RewTermCfg = field(default_factory=lambda: RewTermCfg(
    #     func=mdp.spillage_penalty_outside_target,
    #     weight=10.0,  # 较高权重，使智能体重视溢出问题
    #     params={
    #         "region_radius": 0.07,   # 目标杯子半径（与 target_region_reward 一致）
    #         "region_height": 0.15,   # 目标区域高度
    #         "floor_height": 0.05,    # 地面高度
    #         "clip_penalty": 1.0,     # 惩罚裁剪范围
    #         "debug": False,          # 调试模式
    #     },
    # ))
    
    # 动作幅度惩罚 (Action Amplitude) —— 抑制不必要的持续运动
    action_amplitude: RewTermCfg = field(default_factory=lambda: RewTermCfg(
        func=mdp.action_amplitude_penalty,
        weight=0.0, # 0.2
        params={
            "debug": False,
        },
    ))

    # 动作变化/加速度惩罚 (Action Acceleration) —— 降低抖动
    action_smoothness: RewTermCfg = field(default_factory=lambda: RewTermCfg(
        func=mdp.action_smoothness_penalty,
        weight=0.0,  # 适中权重，不要过度抑制动作 0.25
        params={
            "epsilon": 0.05,         # 动作变化 RMS 死区
            "debug": False,          # 调试模式
        },
    ))


@dataclass
class TerminationsCfg:
    """终止条件配置
    
    定义任务的终止条件。
    """
    # 超时终止
    time_out: DoneTermCfg = field(default_factory=lambda: DoneTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={},
    ))
    
    pour_over: DoneTermCfg = field(default_factory=lambda: DoneTermCfg(
        func=mdp.pour_over, # mdp.pour_over
        # 材料已落到杯沿以下后，episode 已结束（可能成功，也可能洒出失败）。
        time_out=False,
        params={
            "particle_ratio": 0.99,
            "delay_step": 300,
            "region_height": TARGET_REGION_HEIGHT,
        },
    ))


##
# Environment configuration
##


@dataclass
class PouringEnvCfg(RheoEnvCfg):
    """Pouring 环境主配置
    
    流体倾倒任务：控制玻璃杯将流体倒入目标容器。
    整合所有子配置。
    """
    # 场景配置
    scene: MySceneCfg = field(default_factory=MySceneCfg)
    
    # MDP 配置
    actions: ActionsCfg = field(default_factory=ActionsCfg)
    observations: ObservationsCfg = field(default_factory=ObservationsCfg)
    rewards: RewardsCfg = field(default_factory=RewardsCfg)
    terminations: TerminationsCfg = field(default_factory=TerminationsCfg)
    
    # Domain Randomization 配置。与论文中 pouring 的共享材料参数域一致。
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
    
    # 基础参数
    # max_episode_length: 单个 episode 最大步数 (物理步)
    # 每步时间 = dt * n_substeps = 2ms
    # max_episode_length=20000 → 总时间 40s
    # 决策步 = 20000 / 50 = 400 步
    max_episode_length: int = 40000 # 3500
    
    # 控制决策频率
    # decimation=50 → 每50步执行一次决策
    # 决策频率 = 1 / (50 * 2ms) = 10 Hz
    decimation: int = 50
    
    # 物理参数
    gravity: Tuple[float, float, float] = (0.0, -9.8, 0.0)
    mpm_domain_min: Tuple[float, float, float] = (0.25, 0.0, 0.25)
    mpm_domain_max: Tuple[float, float, float] = (0.75, 0.8, 0.75)
    mpm_grid_cell_size: float = 1.0 / 64
    mpm_grid_size: Optional[int] = None
    # 有效粘度在 200 Pa·s 截断；CFL 必须使用同一上限，而不是 K 的上限。
    mpm_max_viscosity: float = 200.0
    mpm_viscous_cfl_enabled: bool = True
    
    def __post_init__(self):
        """后初始化：从子配置同步到基类配置"""
        from rheo.config_compiler import ConfigCompiler

        if self.mpm_grid_size is not None:
            if self.mpm_grid_size not in POURING_PARTICLE_ASSETS:
                raise ValueError(f"Pouring grid must be one of {POURING_MPM_GRID_SIZES}")
            self.mpm_grid_cell_size = 1.0 / self.mpm_grid_size
            for body in self.scene.bodies:
                if body.file in POURING_PARTICLE_ASSETS.values():
                    body.file = POURING_PARTICLE_ASSETS[self.mpm_grid_size]

        ConfigCompiler.compile(self)

        # 同步 scene 配置到基类
        self.bodies = self.scene.bodies
        self.statics = self.scene.statics
        self.boundary = self.scene.boundary
        self.renderer = self.scene.renderer
        
        # 验证配置一致性
        self._validate_config()
        
        # 编译底层 AgentCfg
        from rheo.env_cfg import AgentCfg, EffectorCfg
        self.agent = AgentCfg(
            type=self.actions.agent_type,
            collide_type=self.actions.collide_type,
            kinematic_boundary_enabled=self.actions.kinematic_boundary_enabled,
            kinematic_boundary_geometry=self.actions.kinematic_boundary_geometry,
            kinematic_boundary_friction_model=self.actions.kinematic_boundary_friction_model,
            kinematic_boundary_slip_length=self.actions.kinematic_boundary_slip_length,
            kinematic_boundary_subgrid_diffusion_coefficient=self.actions.kinematic_boundary_subgrid_diffusion_coefficient,
            kinematic_boundary_contact_distance=self.actions.kinematic_boundary_contact_distance,
            kinematic_boundary_interior_offset=self.actions.kinematic_boundary_interior_offset,
            kinematic_boundary_weak_form_wall_force=self.actions.kinematic_boundary_weak_form_wall_force,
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
                mesh_sdf_res=getattr(self.actions, 'mesh_sdf_res', 256),
                mesh_sdf_cell_size=getattr(self.actions, 'mesh_sdf_cell_size', 0.002),
                mesh_has_dynamics=getattr(self.actions, 'mesh_has_dynamics', True),
                boundary_type=self.actions.boundary_type,
                boundary_lower=self.actions.boundary_lower,
                boundary_upper=self.actions.boundary_upper,
            )]
        )
    
    def _validate_config(self):
        """验证配置的一致性，提前发现潜在问题"""
        # 检查决策步数
        effective_decisions = self.max_episode_length // self.decimation
        if effective_decisions < 10:
            print(f"[WARNING] 决策步数仅 {effective_decisions} 步，可能太少!")
            print(f"  max_episode_length={self.max_episode_length}, decimation={self.decimation}")
        
        # 打印配置摘要
        print(f"[PouringEnvCfg] 配置验证通过:")
        print(f"  max_episode_length: {self.max_episode_length} 物理步 ({self.max_episode_length * 0.002:.2f}s)")
        print(f"  decimation: {self.decimation}")
        print(f"  决策步: {effective_decisions}")
        print(f"  action_scale_v: {self.actions.action_scale_v}")
