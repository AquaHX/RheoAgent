# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""RheoAgent 环境配置基类 (Environment Configuration Base Classes)

使用 dataclass 定义环境配置，参考 Isaac Lab 的配置风格。
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Any, Callable, Dict


@dataclass
class EffectorCfg:
    """执行器配置"""
    type: str = "Rigid"
    init_pos: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    init_euler: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    action_dim: int = 6
    # action_scale_v 必须与 action_dim 匹配，用于将 action 缩放为速度
    action_scale_v: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    
    # Mesh 配置
    mesh_file: str = ""
    mesh_file_vis: Optional[str] = None  # 可视化模型（可选）
    mesh_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    mesh_scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    mesh_material: str = "STIRRER"
    mesh_softness: float = 100.0
    mesh_sdf_res: int = 128
    mesh_sdf_cell_size: float = 0.003  # Smaller cell size for better collision accuracy
    mesh_has_dynamics: bool = True
    
    # Boundary 配置
    boundary_type: str = "cube"
    boundary_lower: Tuple[float, float, float] = (0.05, 0.05, 0.05)
    boundary_upper: Tuple[float, float, float] = (0.95, 0.95, 0.95)
    # Cylinder boundary
    boundary_xz_radius: float = 0.42
    boundary_xz_center: Tuple[float, float] = (0.5, 0.5)
    boundary_y_range: Tuple[float, float] = (0.05, 0.95)


@dataclass
class AgentCfg:
    """Agent 配置"""
    type: str = "AgentRigid"
    collide_type: str = "particle"  # ['none', 'particle', 'grid', 'both']
    kinematic_boundary_enabled: bool = False
    kinematic_boundary_geometry: str = "analytic_frustum"
    kinematic_boundary_friction_model: str = "coulomb"
    kinematic_boundary_slip_length: float = 0.0
    kinematic_boundary_subgrid_diffusion_coefficient: float = 0.1
    kinematic_boundary_contact_distance: float = 0.0
    kinematic_boundary_interior_offset: float = 0.0
    # 弱形式 HB 壁面剪切（B 样条 1.5dx 分配、除以节点质量）；默认关闭，保持论文结果的 0.75dx 壁面牵引。
    kinematic_boundary_weak_form_wall_force: bool = False
    effectors: List[EffectorCfg] = field(default_factory=list)


@dataclass
class BodyCfg:
    """流体/物体配置
    
    所有长度单位为米 (m)
    
    支持的 type:
    - "cylinder": 圆柱体，使用 center, height, radius
    - "cube": 立方体，使用 lower, upper
    - "ball": 球体，使用 center, radius
    - "from_file": 从预生成的 npz 文件加载稳定粒子分布
                   用于 per env reset 时直接使用稳定状态的粒子
    """
    type: str = "cylinder"  # cube, cylinder, ball, from_file
    material: str = "WATER"
    
    # Common parameters
    center: Tuple[float, float, float] = (0.5, 0.5, 0.5)  # 中心位置 (m)
    
    # Cylinder parameters
    height: float = 0.2  # 高度 (m)
    radius: float = 0.1  # 半径 (m)
    
    # Cube parameters
    lower: Tuple[float, float, float] = (0.4, 0.4, 0.4)  # 下界 (m)
    upper: Tuple[float, float, float] = (0.6, 0.6, 0.6)  # 上界 (m)
    
    # Ball parameters (uses center and radius)
    
    # from_file parameters
    file: str = ""  # npz 文件路径，包含预生成的稳定粒子分布
                    # 文件格式: particles (N, 3) 归一化坐标（相对于 agent 原点）
    agent_relative: bool = True  # 是否相对于 agent 位置
                                  # True: particles + agent_pos = 世界坐标
                                  # False: particles 直接作为世界坐标
    agent_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # agent 位置偏移（初始化时使用）


@dataclass
class StaticCfg:
    """静态物体配置"""
    file: str = ""
    file_vis: Optional[str] = None
    pos: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    euler: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    material: str = "TABLE"
    has_dynamics: bool = True
    sdf_res: int = 128
    sdf_cell_size: float = 0.003  # Smaller cell size for better collision accuracy
    softness: float = 0.0  # Softness for collision response (0 = hard collision, >0 = soft collision)
                           # Higher values create softer boundaries with smoother collision response


@dataclass
class RegionCfg:
    """区域检测配置
    
    用于定义粒子包含检测区域的 mesh 配置。
    区域 mesh 使用 SDF 进行包含检测，但不参与物理碰撞。
    可以链接到静态物体，使其位置与静态物体同步。
    
    Attributes:
        mesh_file: 封闭区域的 mesh 文件名 (e.g., "glass_close.obj")
        scale: 缩放因子 (x, y, z)
        link_to_static_idx: 链接到的静态物体索引 (e.g., 0 = 第一个静态物体)
        visual: 是否渲染该区域 mesh (用于调试可视化)
        sdf_res: SDF 体素分辨率
        sdf_cell_size: SDF 体素单元大小 (m)
        material: 材质名称 (用于颜色查找)
    """
    mesh_file: str = "glass_close.obj"
    mesh_file_vis: Optional[str] = None  # 可视化 mesh（None 则与 mesh_file 相同）
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    link_to_static_idx: int = 0  # 链接到第一个静态物体 (目标杯子)
    visual: bool = False  # 是否渲染区域 mesh
    sdf_res: int = 128
    sdf_cell_size: float = 0.003
    material: str = "REGION"  # 使用半透明颜色


@dataclass
class BoundaryCfg:
    """边界配置"""
    type: str = "cube"
    lower: Tuple[float, float, float] = (0.05, 0.05, 0.05)
    upper: Tuple[float, float, float] = (0.95, 0.95, 0.95)
    
    # Cylinder boundary
    xz_radius: float = 0.42
    xz_center: Tuple[float, float] = (0.5, 0.5)
    y_range: Tuple[float, float] = (0.05, 0.95)


@dataclass
class RobotVisualizationCfg:
    """Renderer-only kinematic robot visualization.

    This is a visual overlay: it does not participate in simulation,
    collisions, rewards, observations, or agent control.
    """
    enable: bool = False
    # 留空则依次查找 $UR_DESCRIPTION_ROOT 与 source/rheo_asset/robots/ur_description
    ur_description_root: str = ""
    ur_type: str = "ur7e"
    # URDF uses z-up. Rheo scenes use y-up, so the default rotates UR z to
    # world y. Override this with calibrated base pose for real alignment.
    # Mirror the calibrated base across the XY pouring plane z=0.5.
    # Simulation coordinates; the Pouring renderer raises the scene by 0.21 m.
    base_pos: Tuple[float, float, float] = (0.42, -0.21, 0.97)
    base_rpy: Tuple[float, float, float] = (-1.5707963267948966, 3.141592653589793, 0.0)
    length_scale: float = 0.932
    tool0_to_target_pos: Tuple[float, float, float] = (0.0, 0.0, 0.045)
    # 从对面夹持杯子，安装方向随 base 同步转向，杯子姿态保持原样。
    tool0_to_target_rpy: Tuple[float, float, float] = (0.0, 3.141592653589793, 0.0)
    target_source: str = "agent_effector_0"
    mesh_kind: str = "visual"
    use_mesh_colors: bool = True


@dataclass
class RenderPropCfg:
    """仅渲染的场景道具：不参与仿真、碰撞、奖励和观测。

    颜色均为 sRGB；第 4 个分量是高光系数 (0~1)，不是透明度。
    """
    # source/rheo_asset/meshes/raw/ 下的 .ply/.obj（可带顶点色）；为 None 时用 box_size 生成长方体
    file: Optional[str] = None
    box_size: Optional[Tuple[float, float, float]] = None  # 长方体边长 (m)，中心在 pos
    pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # 仿真坐标 (m)
    euler: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # xyz 欧拉角 (度)
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    # 覆盖顶点色；None 时用文件中的顶点色（无顶点色则为浅灰）
    color: Optional[Tuple[float, float, float, float]] = None
    gloss: float = 0.5  # 未指定 color 时的高光系数


@dataclass
class RendererCfg:
    """Renderer configuration.

    所有长度单位为米 (m)
    """
    # 画面风格："default" 为原始聚光灯效果；"studio" 为浅色背景、柔和光照与水磨石地面，
    # 用于论文展示。只影响 GL 渲染，不影响仿真。
    style: str = "default"
    # 仅渲染的道具（木桌、背景墙等）
    props: List[RenderPropCfg] = field(default_factory=list)
    # 在渲染中隐藏的 statics 下标（例如被木桌替代的物理桌板），物理不变
    hidden_statics: Tuple[int, ...] = ()
    # 仅渲染的颜色覆盖：statics / effectors 下标 -> sRGB + 高光系数
    static_colors: Dict[int, Tuple[float, float, float, float]] = field(default_factory=dict)
    effector_colors: Dict[int, Tuple[float, float, float, float]] = field(default_factory=dict)
    # 仅渲染的不透明度：statics / effectors 下标 -> 0~1（<1 时在液体之后半透明绘制，可看到容器内液体）
    static_opacity: Dict[int, float] = field(default_factory=dict)
    effector_opacity: Dict[int, float] = field(default_factory=dict)
    # 仅渲染的液体颜色覆盖 (R, G, B, A)，A 与 macros.COLOR 同义；None 时按材料默认色
    fluid_color: Optional[Tuple[float, float, float, float]] = None
    # 是否绘制运动学杯壁边界的红色线框（调试用）
    show_kinematic_boundary: bool = True
    camera_pos: Optional[Tuple[float, float, float]] = None  # 相机位置 (m)
    camera_lookat: Optional[Tuple[float, float, float]] = None  # 相机朝向点 (m)
    # 仅平移 GL 渲染坐标，包含物体、粒子、相机及灯光；地面保持不动。
    scene_translation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    fov: float = 30.0  # 视场角 (度)
    particle_radius: float = 0.0075  # 粒子渲染半径 (m)
    # 连续流体表面重建的粒子间距 (m)；None 表示使用 MPM 粒子间距 dx / 2
    fluid_rest_distance: Optional[float] = None
    render_particle: bool = False  # True=粒子渲染；False=连续流体表面渲染
    backend: str = "gl"  # "gl" for interactive debug, "blender" for offline PBR

    # Blender offline backend
    output_dir: str = "renders/blender"
    blender_executable: str = "blender"
    resolution: Tuple[int, int] = (960, 540)
    samples: int = 128
    engine: str = "BLENDER_EEVEE_NEXT"
    camera_lens: float = 52.0
    auto_camera: bool = True
    background: Tuple[float, float, float] = (0.025, 0.02, 0.018)
    fluid_radius_scale: float = 1.6
    fluid_grid_spacing: Optional[float] = None
    fluid_grid_padding: int = 3
    fluid_iso_level: float = 0.45
    fluid_density: float = 2.0
    save_blend: bool = False
    render_env_id: int = 0
    
    # Light configuration
    light_pos: Optional[Tuple[float, float, float]] = None  # 光源位置 (m)
    light_lookat: Optional[Tuple[float, float, float]] = None  # 光源朝向点 (m)
    light_fov: float = 50.0  # 光源视场角 (度)
    
    # Multi-environment layout
    env_spacing: float = 1.2  # 环境间距 (m)，多环境渲染时每个环境中心的距离

    # Interactive camera controls (human render mode)
    # 鼠标交互：左键旋转，右键/中键平移，滚轮缩放；Shift+左键也可平移。
    interactive_camera: bool = True
    orbit_sensitivity: float = 0.005  # 鼠标拖拽旋转灵敏度 (rad/pixel)
    pan_sensitivity: float = 0.0015  # 鼠标拖拽平移灵敏度 (m/pixel, 会随距离缩放)
    zoom_sensitivity: float = 0.12  # 鼠标滚轮/按键缩放比例
    min_camera_distance: float = 0.05  # 相机离 lookat 最近距离 (m)
    max_camera_distance: float = 100.0  # 相机离 lookat 最远距离 (m)
    # 相机跟随 agent（第一个 effector）：每帧把 lookat 移到 effector 位置，
    # 保持初始的 camera_pos - camera_lookat 偏移。仅单环境渲染时生效。
    camera_follow_agent: bool = False
    robot_visualization: RobotVisualizationCfg = field(default_factory=RobotVisualizationCfg)

    # 可选的 MPM 工作空间边界轮廓，仅用于可视化。
    workspace_bounds_visible: bool = False
    # 轮廓的范围 (仿真坐标, m)；None 时使用 MPM 计算域 mpm_domain_min / mpm_domain_max
    workspace_bounds_min: Optional[Tuple[float, float, float]] = None
    workspace_bounds_max: Optional[Tuple[float, float, float]] = None
    workspace_bounds_dash_length: float = 0.08
    workspace_bounds_gap_length: float = 0.04
    workspace_bounds_line_width: float = 0.004
    workspace_bounds_color: Tuple[float, float, float, float] = (
        0.15,
        0.80,
        0.95,
        0.90,
    )


##
# MDP Term 配置类 (参考 Isaac Lab 风格)
##


@dataclass
class ObsTermCfg:
    """观测项配置
    
    用于定义单个观测项的配置，包括观测函数、参数和噪声。
    
    Attributes:
        func: 观测函数，签名: func(env, **params) -> np.ndarray
        params: 传递给观测函数的额外参数
        noise: 噪声配置（可选）
        clip: 裁剪范围 (min, max)（可选）
    """
    func: Optional[Callable] = None
    params: Dict[str, Any] = field(default_factory=dict)
    noise: Optional[Any] = None
    clip: Optional[Tuple[float, float]] = None


@dataclass
class RewTermCfg:
    """奖励项配置
    
    用于定义单个奖励项的配置，包括奖励函数、权重和参数。
    
    Attributes:
        func: 奖励函数，签名: func(env, **params) -> float
        weight: 奖励权重
        params: 传递给奖励函数的额外参数
    """
    func: Optional[Callable] = None
    weight: float = 1.0
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DoneTermCfg:
    """终止条件配置
    
    用于定义单个终止条件的配置。
    
    Attributes:
        func: 终止条件函数，签名: func(env, **params) -> bool
        time_out: 是否为超时终止（用于区分 terminated 和 truncated）
        params: 传递给终止函数的额外参数
    """
    func: Optional[Callable] = None
    time_out: bool = False
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CurrTermCfg:
    """课程项配置
    
    用于定义课程学习的配置。
    
    Attributes:
        func: 课程函数，签名: func(env, env_ids, **params) -> Any
        params: 传递给课程函数的额外参数
    """
    func: Optional[Callable] = None
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RheoEnvCfg:
    """环境基础配置

    所有环境配置类应继承此类。
    
    单位系统: SI单位
    - 距离: 米 (m), 仿真空间 1 = 1m
    - 时间: 秒 (s)
    - 质量: 千克 (kg)
    - 密度: kg/m³
    - 粘度: Pa·s 或 Pa·s^n
    - 重力: m/s²
    """
    # 基础仿真参数
    dim: int = 3
    max_episode_length: int = 500  # 单个 episode 最大步数 (物理步)
    # action 由 tanh 输出，范围 [-1, 1]
    # 最终速度 = action × action_scale_v
    
    # === 粒子生成参数 ===
    particle_density: float = 1e6  # 粒子采样密度 (particles/m³)
                                    # 控制从流体体积生成的 MPM 粒子数量
                                    # 1e6 = 100万粒子/m³, 典型值: 5e5 ~ 2e6
    
    n_obs_ptcls_per_body: int = 200  # 观测粒子采样数
                                      # 从所有粒子中均匀采样用于观测
                                      # 典型值: 100 ~ 500
    
    # === 物理模拟参数 ===
    gravity: Tuple[float, float, float] = (0.0, -9.8, 0.0)  # 重力加速度 (m/s²)
    
    # 世界坐标范围为 [min, max]，三个方向可独立设置。
    mpm_domain_min: Tuple[float, float, float] = (0.25, 0.0, 0.25)
    mpm_domain_max: Tuple[float, float, float] = (0.75, 0.5, 0.75)
    # 各方向使用相同单元边长；可设为 1/32、1/64 或 1/128。
    mpm_grid_cell_size: float = 1.0 / 128
    # 每次环境物理步推进的固定仿真时间；子步数量自适应以满足稳定性上限。
    simulator_step_time: float = 2e-3
    # 乘在 2e-2 * dx 上的 MPM 时间步安全系数；越小越稳定但计算越慢。
    mpm_dt_safety_factor: float = 1.0
    # HB 有效粘度的全局截断（Pa·s），同时作为粘性 CFL 的粘度上界。
    mpm_max_viscosity: float = 200.0
    # 液体体积比 J 的上下限 (min, max)；None 表示不限制（论文结果的设置）。屈服应力材料在细网格（1/128 m）上
    # 孤立液滴会被压到 J≤0 并出现 NaN；新训练可用 train.py --mpm-liquid-j-bounds 0.5 2 打开。
    mpm_liquid_j_bounds: Optional[Tuple[float, float]] = None
    # 启用后从 domain_randomization 的最低 rho 和 mpm_max_viscosity
    # 计算显式粘性扩散 CFL。
    mpm_viscous_cfl_enabled: bool = False
    # 隐式网格粘性。开启后粘性不再限制 MPM 子步数量，而由固定迭代的
    # backward-Euler 扩散求解器处理。
    mpm_implicit_viscosity_enabled: bool = False
    mpm_implicit_viscosity_iterations: int = 8
    mpm_implicit_viscosity_theta: float = 1.0
    # None 保持纯 PIC/APIC；数值为按真实时间定义的 PIC 混合率 (1/s)。
    mpm_flip_pic_damping_rate: Optional[float] = None
    # Opt-in geometric anti-clustering; does not enforce incompressibility.
    mpm_particle_redistribution_iterations: int = 0
    
    # === 运行时配置 ===
    num_envs: int = 1  # GPU 并行环境数量
                       # 1 = 单环境, 64 = 批量并行
                       # 影响: 内存占用 ∝ num_envs
    
    seed: int = 0  # 随机种子（可重复性）
    
    # === 控制决策频率 ===
    decimation: int = 50  # 控制决策频率降采样因子
                          # 每 decimation 个物理步执行一次动作/观测/奖励计算
                          # dt * n_substeps = simulator_step_time = 2ms
                          # decimation=50 → 决策频率 100ms = 10Hz
                          # 典型值: 10 (50Hz), 50 (10Hz), 100 (5Hz)
    
    # 组件配置
    agent: Optional[AgentCfg] = None
    bodies: List[BodyCfg] = field(default_factory=list)
    statics: List[StaticCfg] = field(default_factory=list)
    boundary: Optional[BoundaryCfg] = None
    renderer: Optional[RendererCfg] = None
    
    # Loss 配置
    loss_type: str = "diff"  # diff, default
    loss_enabled: bool = True
    
    # Checkpoint 配置
    ckpt_dest: str = 'gpu'  # 'gpu', 'cpu', 'disk'
    
    # Episode 配置
    is_finite_horizon: bool = True  # 是否为有限 horizon 任务

    def resolve(self):
        """Compile this user-facing config into a canonical runtime config."""
        from rheo.config_compiler import ConfigCompiler

        return ConfigCompiler.compile(self)

def cfg_to_dict(cfg) -> dict:
    """将 dataclass 配置转换为字典"""
    from dataclasses import asdict, is_dataclass
    if is_dataclass(cfg):
        return asdict(cfg)
    return dict(cfg)
