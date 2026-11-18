# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Pouring 环境奖励函数

定义流体倾倒任务的奖励函数。
所有奖励函数支持 env_id 参数以支持向量化环境的 per-env 奖励计算。
"""

import math
import numpy as np
import torch
from typing import TYPE_CHECKING, Tuple, Optional

if TYPE_CHECKING:
    from rheo.env_base import RheoEnvBase


def _is_keops_runtime_error(error: BaseException) -> bool:
    """Return whether a KeOps CUDA module failed to load at runtime."""
    message = str(error).lower()
    return "keops" in message and (
        "cuda error" in message
        or "invalid image" in message
        or "cumoduleloaddata" in message
    )


def _squeeze_single_env_state(state: dict) -> dict:
    """Squeeze batch dimension from single-env state.
    
    get_rl_state(env_ids=int) returns arrays with shape (1, ...).
    This helper squeezes the first dimension for single-env processing.
    """
    squeezed = {}
    for key, val in state.items():
        if val is None:
            squeezed[key] = val
        elif isinstance(val, (np.ndarray, torch.Tensor)):
            # Squeeze if first dim is 1 and total dims > 1
            if val.ndim > 1 and val.shape[0] == 1:
                squeezed[key] = val[0]
            else:
                squeezed[key] = val
        else:
            squeezed[key] = val
    return squeezed


def particles_in_target(
    env: "RheoEnvBase",
    env_id: int = 0,
    target_pos: Tuple[float, float, float] = (0.5, 0.15, 0.5),
    target_radius: float = 0.1,
    _cached_state: Optional[dict] = None,
) -> float:
    """计算目标区域内的粒子数量作为奖励
    
    Args:
        env: 环境实例
        env_id: 环境 ID（用于向量化环境）
        target_pos: 目标位置 (x, y, z)
        target_radius: 目标区域半径
        _cached_state: 预获取的状态缓存（用于批量计算优化）
        
    Returns:
        奖励值（目标区域内的粒子比例）
    """
    state = _cached_state if _cached_state is not None else env.taichi_env.simulator.get_rl_state(env_ids=env_id)
    state = _squeeze_single_env_state(state)
    if state.get('x') is None:
        return 0.0
    
    particles = state['x']  # torch.Tensor on CUDA
    used = state['used']    # torch.Tensor on CUDA
    
    # 只考虑活跃的粒子
    active_particles = particles[used > 0]
    total_particles = active_particles.shape[0]
    if total_particles == 0:
        return 0.0
    
    # 获取 per-env 目标位置并转为 torch tensor
    if hasattr(env, '_target_positions') and env_id in env._target_positions:
        target = env._target_positions[env_id]
    else:
        target = target_pos
    
    # 确保 target 是正确设备上的 tensor
    if not isinstance(target, torch.Tensor):
        target = torch.tensor(target, dtype=active_particles.dtype, device=active_particles.device)
    else:
        target = target.to(device=active_particles.device)
    
    # 计算粒子到目标的距离 (Pure Torch)
    distances_xz = torch.sqrt(
        (active_particles[:, 0] - target[0]) ** 2 +
        (active_particles[:, 2] - target[2]) ** 2
    )
    
    # 计算在目标区域内的粒子比例
    in_target = (distances_xz < target_radius).sum().item()
    reward = in_target / total_particles
    
    return float(reward)


def compute_target_particle_ratio(
    env: "RheoEnvBase",
    env_id: int = 0,
    region_radius: float = 0.07,
    region_height: float = 0.15,
    _cached_state: Optional[dict] = None,
) -> float:
    """计算目标区域内的粒子比例（用于课程学习成功判定）
    
    使用圆柱形区域（以目标杯子位置为中心），统计在区域内的粒子比例。
    与 target_region_reward 不同，这个函数返回的是绝对比例而非增量。
    
    成功判定标准：ratio >= success_particle_ratio（通常 0.90）
    
    Args:
        env: 环境实例
        env_id: 环境 ID（用于向量化环境）
        region_radius: 圆柱形区域的半径（XZ平面，与杯子内径匹配）
        region_height: 圆柱形区域的高度（Y方向，从目标底部向上）
        _cached_state: 预获取的状态缓存
        
    Returns:
        目标区域内粒子数 / 总粒子数，范围 [0, 1]
    """
    state = _cached_state if _cached_state is not None else env.taichi_env.simulator.get_rl_state(env_ids=env_id)
    state = _squeeze_single_env_state(state)
    if state.get('x') is None:
        return 0.0
    
    particles = state['x']  # torch.Tensor on CUDA
    used = state['used']    # torch.Tensor on CUDA
    
    # 只考虑活跃的粒子
    active_particles = particles[used > 0]
    total_particles = active_particles.shape[0]
    if total_particles == 0:
        return 0.0
    
    # 获取目标杯子的位置（per-env）并转为 torch tensor
    if hasattr(env, '_target_positions') and env_id in env._target_positions:
        target_pos = env._target_positions[env_id]
    elif len(env.taichi_env.statics) > 0:
        target_pos = env.taichi_env.statics.get_position(0, env_ids=env_id)
    else:
        target_pos = env.cfg.scene.statics[0].pos
    
    # 确保 target_pos 是正确设备上的 tensor
    if not isinstance(target_pos, torch.Tensor):
        target_pos = torch.tensor(target_pos, dtype=active_particles.dtype, device=active_particles.device)
    else:
        target_pos = target_pos.to(device=active_particles.device)
    
    # 计算在圆柱形区域内的粒子数量 (Pure Torch)
    # XZ 平面上的距离
    distances_xz = torch.sqrt(
        (active_particles[:, 0] - target_pos[0]) ** 2 +
        (active_particles[:, 2] - target_pos[2]) ** 2
    )
    
    # Y 方向：只要低于 y_top 就算在目标区域内
    y_top = target_pos[1] + region_height
    
    # 同时满足 XZ 在半径内，Y 低于上限
    in_region_xz = distances_xz < region_radius
    in_region_y = active_particles[:, 1] <= y_top
    in_region = in_region_xz & in_region_y
    
    particles_in_target = in_region.sum().item()
    ratio = float(particles_in_target) / float(total_particles)
    
    return ratio


def compute_target_particle_ratio_batch(
    env: "RheoEnvBase",
    env_ids: torch.Tensor,
    region_radius: float = 0.07,
    region_height: float = 0.15,
) -> torch.Tensor:
    """批量计算目标区域内的粒子比例（用于课程学习成功判定）
    
    Args:
        env: 环境实例
        env_ids: 环境 ID tensor
        region_radius: 圆柱形区域的半径
        region_height: 圆柱形区域的高度
        
    Returns:
        ratios: 每个环境的目标区域粒子比例 tensor, shape (len(env_ids),)
    """
    device = env.device
    n = len(env_ids)
    ratios = torch.zeros(n, device=device)
    
    if n == 0:
        return ratios
    
    # 批量获取粒子状态
    batch_state = env._cached_rl_state or env.taichi_env.simulator.get_rl_state(device=device)
    all_x = batch_state.get('x')  # (num_envs, n_particles, 3)
    all_used = batch_state.get('used')  # (num_envs, n_particles)
    
    if all_x is None or all_used is None:
        return ratios
    
    # 获取所有环境的目标位置
    target_positions = _get_all_target_positions(env, env.num_envs, device)  # (num_envs, 3)
    
    # 只处理指定的环境
    for i, env_id in enumerate(env_ids):
        idx = env_id.item() if isinstance(env_id, torch.Tensor) else int(env_id)
        
        particles = all_x[idx]  # (n_particles, 3)
        used = all_used[idx]    # (n_particles,)
        
        active_particles = particles[used > 0]
        total_particles = active_particles.shape[0]
        
        if total_particles == 0:
            ratios[i] = 0.0
            continue
        
        target_pos = target_positions[idx]  # (3,)
        
        # XZ 平面距离
        distances_xz = torch.sqrt(
            (active_particles[:, 0] - target_pos[0]) ** 2 +
            (active_particles[:, 2] - target_pos[2]) ** 2
        )
        
        # Y 方向阈值
        y_top = target_pos[1] + region_height
        
        # 在区域内的粒子
        in_region_xz = distances_xz < region_radius
        in_region_y = active_particles[:, 1] <= y_top
        in_region = in_region_xz & in_region_y
        
        particles_in_target = in_region.sum().float()
        ratios[i] = particles_in_target / float(total_particles)
    
    return ratios


def pour_progress(
    env: "RheoEnvBase",
    env_id: int = 0,
    initial_height: float = 0.55,
    _cached_state: Optional[dict] = None,
) -> float:
    """计算倾倒进度作为奖励
    
    奖励流体从高处流向低处的进度。
    
    Args:
        env: 环境实例
        env_id: 环境 ID
        initial_height: 初始流体高度
        _cached_state: 预获取的状态缓存
        
    Returns:
        奖励值
    """
    state = _cached_state if _cached_state is not None else env.taichi_env.simulator.get_rl_state(env_ids=env_id)
    state = _squeeze_single_env_state(state)
    if state.get('x') is None:
        return 0.0
    
    particles = state['x']  # torch.Tensor on CUDA
    used = state['used']    # torch.Tensor on CUDA
    
    active_particles = particles[used > 0]
    if active_particles.shape[0] == 0:
        return 0.0
    
    # 计算平均高度下降 (Pure Torch)
    current_avg_height = active_particles[:, 1].mean().item()
    progress = (initial_height - current_avg_height) / initial_height
    
    return float(max(0.0, progress))


def spillage_penalty(
    env: "RheoEnvBase",
    env_id: int = 0,
    floor_height: float = 0.05,
) -> float:
    """计算溢出惩罚
    
    惩罚流体溢出到地面。
    
    Args:
        env: 环境实例
        env_id: 环境 ID
        floor_height: 地面高度
        
    Returns:
        惩罚值（负数）
    """
    state = env.taichi_env.simulator.get_rl_state(env_ids=env_id)
    state = _squeeze_single_env_state(state)
    if 'x' not in state:
        return 0.0
    
    particles = state['x']  # torch.Tensor on CUDA
    used = state['used']    # torch.Tensor on CUDA
    
    active_particles = particles[used > 0]
    total_particles = active_particles.shape[0]
    if total_particles == 0:
        return 0.0
    
    # 计算地面以下的粒子比例 (Pure Torch)
    on_floor = (active_particles[:, 1] < floor_height).sum().item()
    penalty = -on_floor / total_particles
    
    return float(penalty)


def sinkhorn_reward(
    env: "RheoEnvBase",
    env_id: int = 0,
    target_particles: Optional[torch.Tensor] = None,
    blur: float = 0.05,
    target_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    clip_reward: float = 1.0,
) -> float:
    """计算 Sinkhorn Divergence 奖励（增量形式）
    
    使用熵正则化的 Wasserstein 距离变化量作为奖励。
    支持 per-env 计算。
    
    Args:
        env: 环境实例
        env_id: 环境 ID
        target_particles: 目标粒子分布 (N, 3) Tensor
        blur: 熵正则化参数
        target_offset: 目标分布偏移量（基础偏移）
        clip_reward: 奖励裁剪范围
        
    Returns:
        增量奖励值
    """
    # 延迟导入避免循环依赖
    from geomloss import SamplesLoss
    
    state = env.taichi_env.simulator.get_rl_state(env_ids=env_id)
    state = _squeeze_single_env_state(state)
    if 'x' not in state:
        return 0.0
    
    particles = state['x']  # torch.Tensor on CUDA
    used = state['used']    # torch.Tensor on CUDA
    
    active_particles = particles[used > 0]
    if active_particles.shape[0] == 0:
        return 0.0
    
    # 检查数据有效性 (Pure Torch)
    if torch.isnan(active_particles).any() or torch.isinf(active_particles).any():
        return 0.0
    
    device = active_particles.device
    current_particles = active_particles.float()
    
    # 获取目标粒子（支持 per-env 目标偏移）
    if target_particles is None:
        target_particles = env._get_target_particles_for_env(env_id)
        if target_particles is None:
            # 如果没有目标粒子，生成默认的球形分布
            target_pos = torch.tensor([0.5, 0.15, 0.5], device=device)
            n_target = current_particles.shape[0]
            theta = torch.rand(n_target, device=device) * 2 * math.pi
            phi = torch.acos(2 * torch.rand(n_target, device=device) - 1)
            r = 0.05 * torch.pow(torch.rand(n_target, device=device), 1.0/3.0)
            target_particles = torch.stack([
                target_pos[0] + r * torch.sin(phi) * torch.cos(theta),
                target_pos[1] + r * torch.sin(phi) * torch.sin(theta),
                target_pos[2] + r * torch.cos(phi),
            ], dim=1)
        else:
            target_particles = torch.from_numpy(target_particles).float().to(device)
    else:
        target_particles = target_particles.to(device)
    
    # 应用额外的目标偏移（如果指定）
    if target_offset != (0.0, 0.0, 0.0):
        offset_tensor = torch.tensor(target_offset, device=device, dtype=torch.float32)
        target_particles = target_particles + offset_tensor
    
    n_current = current_particles.shape[0]
    n_target = target_particles.shape[0]
    
    # 粒子数量匹配
    if n_current > n_target:
        step = n_current // n_target
        indices = torch.arange(0, n_current, step, device=device)[:n_target]
        current_particles = current_particles[indices]
    elif n_current < n_target:
        step = n_target // n_current
        indices = torch.arange(0, n_target, step, device=device)[:n_current]
        target_particles = target_particles[indices]
    
    # 优先使用 KeOps CUDA 后端（需设置 CUDA_HOME 环境变量）
    # 如果 KeOps 不可用则回退到 tensorized
    try:
        from pykeops import config as keops_config
        backend = "online" if keops_config.gpu_available else "tensorized"
    except ImportError:
        backend = "tensorized"
    
    try:
        criterion = SamplesLoss(loss="sinkhorn", p=2, blur=blur, backend=backend)
    except (TypeError, AttributeError):
        criterion = SamplesLoss(loss="sinkhorn", p=2, blur=blur)
    
    try:
        loss = criterion(
            current_particles.unsqueeze(0), 
            target_particles.unsqueeze(0)
        )
        current_loss = loss.item()
    except Exception as e:
        return 0.0
    
    if math.isnan(current_loss) or math.isinf(current_loss):
        return 0.0
    
    # Per-env 增量奖励计算
    if not hasattr(env, '_sinkhorn_last_loss_per_env'):
        env._sinkhorn_last_loss_per_env = {}
    
    last_loss = env._sinkhorn_last_loss_per_env.get(env_id, None)
    if last_loss is None:
        reward = 0.0
    else:
        reward = -(current_loss - last_loss)
        reward = max(-clip_reward, min(clip_reward, reward))
    
    env._sinkhorn_last_loss_per_env[env_id] = current_loss
    
    return float(reward)


def reset_sinkhorn_state(env: "RheoEnvBase"):
    """重置 Sinkhorn 奖励状态（在 env.reset() 时调用）"""
    env._sinkhorn_last_loss = None
    if hasattr(env, '_sinkhorn_last_loss_per_env'):
        env._sinkhorn_last_loss_per_env.clear()
    # 同时重置批量状态
    if hasattr(env, '_sinkhorn_last_loss_batch'):
        env._sinkhorn_last_loss_batch = None


def target_region_reward(
    env: "RheoEnvBase",
    env_id: int = 0,
    use_mesh_region: bool = False,
    region_radius: float = 0.05,
    region_height: float = 0.15,
    clip_reward: float = 1.0,
    debug: bool = False,
    _cached_state: Optional[dict] = None,
) -> float:
    """计算目标区域内粒子数量的增量奖励
    
    支持两种模式:
    1. use_mesh_region=True: 使用 RegionManager 的 mesh-based SDF 检测
    2. use_mesh_region=False: 使用圆柱形区域检测 (回退模式)
    
    奖励 = (当前粒子数 - 上次粒子数) / 总粒子数
    
    Args:
        env: 环境实例
        env_id: 环境 ID（用于向量化环境）
        use_mesh_region: 是否使用 mesh-based 区域检测
        region_radius: 圆柱形区域的半径（XZ平面，仅 use_mesh_region=False 时使用）
        region_height: 圆柱形区域的高度（Y方向，仅 use_mesh_region=False 时使用）
        clip_reward: 奖励裁剪范围
        debug: 是否打印调试信息
        _cached_state: 预获取的状态缓存
        
    Returns:
        增量奖励值（粒子数增加为正奖励）
    """
    state = _cached_state if _cached_state is not None else env.taichi_env.simulator.get_rl_state(env_ids=env_id)
    state = _squeeze_single_env_state(state)
    if state.get('x') is None:
        return 0.0
    
    particles = state['x']  # torch.Tensor on CUDA
    used = state['used']    # torch.Tensor on CUDA
    
    # 只考虑活跃的粒子
    active_particles = particles[used > 0]
    total_particles = active_particles.shape[0]
    if total_particles == 0:
        return 0.0
    
    # 计算当前粒子计数
    if use_mesh_region and hasattr(env, 'region_manager') and env.region_manager is not None:
        # Mesh-based SDF 检测
        current_count = env.region_manager.count_particles_inside_single(env_id, particles, used)
    else:
        # 圆柱形区域检测 (回退模式)
        # 获取目标杯子的位置（per-env）
        if hasattr(env, '_target_positions') and env_id in env._target_positions:
            target_pos = env._target_positions[env_id]
        elif len(env.taichi_env.statics) > 0:
            target_pos = env.taichi_env.statics.get_position(0, env_ids=env_id)
        else:
            target_pos = env.cfg.scene.statics[0].pos
        
        # 确保 target_pos 是正确设备上的 tensor
        if not isinstance(target_pos, torch.Tensor):
            target_pos = torch.tensor(target_pos, dtype=active_particles.dtype, device=active_particles.device)
        else:
            target_pos = target_pos.to(device=active_particles.device)
        
        # 计算在圆柱形区域内的粒子数量 (Pure Torch)
        # XZ 平面上的距离
        distances_xz = torch.sqrt(
            (active_particles[:, 0] - target_pos[0]) ** 2 +
            (active_particles[:, 2] - target_pos[2]) ** 2
        )
        
        # Y 方向：只要低于 y_top 就算进入目标（落入杯子后不会"出去"）
        y_top = target_pos[1] + region_height
        
        # 同时满足 XZ 在半径内，Y 低于上限
        in_region_xz = distances_xz < region_radius
        in_region_y = active_particles[:, 1] <= y_top
        in_region = in_region_xz & in_region_y
        
        current_count = in_region.sum().item()
    
    # Per-env 增量奖励计算
    if not hasattr(env, '_target_region_last_count_per_env'):
        env._target_region_last_count_per_env = {}
    
    last_count = env._target_region_last_count_per_env.get(env_id, None)
    if last_count is None:
        reward = 0.0
        delta_count = 0
    else:
        delta_count = current_count - last_count
        reward = float(delta_count) / float(total_particles)
        reward = max(-clip_reward, min(clip_reward, reward))  # torch-compatible clip
    
    env._target_region_last_count_per_env[env_id] = current_count
    
    # Debug output
    if debug and env_id == 0 and (current_count > 0 or reward != 0.0):
        mode = "mesh" if (use_mesh_region and hasattr(env, 'region_manager') and env.region_manager is not None) else "cylinder"
        print(f"[target_region] mode={mode}, "
              f"count={current_count}/{total_particles}, delta={delta_count}, reward={reward:.6f}")
    
    return float(reward)


def reset_target_region_state(env: "RheoEnvBase"):
    """重置目标区域奖励状态（在 env.reset() 时调用）"""
    if hasattr(env, '_target_region_last_count_per_env'):
        env._target_region_last_count_per_env.clear()
    # 重置批量缓存
    if hasattr(env, '_target_region_last_count_batch'):
        env._target_region_last_count_batch = None


# ============================================================================
# 批量奖励计算 (优化版本，减少 Python 循环)
# ============================================================================

class BatchSinkhornRewardCalculator:
    """
    批量 Sinkhorn 奖励计算器
    
    使用 geomloss 的 batch API，减少 Python 循环开销。
    """
    
    def __init__(
        self,
        num_envs: int,
        n_particles: int,
        blur: float = 0.05,
        clip_reward: float = 1.0,
        device: str = 'cuda',
    ):
        from geomloss import SamplesLoss
        
        self.num_envs = num_envs
        self.n_particles = n_particles
        self.blur = blur
        self.clip_reward = clip_reward
        self.device = device
        
        # 优先使用 KeOps CUDA 后端（快 2.4x）
        # 需要设置环境变量: export CUDA_HOME=$CONDA_PREFIX/targets/x86_64-linux
        try:
            from pykeops import config as keops_config
            backend = "online" if keops_config.gpu_available else "tensorized"
            if keops_config.gpu_available:
                print("[BatchSinkhornRewardCalculator] 使用 KeOps CUDA 后端 ✓")
            else:
                print("[BatchSinkhornRewardCalculator] KeOps CUDA 不可用，回退到 tensorized")
        except ImportError:
            backend = "tensorized"
            print("[BatchSinkhornRewardCalculator] pykeops 未安装，使用 tensorized 后端")
        
        # 创建 geomloss criterion (单例，避免重复创建)
        try:
            self.criterion = SamplesLoss(loss="sinkhorn", p=2, blur=blur, backend=backend)
        except (TypeError, AttributeError):
            self.criterion = SamplesLoss(loss="sinkhorn", p=2, blur=blur)
        
        # 缓存上一步的 loss
        self.last_loss: Optional[torch.Tensor] = None
        
        # 缓存目标粒子 (per-env)
        self.target_particles: Optional[torch.Tensor] = None  # (num_envs, n_particles, 3)
    
    def set_target_particles(self, targets: torch.Tensor):
        """设置目标粒子 (num_envs, n, 3) 或 (n, 3) 共享目标"""
        if targets.dim() == 2:
            # 共享目标，扩展为 batch
            self.target_particles = targets.unsqueeze(0).expand(self.num_envs, -1, -1).contiguous()
        else:
            self.target_particles = targets.contiguous()
        self.target_particles = self.target_particles.to(self.device, dtype=torch.float32)
    
    def reset(self, env_ids: Optional[torch.Tensor] = None):
        """重置指定环境的状态"""
        if env_ids is None:
            self.last_loss = None
        elif self.last_loss is not None:
            self.last_loss[env_ids] = float('nan')
    
    def compute(
        self,
        current_particles: torch.Tensor,  # (num_envs, n_particles, 3)
        target_particles: Optional[torch.Tensor] = None,  # 可选覆盖
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        批量计算 Sinkhorn 增量奖励
        
        Args:
            current_particles: 当前粒子位置 (num_envs, n, 3)
            target_particles: 可选的目标粒子覆盖
            
        Returns:
            rewards: 增量奖励 (num_envs,)
            losses: 当前 Sinkhorn loss (num_envs,)
        """
        B = current_particles.shape[0]
        
        # 获取目标
        if target_particles is not None:
            targets = target_particles.to(self.device, dtype=torch.float32)
            if targets.dim() == 2:
                targets = targets.unsqueeze(0).expand(B, -1, -1).contiguous()
        elif self.target_particles is not None:
            targets = self.target_particles[:B]
        else:
            raise ValueError("No target particles set")
        
        # 确保当前粒子在正确的设备上
        current = current_particles.to(self.device, dtype=torch.float32)
        
        # 粒子数匹配
        n_current = current.shape[1]
        n_target = targets.shape[1]
        
        if n_current != n_target:
            # 采样到相同数量
            n_min = min(n_current, n_target)
            if n_current > n_min:
                indices = torch.linspace(0, n_current-1, n_min, device=self.device).long()
                current = current[:, indices, :]
            if n_target > n_min:
                indices = torch.linspace(0, n_target-1, n_min, device=self.device).long()
                targets = targets[:, indices, :]
        
        # 使用 geomloss batch API 计算
        try:
            current_loss = self.criterion(current, targets)  # (B,)
        except Exception as e:
            # 回退到逐个计算
            current_loss = torch.zeros(B, device=self.device)
            for i in range(B):
                try:
                    loss = self.criterion(current[i:i+1], targets[i:i+1])
                    current_loss[i] = loss.item()
                except:
                    current_loss[i] = 0.0
        
        # 计算增量奖励
        if self.last_loss is None:
            rewards = torch.zeros(B, device=self.device)
        else:
            rewards = -(current_loss - self.last_loss[:B])
            # 处理 NaN (reset 后的环境)
            nan_mask = torch.isnan(self.last_loss[:B])
            rewards[nan_mask] = 0.0
            # 处理无效值
            rewards = torch.nan_to_num(rewards, nan=0.0, posinf=0.0, neginf=0.0)
            # 裁剪
            rewards = rewards.clamp(-self.clip_reward, self.clip_reward)
        
        # 更新缓存
        self.last_loss = current_loss.clone()
        
        return rewards, current_loss


def compute_rewards(
    env: "RheoEnvBase",
    reward_terms: dict,
) -> torch.Tensor:
    """
    批量计算所有环境的奖励 (使用 geomloss 官方 batch API + 批量状态获取)
    
    关键优化：
    1. 使用批量 get_state 一次获取所有环境状态
    2. 使用 geomloss KeOps CUDA 后端
    3. 避免 Python 循环，全部 GPU 并行
    
    Args:
        env: 环境实例
        reward_terms: 奖励项配置字典
        
    Returns:
        rewards: (num_envs, 1) 奖励张量
    """
    from rheo.macros import DTYPE_TC
    from geomloss import SamplesLoss
    
    num_envs = env.num_envs
    device = env.device
    rewards = torch.zeros((num_envs, 1), dtype=DTYPE_TC, device=device)
    
    # 记录每个奖励项（用于 TensorBoard 单独曲线）
    env._last_reward_terms_raw = {}
    env._last_reward_terms_weighted = {}
    
    # 🚀 批量获取所有环境的粒子数据 (单次 Taichi kernel 调用)
    batch_state = env._cached_rl_state or env.taichi_env.simulator.get_rl_state(device=device)
    
    # batch_state['x']: (num_envs, n_particles, 3) torch.Tensor
    # batch_state['used']: (num_envs, n_particles) torch.Tensor
    all_x = batch_state.get('x')  # (num_envs, n_particles, 3)
    all_used = batch_state.get('used')  # (num_envs, n_particles)
    
    # 对每个奖励项进行计算
    for name, term_cfg in reward_terms.items():
        weight = term_cfg.weight
        func = term_cfg.func
        params = term_cfg.params
        
        # Sinkhorn 奖励使用 geomloss 官方 batch API
        if func.__name__ == 'sinkhorn_reward':
            blur = params.get('blur', 0.05)
            clip_reward = params.get('clip_reward', 1.0)
            
            if all_x is not None and all_used is not None:
                # 获取活跃粒子数量 (per-env)
                active_counts = (all_used > 0).sum(dim=1)  # (num_envs,)
                max_active = active_counts.max().item()
                
                if max_active > 0:
                    # 使用缓存张量减少内存分配
                    # 检查是否需要重新分配（大小变化时）
                    cache_key = '_sinkhorn_batch_cache'
                    if not hasattr(env, cache_key):
                        env._sinkhorn_batch_cache = {
                            'size': 0,
                            'current': None,
                            'target': None,
                        }
                    
                    cache = env._sinkhorn_batch_cache
                    if cache['size'] < max_active or cache['current'] is None:
                        # 需要扩展缓存（只增不减，避免频繁重分配）
                        new_size = max(max_active, cache['size'])
                        cache['current'] = torch.zeros((num_envs, new_size, 3), dtype=torch.float32, device=device)
                        cache['target'] = torch.zeros((num_envs, new_size, 3), dtype=torch.float32, device=device)
                        cache['size'] = new_size
                    
                    # 清零并使用缓存的张量
                    batch_current = cache['current'][:, :max_active, :]
                    batch_target = cache['target'][:, :max_active, :]
                    batch_current.zero_()
                    batch_target.zero_()
                    
                    # 向量化提取活跃粒子：使用掩码直接填充
                    # 对每个环境，将活跃粒子紧凑排列到 batch_current
                    active_mask = all_used > 0  # (num_envs, n_particles)
                    
                    # 初始化目标粒子缓存
                    if not hasattr(env, '_target_particles_torch_cache'):
                        env._target_particles_torch_cache = {}
                    
                    for i in range(num_envs):
                        # 使用布尔索引提取活跃粒子
                        active_x = all_x[i, active_mask[i]]
                        n = min(len(active_x), max_active)
                        if n > 0:
                            batch_current[i, :n] = active_x[:n]
                        
                        # 目标粒子
                        target = env._get_target_particles_for_env(i)
                        if target is not None:
                            target_key = (i, len(target))
                            if target_key not in env._target_particles_torch_cache:
                                env._target_particles_torch_cache[target_key] = torch.from_numpy(target).to(device)
                            target_torch = env._target_particles_torch_cache[target_key]
                            n_t = min(len(target_torch), max_active)
                            batch_target[i, :n_t] = target_torch[:n_t]
                    
                    # 获取或创建 geomloss criterion (缓存避免重复创建)
                    if not hasattr(env, '_geomloss_criterion'):
                        try:
                            from pykeops import config as keops_config
                            backend = "online" if keops_config.gpu_available else "tensorized"
                        except ImportError:
                            backend = "tensorized"
                        env._geomloss_criterion = SamplesLoss(
                            loss="sinkhorn", p=2, blur=blur, backend=backend
                        )
                        env._geomloss_backend = backend

                    # 🚀 使用 geomloss 官方 batch API
                    try:
                        current_losses = env._geomloss_criterion(batch_current, batch_target)
                    except RuntimeError as error:
                        # pykeops 2.3 can report GPU availability while its
                        # NVRTC image is incompatible with newer GPUs (e.g.
                        # RTX 50-series). Retry once with GeomLoss' pure
                        # PyTorch tensorized backend instead of terminating
                        # the rollout on the first reward evaluation.
                        if (
                            getattr(env, '_geomloss_backend', None) == "online"
                            and _is_keops_runtime_error(error)
                        ):
                            if not getattr(env, '_geomloss_fallback_reported', False):
                                print(
                                    "[Sinkhorn] KeOps CUDA kernel failed to load; "
                                    "falling back to tensorized backend."
                                )
                                env._geomloss_fallback_reported = True
                            env._geomloss_criterion = SamplesLoss(
                                loss="sinkhorn", p=2, blur=blur, backend="tensorized"
                            )
                            env._geomloss_backend = "tensorized"
                            current_losses = env._geomloss_criterion(
                                batch_current, batch_target
                            )
                        else:
                            raise
                    
                    # 计算增量奖励
                    env._sinkhorn_last_loss_batch = compatible_tensor_state(
                        env._sinkhorn_last_loss_batch,
                        shape=current_losses.shape,
                        reference=current_losses,
                        dtype=current_losses.dtype,
                    )
                    
                    if env._sinkhorn_last_loss_batch is None:
                        batch_rewards = torch.zeros(num_envs, device=device)
                    else:
                        batch_rewards = -(current_losses - env._sinkhorn_last_loss_batch)
                        batch_rewards = torch.nan_to_num(batch_rewards, nan=0.0)
                        batch_rewards = batch_rewards.clamp(-clip_reward, clip_reward)
                    
                    # 使用 copy_ 而不是 clone 避免额外分配
                    if env._sinkhorn_last_loss_batch is None:
                        env._sinkhorn_last_loss_batch = current_losses.clone()
                    else:
                        env._sinkhorn_last_loss_batch.copy_(current_losses)
                    rewards[:, 0] += weight * batch_rewards
                    env._last_reward_terms_raw[name] = batch_rewards
                    env._last_reward_terms_weighted[name] = weight * batch_rewards
        
        elif func.__name__ == 'target_region_reward':
            # 🚀 批量计算 target_region_reward
            batch_rewards = _compute_target_region_reward(
                env, all_x, all_used, num_envs, device, **params
            )
            rewards[:, 0] += weight * batch_rewards
            env._last_reward_terms_raw[name] = batch_rewards
            env._last_reward_terms_weighted[name] = weight * batch_rewards
        
        elif func.__name__ == 'spillage_penalty_outside_target':
            # 🚀 批量计算 spillage_penalty
            batch_penalties = _compute_spillage_penalty(
                env, all_x, all_used, num_envs, device, **params
            )
            rewards[:, 0] += weight * batch_penalties
            env._last_reward_terms_raw[name] = batch_penalties
            env._last_reward_terms_weighted[name] = weight * batch_penalties
        
        elif func.__name__ == 'action_smoothness_penalty':
            # 🚀 批量计算带死区的动作变化惩罚
            batch_penalties = _compute_action_smoothness_penalty(
                env, num_envs, device, **params
            )
            rewards[:, 0] += weight * batch_penalties
            env._last_reward_terms_raw[name] = batch_penalties
            env._last_reward_terms_weighted[name] = weight * batch_penalties

        elif func.__name__ == 'action_amplitude_penalty':
            # 🚀 批量计算动作幅度惩罚
            batch_penalties = _compute_action_amplitude_penalty(
                env, num_envs, device, **params
            )
            rewards[:, 0] += weight * batch_penalties
            env._last_reward_terms_raw[name] = batch_penalties
            env._last_reward_terms_weighted[name] = weight * batch_penalties
        
        elif func.__name__ == 'time_penalty':
            # 🚀 批量计算 time_penalty (鼓励尽快完成任务)
            batch_penalties = _compute_time_penalty(
                env, num_envs, device, **params
            )
            rewards[:, 0] += weight * batch_penalties
            env._last_reward_terms_raw[name] = batch_penalties
            env._last_reward_terms_weighted[name] = weight * batch_penalties
        
        elif func.__name__ == 'completion_bonus':
            # 🚀 批量计算 completion_bonus (一次性完成奖励)
            batch_bonus = _compute_completion_bonus(
                env, all_x, all_used, num_envs, device, **params
            )
            rewards[:, 0] += weight * batch_bonus
            env._last_reward_terms_raw[name] = batch_bonus
            env._last_reward_terms_weighted[name] = weight * batch_bonus
    
    return rewards


def _compute_target_region_reward(
    env: "RheoEnvBase",
    all_x: torch.Tensor,  # (num_envs, n_particles, 3)
    all_used: torch.Tensor,  # (num_envs, n_particles)
    num_envs: int,
    device: str,
    use_mesh_region: bool = False,
    region_radius: float = 0.05,
    region_height: float = 0.15,
    clip_reward: float = 1.0,
    debug: bool = False,
) -> torch.Tensor:
    """批量计算 target_region_reward
    
    支持两种模式:
    1. use_mesh_region=True: 使用 RegionManager 的 mesh-based SDF 检测
    2. use_mesh_region=False: 使用圆柱形区域检测 (回退模式)
    
    Args:
        env: 环境实例
        all_x: 粒子位置 (num_envs, n_particles, 3)
        all_used: 粒子活跃掩码 (num_envs, n_particles)
        num_envs: 环境数量
        device: 设备
        use_mesh_region: 是否使用 mesh-based 区域检测
        region_radius: 圆柱形区域半径 (仅 use_mesh_region=False 时使用)
        region_height: 圆柱形区域高度 (仅 use_mesh_region=False 时使用)
        clip_reward: 奖励裁剪范围
        debug: 是否打印调试信息
        
    Returns:
        rewards: (num_envs,) 奖励张量
    """
    rewards = torch.zeros(num_envs, device=device)
    
    if all_x is None or all_used is None:
        return rewards
    
    # 活跃粒子掩码
    active_mask = all_used > 0  # (num_envs, n_particles)
    active_counts = active_mask.sum(dim=1).float()  # (num_envs,)
    
    # 计算当前粒子计数
    if use_mesh_region and hasattr(env, 'region_manager') and env.region_manager is not None:
        # Mesh-based SDF 检测
        current_counts = env.region_manager.count_particles_inside_batch(all_x, all_used)
    else:
        # 圆柱形区域检测 (回退模式)
        target_positions = _get_all_target_positions(env, num_envs, device)
        
        # 计算 XZ 平面距离
        dx = all_x[:, :, 0] - target_positions[:, 0:1]  # (num_envs, n_particles)
        dz = all_x[:, :, 2] - target_positions[:, 2:3]
        distances_xz = torch.sqrt(dx ** 2 + dz ** 2)
        
        # Y 方向阈值
        y_top = target_positions[:, 1:2] + region_height  # (num_envs, 1)
        
        # 在区域内的粒子
        in_region_xz = distances_xz < region_radius
        in_region_y = all_x[:, :, 1] <= y_top
        in_region = in_region_xz & in_region_y & active_mask
        
        current_counts = in_region.sum(dim=1).float()  # (num_envs,)
    
    # 初始化或获取上一步计数
    env._target_region_last_count_batch = compatible_tensor_state(
        env._target_region_last_count_batch,
        shape=current_counts.shape,
        reference=current_counts,
        dtype=current_counts.dtype,
    )
    
    if env._target_region_last_count_batch is None:
        # 第一次调用，不给奖励
        rewards.zero_()
    else:
        # 增量奖励
        delta = current_counts - env._target_region_last_count_batch
        # 避免除零，同时处理 NaN（reset 的环境）
        rewards = torch.where(
            (active_counts > 0) & (~torch.isnan(env._target_region_last_count_batch)),
            delta / active_counts,
            torch.zeros_like(delta)
        )
        rewards = torch.nan_to_num(rewards, nan=0.0)
        rewards = rewards.clamp(-clip_reward, clip_reward)
    
    # 更新缓存
    env._target_region_last_count_batch = current_counts.clone()
    
    if debug:
        mode = "mesh" if (use_mesh_region and hasattr(env, 'region_manager') and env.region_manager is not None) else "cylinder"
        print(f"[target_region_batch] mode={mode}, counts={current_counts[:4].tolist()}, rewards={rewards[:4].tolist()}")
    
    return rewards


def _compute_spillage_penalty(
    env: "RheoEnvBase",
    all_x: torch.Tensor,
    all_used: torch.Tensor,
    num_envs: int,
    device: str,
    region_radius: float = 0.07,
    region_height: float = 0.15,
    floor_height: float = 0.05,
    clip_penalty: float = 1.0,
    debug: bool = False,
) -> torch.Tensor:
    """批量计算 spillage_penalty_outside_target"""
    penalties = torch.zeros(num_envs, device=device)
    
    if all_x is None or all_used is None:
        return penalties
    
    # 获取所有环境的目标位置
    target_positions = _get_all_target_positions(env, num_envs, device)
    
    active_mask = all_used > 0
    active_counts = active_mask.sum(dim=1).float()
    
    # Y 方向阈值
    y_threshold = target_positions[:, 1:2] + region_height
    
    # XZ 距离
    dx = all_x[:, :, 0] - target_positions[:, 0:1]
    dz = all_x[:, :, 2] - target_positions[:, 2:3]
    distances_xz = torch.sqrt(dx ** 2 + dz ** 2)
    
    # 溢出条件：已落下但在目标区域外
    has_fallen = all_x[:, :, 1] < y_threshold
    outside_target = distances_xz > region_radius
    spillage_mask = has_fallen & outside_target & active_mask
    
    current_spillage_counts = spillage_mask.sum(dim=1).float()
    
    # 初始化或获取上一步计数
    env._spillage_last_count_batch = compatible_tensor_state(
        env._spillage_last_count_batch,
        shape=current_spillage_counts.shape,
        reference=current_spillage_counts,
        dtype=current_spillage_counts.dtype,
    )
    
    if env._spillage_last_count_batch is None:
        penalties.zero_()
    else:
        delta = current_spillage_counts - env._spillage_last_count_batch
        # 只惩罚新增溢出，处理 NaN（reset 的环境）
        delta = torch.nan_to_num(delta, nan=0.0)
        delta = torch.clamp(delta, min=0)
        penalties = torch.where(
            (active_counts > 0) & (~torch.isnan(env._spillage_last_count_batch)),
            -delta / active_counts,
            torch.zeros_like(delta)
        )
        penalties = torch.nan_to_num(penalties, nan=0.0)
        penalties = penalties.clamp(-clip_penalty, 0.0)
    
    env._spillage_last_count_batch = current_spillage_counts.clone()
    
    if debug:
        print(f"[spillage_batch] spillage={current_spillage_counts[:4].tolist()}, penalties={penalties[:4].tolist()}")
    
    return penalties


def _compute_action_smoothness_penalty(
    env: "RheoEnvBase",
    num_envs: int,
    device: str,
    epsilon: float = 0.05,
    debug: bool = False,
) -> torch.Tensor:
    """批量计算带死区的动作变化惩罚。"""
    penalties = torch.zeros(num_envs, device=device)
    
    if not hasattr(env, '_last_actions_tensor') or env._last_actions_tensor is None:
        return penalties
    
    current_actions = env._last_actions_tensor  # (num_envs, action_dim)
    action_dim = current_actions.shape[1]
    
    if action_dim == 0:
        return penalties
    
    # 初始化或获取上一步动作
    env._action_history_batch = compatible_tensor_state(
        env._action_history_batch,
        shape=current_actions.shape,
        reference=current_actions,
        dtype=current_actions.dtype,
    )
    
    if env._action_history_batch is None:
        penalties.zero_()
    else:
        delta = current_actions - env._action_history_batch
        delta_rms = torch.sqrt(torch.mean(delta ** 2, dim=1) + 1e-12)
        penalties = -torch.relu(delta_rms - epsilon) ** 2
    
    env._action_history_batch = current_actions.clone()
    
    if debug:
        print(f"[action_smooth_batch] penalties={penalties[:4].tolist()}")
    
    return penalties


def _compute_action_amplitude_penalty(
    env: "RheoEnvBase",
    num_envs: int,
    device: str,
    debug: bool = False,
) -> torch.Tensor:
    """批量计算缩放前归一化动作的幅度惩罚。"""
    penalties = torch.zeros(num_envs, device=device)

    if not hasattr(env, '_last_actions_tensor') or env._last_actions_tensor is None:
        return penalties

    current_actions = env._last_actions_tensor
    if current_actions.shape[1] == 0:
        return penalties

    penalties = -torch.mean(current_actions ** 2, dim=1)

    if debug:
        print(f"[action_amplitude] penalties={penalties[:4].tolist()}")

    return penalties


def _get_all_target_positions(env: "RheoEnvBase", num_envs: int, device: str) -> torch.Tensor:
    """获取所有环境的目标位置 (num_envs, 3)"""
    # 使用缓存避免重复计算
    if hasattr(env, '_target_positions_batch_cache'):
        return env._target_positions_batch_cache
    
    positions = torch.zeros((num_envs, 3), device=device)
    
    for env_id in range(num_envs):
        if hasattr(env, '_target_positions') and env_id in env._target_positions:
            pos = env._target_positions[env_id]
        elif len(env.taichi_env.statics) > 0:
            pos = env.taichi_env.statics.get_position(0, env_ids=env_id)
        else:
            pos = np.array(env.cfg.scene.statics[0].pos, dtype=np.float32)
        positions[env_id] = torch.from_numpy(np.asarray(pos, dtype=np.float32))
    
    # 不缓存，因为目标位置可能在 reset 时改变
    return positions


def reset_batch_sinkhorn_state(env: "RheoEnvBase", env_ids: Optional[torch.Tensor] = None):
    """重置批量 Sinkhorn 状态 (在 env.reset() 时调用)
    
    Args:
        env: 环境实例
        env_ids: 需要重置的环境 ID (None 表示重置全部)
    """
    if env_ids is None:
        # 重置全部
        if hasattr(env, '_sinkhorn_last_loss_batch'):
            env._sinkhorn_last_loss_batch = None
        if hasattr(env, '_sinkhorn_last_loss_per_env'):
            env._sinkhorn_last_loss_per_env = {}
        # 清理目标粒子 torch 缓存
        if hasattr(env, '_target_particles_torch_cache'):
            env._target_particles_torch_cache.clear()
    else:
        # 只重置指定环境
        if hasattr(env, '_sinkhorn_last_loss_batch') and env._sinkhorn_last_loss_batch is not None:
            env._sinkhorn_last_loss_batch[env_ids] = float('nan')
        if hasattr(env, '_sinkhorn_last_loss_per_env'):
            for idx in env_ids.tolist() if hasattr(env_ids, 'tolist') else [env_ids]:
                if idx in env._sinkhorn_last_loss_per_env:
                    del env._sinkhorn_last_loss_per_env[idx]
        # 清理特定环境的目标粒子缓存
        if hasattr(env, '_target_particles_torch_cache'):
            keys_to_del = [k for k in env._target_particles_torch_cache if k[0] in (env_ids.tolist() if hasattr(env_ids, 'tolist') else [env_ids])]
            for k in keys_to_del:
                del env._target_particles_torch_cache[k]


def spillage_penalty_outside_target(
    env: "RheoEnvBase",
    env_id: int = 0,
    region_radius: float = 0.07,
    region_height: float = 0.15,
    floor_height: float = 0.05,
    clip_penalty: float = 1.0,
    debug: bool = False,
    _cached_state: Optional[dict] = None,
) -> float:
    """计算溢出惩罚 - 惩罚落在目标杯子区域外的粒子
    
    核心思想：在低粘度液体（如水）情况下，倾倒过快会导致液体溅出目标杯子外。
    这个惩罚可以帮助智能体学会根据流体的动力学特性调整倾倒速度。
    
    检测逻辑：
    - 粒子高度低于 (target_y + region_height)（已经"落下"的粒子）
    - 但不在目标杯子的圆柱形区域内（XZ平面距离 > region_radius）
    - 这些粒子被认为是"洒出去"的
    
    惩罚计算（增量形式）：
    - 惩罚 = (当前溢出粒子数 - 上次溢出粒子数) / 总粒子数
    - 返回负值作为惩罚
    
    Args:
        env: 环境实例
        env_id: 环境 ID（用于向量化环境）
        region_radius: 目标圆柱形区域的半径（XZ平面，与杯子内径匹配）
        region_height: 目标区域高度（从目标杯子底部向上）
        floor_height: 地面高度（低于此高度视为已落地）
        clip_penalty: 惩罚裁剪范围
        debug: 是否打印调试信息
        _cached_state: 预获取的状态缓存
        
    Returns:
        惩罚值（负数或零，新增溢出粒子越多惩罚越大）
    """
    state = _cached_state if _cached_state is not None else env.taichi_env.simulator.get_rl_state(env_ids=env_id)
    state = _squeeze_single_env_state(state)
    if state.get('x') is None:
        return 0.0
    
    particles = state['x']  # torch.Tensor on CUDA
    used = state['used']    # torch.Tensor on CUDA
    
    # 只考虑活跃的粒子
    active_particles = particles[used > 0]
    total_particles = active_particles.shape[0]
    if total_particles == 0:
        return 0.0
    
    # 获取目标杯子的位置（per-env）
    if hasattr(env, '_target_positions') and env_id in env._target_positions:
        target_pos = env._target_positions[env_id]
    elif len(env.taichi_env.statics) > 0:
        target_pos = env.taichi_env.statics.get_position(0, env_ids=env_id)
    else:
        target_pos = env.cfg.scene.statics[0].pos
    
    # 确保 target_pos 是正确设备上的 tensor
    if not isinstance(target_pos, torch.Tensor):
        target_pos = torch.tensor(target_pos, dtype=active_particles.dtype, device=active_particles.device)
    else:
        target_pos = target_pos.to(device=active_particles.device)
    
    # 定义"已落下"的高度阈值
    y_threshold = target_pos[1] + region_height
    
    # XZ 平面上的距离（到目标杯子中心）(Pure Torch)
    distances_xz = torch.sqrt(
        (active_particles[:, 0] - target_pos[0]) ** 2 +
        (active_particles[:, 2] - target_pos[2]) ** 2
    )
    
    # 溢出条件：
    # 1. 粒子已经"落下"（y < y_threshold）
    # 2. 但不在目标杯子区域内（XZ距离 > region_radius）
    has_fallen = active_particles[:, 1] < y_threshold
    outside_target = distances_xz > region_radius
    spillage_mask = has_fallen & outside_target
    
    current_spillage_count = spillage_mask.sum().item()
    
    # Per-env 增量惩罚计算
    if not hasattr(env, '_spillage_last_count_per_env'):
        env._spillage_last_count_per_env = {}
    
    last_count = env._spillage_last_count_per_env.get(env_id, None)
    if last_count is None:
        penalty = 0.0
        delta_count = 0
    else:
        delta_count = current_spillage_count - last_count
        penalty = -max(0.0, float(delta_count)) / float(total_particles)
        penalty = max(-clip_penalty, min(0.0, penalty))  # torch-compatible clip
    
    env._spillage_last_count_per_env[env_id] = current_spillage_count
    
    # Debug output
    if debug and env_id == 0 and (current_spillage_count > 0 or penalty != 0.0):
        y_threshold_val = y_threshold.item() if isinstance(y_threshold, torch.Tensor) else y_threshold
        print(f"[spillage] target_pos={target_pos.tolist() if isinstance(target_pos, torch.Tensor) else target_pos}, y_threshold={y_threshold_val:.3f}, "
              f"radius={region_radius}, spillage={current_spillage_count}/{total_particles}, "
              f"delta={delta_count}, penalty={penalty:.6f}")
    
    return float(penalty)


def reset_spillage_state(env: "RheoEnvBase"):
    """重置溢出惩罚状态（在 env.reset() 时调用）"""
    if hasattr(env, '_spillage_last_count_per_env'):
        env._spillage_last_count_per_env.clear()
    # 重置批量缓存
    if hasattr(env, '_spillage_last_count_batch'):
        env._spillage_last_count_batch = None


def action_smoothness_penalty(
    env: "RheoEnvBase",
    env_id: int = 0,
    action: Optional[np.ndarray] = None,
    epsilon: float = 0.05,
    debug: bool = False,
    _cached_state: Optional[dict] = None,  # 保持与其他奖励函数签名一致
) -> float:
    """计算带死区的动作变化惩罚。
    
    动作是归一化速度指令，因此相邻动作差是决策步尺度上的加速度代理。
    小于 ``epsilon`` 的变化不惩罚，超过死区的变化按平方惩罚。
    
    Args:
        env: 环境实例
        env_id: 环境 ID（用于向量化环境）
        action: 当前动作（如果为 None，从环境获取）
        epsilon: 动作变化 RMS 的死区
        debug: 是否打印调试信息
        _cached_state: 预获取的状态缓存（此函数不使用，保持接口一致）
        
    Returns:
        惩罚值（负数或零，动作变化越大惩罚越大）
    """
    # 获取当前动作
    if action is None:
        # 从环境获取最近执行的动作 (张量)
        if hasattr(env, '_last_actions_tensor'):
            action = env._last_actions_tensor[env_id].cpu().numpy()
        else:
            return 0.0  # 没有动作记录，不惩罚
    
    if action is None:
        return 0.0
    
    action = np.asarray(action, dtype=np.float32).flatten()
    action_dim = len(action)
    
    if action_dim == 0:
        return 0.0
    
    # Per-env 动作历史
    if not hasattr(env, '_action_history_per_env'):
        env._action_history_per_env = {}
    
    last_action = env._action_history_per_env.get(env_id, None)
    
    if last_action is None:
        # 第一次调用，保存动作但不惩罚
        penalty = 0.0
    else:
        # 计算动作变化量；RMS 与批量路径保持一致。
        delta = action - last_action
        delta_rms = float(np.sqrt(np.mean(delta ** 2) + 1e-12))
        penalty = -max(0.0, delta_rms - epsilon) ** 2
    
    # 保存当前动作用于下次比较
    env._action_history_per_env[env_id] = action.copy()
    
    # Debug output
    if debug and env_id == 0:
        if last_action is not None:
            delta_norm = np.linalg.norm(action - last_action)
            print(f"[action_smooth] action={action[:3]}..., delta_norm={delta_norm:.4f}, penalty={penalty:.6f}")
    
    return float(penalty)


def action_amplitude_penalty(
    env: "RheoEnvBase",
    env_id: int = 0,
    action: Optional[np.ndarray] = None,
    debug: bool = False,
    _cached_state: Optional[dict] = None,  # 保持与其他奖励函数签名一致
) -> float:
    """惩罚缩放前归一化动作的幅度，抑制不必要的持续运动。"""
    if action is None:
        if hasattr(env, '_last_actions_tensor'):
            action = env._last_actions_tensor[env_id].detach().cpu().numpy()
        else:
            return 0.0

    action = np.asarray(action, dtype=np.float32).flatten()
    if action.size == 0:
        return 0.0

    penalty = -float(np.mean(action ** 2))

    if debug and env_id == 0:
        print(f"[action_amplitude] penalty={penalty:.6f}")

    return penalty


def reset_action_smoothness_state(env: "RheoEnvBase"):
    """重置动作平滑惩罚状态（在 env.reset() 时调用）"""
    if hasattr(env, '_action_history_per_env'):
        env._action_history_per_env.clear()
    # 重置批量缓存
    if hasattr(env, '_action_history_batch'):
        env._action_history_batch = None


def time_penalty(
    env: "RheoEnvBase",
    env_id: int = 0,
    penalty_per_step: float = -0.001,
    debug: bool = False,
) -> float:
    """时间惩罚奖励 (Time Penalty)
    
    鼓励智能体尽快完成任务。每一步给予固定的负奖励（惩罚），
    累积的时间惩罚会驱动智能体学习更高效的策略。
    
    Args:
        env: 环境实例
        env_id: 环境 ID
        penalty_per_step: 每步的惩罚值（负数），默认 -0.001
        debug: 是否输出调试信息
        
    Returns:
        时间惩罚值（负数）
    """
    if debug and env_id == 0:
        step = env._env_step_counters[env_id].item() if hasattr(env, '_env_step_counters') else 0
        print(f"[time_penalty] step={step}, penalty={penalty_per_step:.6f}")
    
    return float(penalty_per_step)


def _compute_time_penalty(
    env: "RheoEnvBase",
    num_envs: int,
    device: str,
    penalty_per_step: float = -0.001,
    debug: bool = False,
) -> torch.Tensor:
    """批量计算时间惩罚
    
    Args:
        env: 环境实例
        num_envs: 环境数量
        device: 设备
        penalty_per_step: 每步的惩罚值（负数）
        debug: 是否输出调试信息
        
    Returns:
        (num_envs,) 每个环境的时间惩罚
    """
    # 时间惩罚是常数，对所有环境一样
    penalties = torch.full((num_envs,), penalty_per_step, device=device, dtype=torch.float32)
    
    if debug:
        step = env._env_step_counters[0].item() if hasattr(env, '_env_step_counters') else 0
        print(f"[time_penalty_batch] step={step}, penalty={penalty_per_step:.6f}")
    
    return penalties


def completion_bonus(
    env: "RheoEnvBase",
    env_id: int = 0,
    threshold: float = 0.9,
    max_steps: int = 50,
    debug: bool = False,
) -> float:
    """完成奖励 (Completion Bonus)
    
    当粒子收集率超过阈值时，给予一次性奖励。
    奖励值 = max_steps - current_step，鼓励尽早完成任务。
    每个 episode 只能获得一次这个奖励。
    
    Args:
        env: 环境实例
        env_id: 环境 ID
        threshold: 收集率阈值（0-1），超过该值触发奖励
        max_steps: 最大步数（用于计算剩余步数奖励）
        debug: 是否输出调试信息
        
    Returns:
        完成奖励值（首次达到阈值时为 max_steps - current_step，否则为 0）
    """
    # 初始化已领取奖励的状态追踪
    if not hasattr(env, '_completion_bonus_given'):
        env._completion_bonus_given = {}
    
    # 如果已经领取过奖励，返回 0
    if env._completion_bonus_given.get(env_id, False):
        return 0.0
    
    # 计算当前收集率
    ratio = compute_target_particle_ratio(env, env_id=env_id)
    
    # 检查是否达到阈值
    if ratio >= threshold:
        env._completion_bonus_given[env_id] = True
        # 计算奖励: max_steps - current_step
        current_step = env._env_step_counters[env_id].item() if hasattr(env, '_env_step_counters') else 0
        bonus = max(0.0, float(max_steps - current_step))
        if debug:
            print(f"[completion_bonus] env={env_id}, ratio={ratio:.4f} >= {threshold}, "
                  f"step={current_step}, bonus={bonus:.2f}")
        return bonus
    
    if debug and env_id == 0:
        print(f"[completion_bonus] env={env_id}, ratio={ratio:.4f} < {threshold}, no bonus")
    
    return 0.0


def reset_completion_bonus_state(env: "RheoEnvBase", env_ids: list = None):
    """重置完成奖励状态（在 env.reset() 时调用）
    
    Args:
        env: 环境实例
        env_ids: 要重置的环境 ID 列表，None 表示重置所有
    """
    if not hasattr(env, '_completion_bonus_given'):
        env._completion_bonus_given = {}
        return
    
    if env_ids is None:
        env._completion_bonus_given.clear()
    else:
        for env_id in env_ids:
            env._completion_bonus_given[env_id] = False
    
    # 重置批量缓存
    if hasattr(env, '_completion_bonus_given_batch'):
        if env_ids is None:
            env._completion_bonus_given_batch = None
        elif env._completion_bonus_given_batch is not None:
            env._completion_bonus_given_batch[env_ids] = False


def _compute_completion_bonus(
    env: "RheoEnvBase",
    all_x: torch.Tensor,  # (num_envs, n_particles, 3)
    all_used: torch.Tensor,  # (num_envs, n_particles)
    num_envs: int,
    device: str,
    threshold: float = 0.9,
    max_steps: int = 50,
    debug: bool = False,
) -> torch.Tensor:
    """批量计算完成奖励
    
    当粒子收集率超过阈值时，给予一次性奖励。
    奖励值 = max_steps - current_step，鼓励尽早完成任务。
    每个环境每个 episode 只能获得一次。
    
    Args:
        env: 环境实例
        all_x: 所有环境的粒子位置 (num_envs, n_particles, 3)
        all_used: 所有环境的粒子使用状态 (num_envs, n_particles)
        num_envs: 环境数量
        device: 设备
        threshold: 收集率阈值
        max_steps: 最大步数（用于计算剩余步数奖励）
        debug: 是否输出调试信息
        
    Returns:
        (num_envs,) 每个环境的完成奖励
    """
    # 初始化批量追踪张量
    env._completion_bonus_given_batch = ensure_tensor_state(
        env._completion_bonus_given_batch,
        shape=(num_envs,),
        reference=all_x,
        dtype=torch.bool,
    )
    
    # 计算每个环境的收集率
    ratios = torch.zeros(num_envs, device=device, dtype=torch.float32)
    
    if all_x is not None and all_used is not None:
        # 计算每个环境的活跃粒子数
        active_mask = all_used > 0  # (num_envs, n_particles)
        total_active = active_mask.sum(dim=1).float()  # (num_envs,)
        
        # 使用 RegionManager 批量计算区域内粒子数
        if hasattr(env, 'region_manager') and env.region_manager is not None:
            # 使用 count_particles_inside_batch 方法
            in_region_counts = env.region_manager.count_particles_inside_batch(all_x, all_used)
            
            # 计算收集率
            valid_mask = total_active > 0
            ratios[valid_mask] = in_region_counts[valid_mask] / total_active[valid_mask]
    
    # 检查哪些环境首次达到阈值
    reached_threshold = ratios >= threshold
    first_time = reached_threshold & (~env._completion_bonus_given_batch)
    
    # 标记已领取奖励
    env._completion_bonus_given_batch = env._completion_bonus_given_batch | reached_threshold
    
    # 计算奖励: bonus = max_steps - current_step
    rewards = torch.zeros(num_envs, device=device, dtype=torch.float32)
    if first_time.any():
        # 获取当前步数 (每个环境独立)
        current_steps = env._env_step_counters.float()  # (num_envs,)
        # 计算剩余步数奖励
        remaining_steps = max_steps - current_steps
        rewards[first_time] = remaining_steps[first_time].clamp(min=0.0)
    
    if debug and first_time.any():
        for i in first_time.nonzero(as_tuple=True)[0]:
            step = env._env_step_counters[i].item()
            bonus = max_steps - step
            print(f"[completion_bonus_batch] env={i.item()}, ratio={ratios[i].item():.4f}, "
                  f"step={step}, bonus={bonus}")
    
    return rewards


def compute_reward(env: "RheoEnvBase", env_id: int = 0) -> float:
    """计算总奖励
    
    组合所有奖励分量。
    
    Args:
        env: 环境实例
        env_id: 环境 ID
        
    Returns:
        总奖励值
    """
    reward = 0.0
    
    # 目标区域奖励 (权重 1.0)
    reward += 1.0 * particles_in_target(env, env_id=env_id)
    
    # 倾倒进度奖励 (权重 0.5)
    reward += 0.5 * pour_progress(env, env_id=env_id)
    
    # 溢出惩罚 (权重 0.5)
    reward += 0.5 * spillage_penalty(env, env_id=env_id)
    
    return reward
from rheo.tensor_state import compatible_tensor_state, ensure_tensor_state
