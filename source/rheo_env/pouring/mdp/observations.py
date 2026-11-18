# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Pouring 环境观测函数

定义流体倾倒任务的观测函数。
"""

import numpy as np
import torch
from typing import TYPE_CHECKING, Tuple, Optional, List

if TYPE_CHECKING:
    from rheo.env_base import RheoEnvBase


def _get_particle_sample_indices(
    used: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """获取统一的粒子采样索引
    
    确保 position 和 velocity 采样相同的粒子。
    
    Args:
        used: 粒子激活状态数组
        n_samples: 采样粒子数量
        
    Returns:
        采样索引数组
    """
    # 获取活跃粒子索引
    active_indices = np.where(used > 0)[0]
    
    if len(active_indices) == 0:
        return np.array([], dtype=np.int64)
    
    # 均匀采样
    step_size = max(1, len(active_indices) // n_samples)
    sampled_indices = active_indices[::step_size][:n_samples]
    
    return sampled_indices


def particle_positions_sampled(
    env: "RheoEnvBase",
    n_samples: int = 200,
    env_id: int = 0,
) -> np.ndarray:
    """采样粒子位置作为观测
    
    Args:
        env: 环境实例
        n_samples: 采样粒子数量
        env_id: 环境 ID
        
    Returns:
        采样的粒子位置，shape (n_samples * 3,)
    """
    state = env.taichi_env.simulator.get_rl_state(env_ids=env_id)
    
    if 'x' not in state:
        return np.zeros(n_samples * 3, dtype=np.float32)
    
    # Squeeze batch dimension: (1, n_particles, 3) -> (n_particles, 3)
    positions = state['x'][0] if state['x'].ndim == 3 else state['x']
    used = state['used'][0] if state['used'].ndim == 2 else state['used']
    
    # 获取采样索引
    sample_indices = _get_particle_sample_indices(used, n_samples)
    
    if len(sample_indices) == 0:
        return np.zeros(n_samples * 3, dtype=np.float32)
    
    # 采样
    sampled = positions[sample_indices]
    
    # 如果采样不足，用零填充
    if len(sampled) < n_samples:
        padding = np.zeros((n_samples - len(sampled), 3), dtype=np.float32)
        sampled = np.vstack([sampled, padding])
    
    return sampled.flatten().astype(np.float32)


def particle_velocities_sampled(
    env: "RheoEnvBase",
    n_samples: int = 200,
    env_id: int = 0,
) -> np.ndarray:
    """采样粒子速度作为观测
    
    注意: 采样索引与 particle_positions_sampled 保持一致。
    
    Args:
        env: 环境实例
        n_samples: 采样粒子数量
        env_id: 环境 ID
        
    Returns:
        采样的粒子速度，shape (n_samples * 3,)
    """
    state = env.taichi_env.simulator.get_rl_state(env_ids=env_id)
    
    if 'v' not in state:
        return np.zeros(n_samples * 3, dtype=np.float32)
    
    # Squeeze batch dimension: (1, n_particles, 3) -> (n_particles, 3)
    velocities = state['v'][0] if state['v'].ndim == 3 else state['v']
    used = state['used'][0] if state['used'].ndim == 2 else state['used']
    
    # 使用相同的采样索引
    sample_indices = _get_particle_sample_indices(used, n_samples)
    
    if len(sample_indices) == 0:
        return np.zeros(n_samples * 3, dtype=np.float32)
    
    sampled = velocities[sample_indices]
    
    if len(sampled) < n_samples:
        padding = np.zeros((n_samples - len(sampled), 3), dtype=np.float32)
        sampled = np.vstack([sampled, padding])
    
    return sampled.flatten().astype(np.float32)


def grid_sensor_2d(
    env: "RheoEnvBase",
    grid_size: Tuple[int, int] = (50, 50),
    cell_size: float = 0.02,
    visualize: bool = False,
    tags: Optional[list] = None,
    min_distance: float = 0.0,
    env_id: int = 0,
) -> torch.Tensor:
    """获取 2D 网格传感器观测
    
    返回以 Agent 为中心的俯视图观测，通道数由 tags 参数决定。
    
    Args:
        env: 环境实例
        grid_size: 网格大小 (M, N)，默认 (50, 50)
        cell_size: 单元格大小（米），默认 0.02m，感知范围 = grid_size * cell_size
        visualize: 是否使用 OpenCV 可视化
        tags: 要观测的对象列表，可选值: "fluid", "target"
            - ["fluid"]: 只输出液体通道 (1, M, N)
            - ["target"]: 只输出目标通道 (1, M, N)  
            - ["fluid", "target"]: 输出两个通道 (2, M, N)，默认值
        min_distance: 最近观测距离（米），距离 agent 欧式距离小于此值的液体粒子将被忽略
        env_id: 环境 ID
        
    Returns:
        观测 Tensor，shape (M * N * num_channels,)，flatten 后的网格
        num_channels = len(tags)
    """
    if tags is None:
        tags = ["fluid", "target"]
    # 获取状态
    state = env.taichi_env.simulator.get_rl_state(env_ids=env_id)
    
    # 获取 agent 位置 - agent state shape is (1, 7) for single env
    if 'agent' in state and state['agent'] is not None:
        agent_state_tensor = state['agent']
        if isinstance(agent_state_tensor, torch.Tensor):
            agent_state_np = agent_state_tensor.cpu().numpy()
        else:
            agent_state_np = agent_state_tensor
        # Squeeze batch dim if present
        if agent_state_np.ndim == 2:
            agent_state_np = agent_state_np[0]
        agent_pos = agent_state_np[:3]
    else:
        agent_pos = np.array([0.5, 0.5, 0.5])
    
    # 获取粒子数据 - squeeze batch dimension
    if 'x' in state:
        particles_x = state['x'][0] if state['x'].ndim == 3 else state['x']
        particles_used = state['used'][0] if state['used'].ndim == 2 else state['used']
    else:
        particles_x = np.zeros((0, 3), dtype=np.float32)
        particles_used = np.zeros((0,), dtype=np.int32)
    
    # 获取目标粒子
    target_particles = None
    if hasattr(env, 'target_particles') and env.target_particles is not None:
        target_particles = env.target_particles.cpu().numpy()
    
    # 使用 grid sensor 获取观测
    if hasattr(env, 'grid_sensor') and env.grid_sensor is not None:
        # 扩展为 batch 格式 (1, ...)
        particles_x_t = torch.from_numpy(particles_x).unsqueeze(0).to(env.device)
        particles_used_t = torch.from_numpy(particles_used).unsqueeze(0).to(env.device)
        agent_pos_t = torch.from_numpy(agent_pos).unsqueeze(0).to(env.device)
        target_particles_t = None
        if target_particles is not None:
            target_particles_t = torch.from_numpy(target_particles).unsqueeze(0).to(env.device)
        
        obs_grid = env.grid_sensor.get_obs(
            particles_x=particles_x_t,
            particles_used=particles_used_t,
            agent_pos=agent_pos_t,
            target_particles=target_particles_t,
        )
        
        # 可视化
        if visualize:
            env.grid_sensor.visualize(env_id=0, window_name="GridSensor", scale=10)
        
        # (1, num_channels, M, N) -> (num_channels, M, N) -> flatten
        return obs_grid[0].flatten()
    else:
        # 如果没有 grid sensor，返回零向量
        M, N = grid_size
        num_channels = len(tags)
        return torch.zeros(M * N * num_channels, dtype=torch.float32, device=env.device)


def agent_state(
    env: "RheoEnvBase",
    env_id: int = 0,
) -> np.ndarray:
    """获取 agent 状态作为观测

    Args:
        env: 环境实例
        env_id: 环境 ID

    Returns:
        Agent 状态，包含位置、旋转、线速度、角速度:
        [pos(3), quat(4), v(3), w(3)] 共 13 维
    """
    if not hasattr(env, "agent") or env.agent is None or len(env.agent.effectors) == 0:
        return np.zeros(13, dtype=np.float32)

    effector = env.agent.effectors[0]
    ckpt = effector.get_ckpt(env_ids=env_id, device="cpu")

    pos = ckpt["pos"][0] if ckpt["pos"].ndim == 2 else ckpt["pos"]
    quat = ckpt["quat"][0] if ckpt["quat"].ndim == 2 else ckpt["quat"]
    vel = ckpt["v"][0] if ckpt["v"].ndim == 2 else ckpt["v"]
    ang_vel = ckpt["w"][0] if ckpt["w"].ndim == 2 else ckpt["w"]

    obs = torch.cat([pos, quat, vel, ang_vel], dim=0)
    return obs.cpu().numpy().astype(np.float32)


def physics_params(
    env: "RheoEnvBase",
    env_id: int = 0,
) -> np.ndarray:
    """获取物理参数作为观测 (HB 模型 4 参数 + legacy wall channel)
    
    返回 5 维向量:
        - rho: 密度 (kg/m³), 典型范围 [800, 1500]
        - mu: 动力粘度 (Pa·s), 典型范围 [0.001, 1000] (对数分布)
        - yield_stress: 屈服应力 (Pa), 典型范围 [0, 50]
        - flow_index: 流动指数 (无量纲), 典型范围 [0.3, 1.5]
        - slip_length: 杯壁 Navier 滑移长度 lambda (m)
    
    Args:
        env: 环境实例
        env_id: 环境 ID
        
    Returns:
        物理参数向量，shape (5,)
    """
    # 获取流体物理参数
    props = env.get_physical_props(env_id)
    rho = props.get('rho', 1000.0)
    mu = props.get('mu', 0.001)
    yield_stress = props.get('yield_stress', 0.0)
    flow_index = props.get('flow_index', 1.0)
    
    wall_values = np.asarray(env._read_friction_values(), dtype=np.float32)
    wall_parameter = float(wall_values[env_id])

    return np.array([rho, mu, yield_stress, flow_index, wall_parameter], dtype=np.float32)


def get_observation(
    env: "RheoEnvBase",
    env_id: int = 0,
    n_particle_samples: int = 200,
) -> np.ndarray:
    """获取完整观测
    
    Args:
        env: 环境实例
        env_id: 环境 ID
        n_particle_samples: 粒子采样数量
        
    Returns:
        观测向量
    """
    obs_parts = []
    
    # 粒子位置
    obs_parts.append(particle_positions_sampled(env, n_particle_samples, env_id))
    
    # 粒子速度
    obs_parts.append(particle_velocities_sampled(env, n_particle_samples, env_id))
    
    # Agent 状态
    obs_parts.append(agent_state(env, env_id))
    
    return np.concatenate(obs_parts)
