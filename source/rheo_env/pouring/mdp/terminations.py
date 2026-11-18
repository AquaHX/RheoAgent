# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Pouring 环境终止条件 (批处理版本)"""

import torch
from typing import TYPE_CHECKING, Tuple

from rheo.tensor_state import ensure_tensor_state

if TYPE_CHECKING:
    from rheo.env_base import RheoEnvBase


def time_out(
    env: "RheoEnvBase",
    all_x: torch.Tensor = None,
    all_used: torch.Tensor = None,
) -> torch.Tensor:
    """超时终止检查 (批处理)
    
    Args:
        env: 环境实例
        all_x: (num_envs, n_particles, 3) 粒子位置 (未使用)
        all_used: (num_envs, n_particles) 粒子使用标志 (未使用)
        
    Returns:
        (num_envs,) 布尔张量
    """
    effective_length = getattr(env, '_effective_episode_length', env.cfg.max_episode_length)
    max_steps = effective_length // env.decimation
    
    # _env_step_counters 已是张量 (num_envs,)
    return env._env_step_counters >= max_steps


def pour_over(
    env: "RheoEnvBase",
    all_x: torch.Tensor,
    all_used: torch.Tensor,
    particle_ratio: float = 0.95,
    delay_step: int = 100,
    region_height: float = 0.066, #0.15
) -> torch.Tensor:
    """倾倒完成终止条件 (批处理)
    
    当指定比例的粒子高度低于目标区域顶部时，延迟若干步后终止。
    
    Args:
        env: 环境实例
        all_x: (num_envs, n_particles, 3) 粒子位置张量
        all_used: (num_envs, n_particles) 粒子使用标志张量
        particle_ratio: 需要满足条件的粒子比例
        delay_step: 满足条件后延迟的物理步数
        region_height: 目标区域高度
        
    Returns:
        (num_envs,) 布尔张量
    """
    num_envs = env.num_envs
    device = env.device
    result = torch.zeros(num_envs, dtype=torch.bool, device=device)
    
    if all_x is None or all_used is None:
        return result
    
    if len(env.taichi_env.statics) > 0:
        target_positions = env.taichi_env.statics.get_position(0, env_ids=None)
        target_y = torch.as_tensor(target_positions[:, 1], dtype=all_x.dtype, device=device)
    elif hasattr(env, '_target_positions'):
        target_y = torch.empty(num_envs, dtype=all_x.dtype, device=device)
        default_y = getattr(env.cfg.scene, 'target_pos_range_y', env.cfg.scene.statics[0].pos[1])
        for env_id in range(num_envs):
            pos = env._target_positions.get(env_id, None)
            target_y[env_id] = float(pos[1]) if pos is not None else float(default_y)
    else:
        scene_cfg = getattr(env.cfg, 'scene', None)
        target_y_value = (
            getattr(scene_cfg, 'target_pos_range_y', scene_cfg.statics[0].pos[1])
            if scene_cfg is not None
            else 0.2
        )
        target_y = torch.full((num_envs,), float(target_y_value), dtype=all_x.dtype, device=device)
    height_threshold = target_y.unsqueeze(1) + region_height
    decimation = getattr(env, 'decimation', 1)
    
    # 初始化计数器张量。play/eval 路径会预置该属性为 None。
    env._pour_over_counters_tensor = ensure_tensor_state(
        env._pour_over_counters_tensor,
        shape=(num_envs,),
        reference=all_x,
        dtype=torch.long,
    )
    
    # 向量化计算
    active_mask = all_used > 0
    active_counts = active_mask.sum(dim=1).float()
    particle_heights = all_x[:, :, 1]
    below_threshold_mask = (particle_heights < height_threshold) & active_mask
    below_counts = below_threshold_mask.sum(dim=1).float()
    
    ratio_below = torch.where(active_counts > 0, below_counts / active_counts, torch.zeros_like(active_counts))
    ratio_satisfied = ratio_below >= particle_ratio

    env._pour_over_counters_tensor = torch.where(
        ratio_satisfied,
        env._pour_over_counters_tensor + decimation,
        torch.zeros_like(env._pour_over_counters_tensor)
    )
    
    return env._pour_over_counters_tensor >= delay_step


def compute_terminations(
    env: "RheoEnvBase",
    termination_terms: dict,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """批量计算所有环境的终止条件
    
    Args:
        env: 环境实例
        termination_terms: 终止条件配置字典
        
    Returns:
        terminated: (num_envs, 1) 是否因条件终止
        truncated: (num_envs, 1) 是否因超时截断
    """
    num_envs = env.num_envs
    device = env.device
    
    terminated = torch.zeros(num_envs, dtype=torch.bool, device=device)
    truncated = torch.zeros(num_envs, dtype=torch.bool, device=device)
    
    batch_state = env._cached_rl_state or env.taichi_env.simulator.get_rl_state(device=device)
    all_x = batch_state.get('x')
    all_used = batch_state.get('used')
    
    batch_funcs = {'time_out': time_out, 'pour_over': pour_over}
    
    for name, term_cfg in termination_terms.items():
        func_name = term_cfg.func.__name__
        if func_name in batch_funcs:
            term_result = batch_funcs[func_name](env, all_x, all_used, **term_cfg.params)
            if term_cfg.time_out:
                truncated = truncated | term_result
            else:
                terminated = terminated | term_result
    
    return terminated.unsqueeze(1), truncated.unsqueeze(1)
