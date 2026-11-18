# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Pouring 环境的 MDP 组件

包含:
- rewards: 奖励函数
- observations: 观测函数
- terminations: 终止条件
- curriculum: 课程学习管理器

使用方式:
    from rheo_env.pouring import mdp
    
    # 在配置中引用函数
    reward_term = RewTermCfg(func=mdp.particles_in_target, weight=1.0)
"""

from .rewards import (
    particles_in_target,
    compute_target_particle_ratio,
    pour_progress,
    spillage_penalty,
    spillage_penalty_outside_target,
    reset_spillage_state,
    sinkhorn_reward,
    target_region_reward,
    reset_target_region_state,
    action_amplitude_penalty,
    action_smoothness_penalty,
    reset_action_smoothness_state,
    time_penalty,
    completion_bonus,
    reset_completion_bonus_state,
    compute_reward,
)

from .observations import (
    particle_positions_sampled,
    particle_velocities_sampled,
    grid_sensor_2d,
    agent_state,
    physics_params,
    get_observation,
)

from .terminations import (
    time_out,
    pour_over,
    compute_terminations,
)

from .region_manager import (
    RegionManager,
)

__all__ = [
    # Rewards
    "particles_in_target",
    "compute_target_particle_ratio",
    "pour_progress",
    "spillage_penalty",
    "spillage_penalty_outside_target",
    "reset_spillage_state",
    "sinkhorn_reward",
    "target_region_reward",
    "reset_target_region_state",
    "action_amplitude_penalty",
    "action_smoothness_penalty",
    "reset_action_smoothness_state",
    "time_penalty",
    "completion_bonus",
    "reset_completion_bonus_state",
    "compute_reward",
    # Observations
    "particle_positions_sampled",
    "particle_velocities_sampled",
    "grid_sensor_2d",
    "agent_state",
    "physics_params",
    "get_observation",
    # Terminations
    "time_out",
    "pour_over",
    "compute_terminations",
    # Region Manager
    "RegionManager",
]
