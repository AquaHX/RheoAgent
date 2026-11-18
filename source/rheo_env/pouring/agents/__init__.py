# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Pouring environment agent configurations.

导出内容：
    - PPORunnerCfg: PPO 训练配置（环境无关的别名）
    - PouringPPORunnerCfg: Pouring 环境的 PPO 配置
    - RslRlPpoActorCriticCfg: Actor-Critic 网络配置
    - RslRlPpoAlgorithmCfg: PPO 算法配置
"""

from .rsl_rl_ppo_cfg import PouringPPORunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

# 环境无关的别名，供训练脚本使用
PPORunnerCfg = PouringPPORunnerCfg

__all__ = [
    "PPORunnerCfg",
    "PouringPPORunnerCfg", 
    "RslRlPpoActorCriticCfg", 
    "RslRlPpoAlgorithmCfg",
]
