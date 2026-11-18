# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO configuration for Pouring environment.

Multi-Stream Fusion Architecture:
    视觉流 (Vision Stream):
        GridSensor(50×50×2) → CNN → Visual_Embedding (256维)
    
    本体流 (Proprioception Stream):
        Agent状态(13维: pos(3) + quat(4) + v(3) + w(3)) → MLP → Pose_Embedding (64维)
    
    物理流 (Physics Stream):
        物理参数(5维: rho, mu, yield_stress, flow_index, friction) → MLP → Physics_Embedding (64维)
    
    融合层 (Fusion Layer):
        Concat(256 + 64 + 64 = 384) → Actor/Critic MLP → action(6)
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class RslRlPpoActorCriticCfg:
    """Configuration for the PPO actor-critic networks with multi-stream encoder.
    
    Multi-Stream Fusion 架构 (use_film=False, 默认):
        - 视觉流: GridSensor → CNN → Visual_Embedding (256维)
        - 本体流: Agent状态 → MLP → Pose_Embedding (64维)
        - 物理流: 物理参数 → MLP → Physics_Embedding (64维)
        - 融合: Concat(256 + 64 + 64 = 384) → Actor/Critic MLP
    
    FiLM Fusion 架构 (use_film=True):
        - 视觉流: GridSensor → CNN → Visual_Embedding (256维)
        - 本体流: Agent状态 → MLP → Pose_Embedding (64维)
        - FiLM: 物理参数 → MLP → gamma, beta → 调制 Visual_Embedding
        - 融合: Concat(256 + 64 = 320) → Actor/Critic MLP
    """
    
    class_name: str = "VisualActorCritic"
    
    init_noise_std: float = 1.0
    noise_std_type: str = "log"
    
    # ==================== Visual Encoder Settings ====================
    # CNN encoder for grid sensor
    visual_feature_dim: int = 256    # 视觉特征维度 (升级到256)
    grid_size: int = 50              # 网格大小 50x50
    grid_channels: int = 2           # 通道数 (液体+目标)
    
    # ==================== Proprioception Encoder Settings ====================
    # MLP encoder for agent state
    # 必须与 PouringEnv._setup_gym_spaces 中的 pose_dim 一致 (pos+quat+v+w = 13)
    pose_dim: int = 13               # Agent 状态维度: pos(3) + quat(4) + v(3) + w(3)
    pose_feature_dim: int = 64       # 本体感知嵌入维度
    
    # ==================== Physics Encoder Settings ====================
    # MLP encoder for physical parameters (Herschel-Bulkley model)
    physics_dim: int = 5             # 物理参数维度: rho, mu, yield_stress, flow_index, friction
    physics_feature_dim: int = 64    # 物理参数嵌入维度 (仅 Concat 模式使用)
    
    # ==================== FiLM Settings ====================
    # Feature-wise Linear Modulation for physics-visual fusion
    use_film: bool = False           # 是否使用 FiLM 融合 (默认 False = Concat 模式)
    film_hidden_dim: int = 64        # FiLM MLP 隐藏层维度
    
    # ==================== MLP Settings ====================
    # Hidden dims after fusion (256 + 64 + 64 = 384 → [256, 128] → action)
    actor_hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    critic_hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    activation: str = "elu"
    
    # Observation normalization (for pose part only, physics uses internal normalization)
    actor_obs_normalization: bool = False
    critic_obs_normalization: bool = False


@dataclass
class RslRlPpoAlgorithmCfg:
    """Configuration for the PPO algorithm.
    
    Optimized for visual RL with 60-step episodes:
    - Larger entropy for exploration in difficult tasks
    - Lower learning rate for CNN stability
    - Gamma=0.99 appropriate for 60-step episodes
    """
    
    class_name: str = "rheo.agents.masked_ppo:MaskedPPO"
    
    value_loss_coef: float = 0.5
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.0005
    num_learning_epochs: int = 5  # 稍增加，视觉RL可以多几个epoch
    num_mini_batches: int = 4  # 保持，确保mini-batch >= 60
    learning_rate: float = 3e-4  # 降低，视觉RL更稳定
    schedule: str = "adaptive"
    gamma: float = 0.99  # 60步episode，0.99^60≈0.55 合理
    lam: float = 0.95
    desired_kl: float = 0.01
    max_grad_norm: float = 0.5


@dataclass 
class PouringPPORunnerCfg:
    """Configuration of the runner for Pouring environment."""
    
    seed: int = 42
    device: str = "cuda:0"
    num_steps_per_env: int = 400
    max_iterations: int = 10000
    save_interval: int = 50  # 每 50 次 iteration 保存一次模型
    experiment_name: str = "pouring_ppo"
    run_name: str = ""
    logger: str = "tensorboard"
    
    # Observation groups mapping
    # 非对称 actor-critic：critic 使用 env 提供的特权 "critic" 观测组（grid min_distance=0，
    # 无近场裁剪），actor 仍用 "policy"（min_distance=0.08）。需与 pouring_env_cfg 的
    # grid_sensor_2d params["critic_min_distance"] 配套。
    obs_groups: dict = field(default_factory=lambda: {
        "policy": ["policy"],
        "critic": ["critic"],
    })

    # Keep wrapper-level clipping opt-in; RheoEnvBase enforces [-1, 1] by default.
    clip_actions: float = None
    
    policy: RslRlPpoActorCriticCfg = field(default_factory=RslRlPpoActorCriticCfg)
    algorithm: RslRlPpoAlgorithmCfg = field(default_factory=RslRlPpoAlgorithmCfg)
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary for rsl_rl."""
        return {
            "seed": self.seed,
            "device": self.device,
            "num_steps_per_env": self.num_steps_per_env,
            "max_iterations": self.max_iterations,
            "save_interval": self.save_interval,
            "experiment_name": self.experiment_name,
            "run_name": self.run_name,
            "logger": self.logger,
            "obs_groups": self.obs_groups,
            "policy": {
                "class_name": self.policy.class_name,
                "init_noise_std": self.policy.init_noise_std,
                "noise_std_type": self.policy.noise_std_type,
                # Visual encoder
                "visual_feature_dim": self.policy.visual_feature_dim,
                "grid_size": self.policy.grid_size,
                "grid_channels": self.policy.grid_channels,
                # Proprioception encoder
                "pose_dim": self.policy.pose_dim,
                "pose_feature_dim": self.policy.pose_feature_dim,
                # Physics encoder
                "physics_dim": self.policy.physics_dim,
                "physics_feature_dim": self.policy.physics_feature_dim,
                # FiLM settings
                "use_film": self.policy.use_film,
                "film_hidden_dim": self.policy.film_hidden_dim,
                # MLP settings
                "actor_hidden_dims": self.policy.actor_hidden_dims,
                "critic_hidden_dims": self.policy.critic_hidden_dims,
                "activation": self.policy.activation,
                "actor_obs_normalization": self.policy.actor_obs_normalization,
                "critic_obs_normalization": self.policy.critic_obs_normalization,
            },
            "algorithm": {
                "class_name": self.algorithm.class_name,
                "value_loss_coef": self.algorithm.value_loss_coef,
                "use_clipped_value_loss": self.algorithm.use_clipped_value_loss,
                "clip_param": self.algorithm.clip_param,
                "entropy_coef": self.algorithm.entropy_coef,
                "num_learning_epochs": self.algorithm.num_learning_epochs,
                "num_mini_batches": self.algorithm.num_mini_batches,
                "learning_rate": self.algorithm.learning_rate,
                "schedule": self.algorithm.schedule,
                "gamma": self.algorithm.gamma,
                "lam": self.algorithm.lam,
                "desired_kl": self.algorithm.desired_kl,
                "max_grad_norm": self.algorithm.max_grad_norm,
            },
        }
