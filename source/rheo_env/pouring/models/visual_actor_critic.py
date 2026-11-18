# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Visual Actor-Critic module with CNN encoder for rsl_rl.

Architecture (Multi-Stream Fusion):
    视觉流 (Vision Stream):
        GridSensor(H×W×C) → CNN → Visual_Embedding (256维)
    
    本体流 (Proprioception Stream):
        Agent状态(13维: pos(3) + quat(4) + v(3) + w(3)) → MLP → Pose_Embedding (64维)
    
    物理流 (Physics Stream):
        物理参数(5维: rho, mu, yield_stress, flow_index, friction) → MLP → Physics_Embedding (64维)
    
    融合层 (Fusion Layer):
        Concat(256 + 64 + 64 = 384) → Actor/Critic MLP

Reference:
    - ml-agents encoders.py for CNN architecture and normalization
    - rsl_rl ActorCritic for interface
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Normal
from typing import Any, NoReturn, Tuple

class Normalizer(nn.Module):
    """Running normalizer for vector observations.
    
    Reference: ml-agents trainers/torch_entities/encoders.py
    """
    
    def __init__(self, vec_obs_size: int):
        super().__init__()
        self.register_buffer("normalization_steps", torch.tensor(1))
        self.register_buffer("running_mean", torch.zeros(vec_obs_size))
        self.register_buffer("running_variance", torch.ones(vec_obs_size))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        normalized = torch.clamp(
            (inputs - self.running_mean)
            / torch.sqrt(self.running_variance / self.normalization_steps),
            -5, 5,
        )
        return normalized

    def update(self, vector_input: torch.Tensor) -> None:
        with torch.no_grad():
            steps_increment = vector_input.size()[0]
            total_new_steps = self.normalization_steps + steps_increment

            input_to_old_mean = vector_input - self.running_mean
            new_mean = self.running_mean + (input_to_old_mean / total_new_steps).sum(0)

            input_to_new_mean = vector_input - new_mean
            new_variance = self.running_variance + (input_to_new_mean * input_to_old_mean).sum(0)
            
            self.running_mean = new_mean
            self.running_variance = new_variance
            self.normalization_steps = total_new_steps


class VisualEncoder(nn.Module):
    """CNN encoder for 2D grid observations.
    
    Reference: ml-agents NatureVisualEncoder
    
    Input: (batch, C, H, W) - grid sensor in NCHW format
    Output: (batch, feature_dim)
    """
    
    def __init__(self, input_channels: int = 2, feature_dim: int = 256, grid_size: int = 50):
        super().__init__()
        
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),
            nn.LeakyReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.LeakyReLU(),
        )
        
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, grid_size, grid_size)
            self.final_flat = int(self.conv_layers(dummy).numel())
        
        # Final projection
        self.dense = nn.Sequential(
            nn.Linear(self.final_flat, feature_dim),
            nn.LeakyReLU(),
        )
        
        self.feature_dim = feature_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Grid observation, shape (batch, C, H, W) - NCHW format
        Returns:
            Encoded features, shape (batch, feature_dim)
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)
        
        hidden = self.conv_layers(x)
        hidden = hidden.reshape(-1, self.final_flat)
        return self.dense(hidden)


class ProprioceptionEncoder(nn.Module):
    """MLP encoder for proprioception (agent state).
    
    将低维的本体感知数据(位置+姿态)升维到更高维的嵌入空间，
    以便与视觉特征更好地融合。
    
    注意：输入已在环境层 (_get_agent_state_obs) 完成归一化：
        - pos: 位置归一化到 [-1, 1]（基于 boundary [0.15, 0.85]）
        - quat: 四元数保持原样（本身在 [-1, 1]）
    
    Input: (batch, 7) - pos_norm(3) + quat(4)，已归一化
    Output: (batch, feature_dim)
    """
    
    def __init__(self, input_dim: int = 7, feature_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, feature_dim),
            nn.LeakyReLU(),
        )
        
        self.feature_dim = feature_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Normalized proprioception data, shape (batch, 7)
               已在环境层归一化，pos ∈ [-1, 1], quat ∈ [-1, 1]
        Returns:
            Encoded features, shape (batch, feature_dim)
        """
        return self.encoder(x)


class PhysicsEncoder(nn.Module):
    """MLP encoder for physical parameters (Herschel-Bulkley model).
    
    将5维物理参数升维到更高维的嵌入空间，让网络能够更好地理解物理属性。
    
    注意：输入已在环境层 (_get_physics_params) 完成归一化。
    
    归一化后的物理参数 (5维):
        - rho / yield_stress / flow_index / friction: 各自 DR 区间线性映射到 [-1, 1]
        - mu: 按 mu_log_scale 选择 log 或线性空间，再将 DR 区间映射到 [-1, 1]

    所有中心和半幅均从当前任务的 DomainRandomizationCfg 自动推导。
    
    Input: (batch, 5) - 已归一化
    Output: (batch, feature_dim)
    """
    
    def __init__(self, input_dim: int = 5, feature_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, feature_dim),
            nn.LeakyReLU(),
        )
        
        self.feature_dim = feature_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Normalized physical parameters, shape (batch, 5)
               已在环境层归一化，范围约 [-2, 2]
        Returns:
            Encoded features, shape (batch, feature_dim)
        """
        return self.encoder(x)


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation (FiLM) layer.
    
    使用物理参数条件化调制视觉特征，实现更有效的跨模态融合。
    
    Reference: Perez et al., "FiLM: Visual Reasoning with a General Conditioning Layer", AAAI 2018
    
    公式: output = feature * gamma + beta
    其中 gamma (scale) 和 beta (shift) 由物理参数通过 MLP 生成。
    
    Args:
        input_dim: 物理参数维度 (默认 5)
        feature_dim: 视觉特征维度 (默认 256)
        hidden_dim: MLP 隐藏层维度 (默认 64)
    
    Input:
        physics: (batch, input_dim) - 归一化的物理参数
        features: (batch, feature_dim) - 视觉特征
    Output:
        modulated_features: (batch, feature_dim) - 调制后的视觉特征
    """
    
    def __init__(self, input_dim: int = 5, feature_dim: int = 256, hidden_dim: int = 64):
        super().__init__()
        
        self.input_dim = input_dim
        self.feature_dim = feature_dim
        
        # MLP: physics -> (gamma, beta)
        # 输出 2 * feature_dim: 前半部分为 gamma, 后半部分为 beta
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * feature_dim),
        )
        
        # 初始化: gamma 初始化为 1, beta 初始化为 0 (恒等变换)
        # 这样在训练初期，FiLM 层接近恒等映射，训练更稳定
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        # 设置 bias 的前半部分为 1 (gamma 初始值)
        with torch.no_grad():
            self.mlp[-1].bias[:feature_dim] = 1.0
    
    def forward(self, physics: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            physics: (batch, input_dim) - 归一化的物理参数
            features: (batch, feature_dim) - 视觉特征
        
        Returns:
            modulated_features: (batch, feature_dim) - 调制后的视觉特征
        """
        # 生成调制参数
        modulation = self.mlp(physics)  # (batch, 2 * feature_dim)
        
        # 分离 gamma 和 beta
        gamma = modulation[:, :self.feature_dim]  # (batch, feature_dim)
        beta = modulation[:, self.feature_dim:]   # (batch, feature_dim)
        
        # 仿射变换: output = feature * gamma + beta
        return features * gamma + beta


def _get_activation(name: str) -> nn.Module:
    """Get activation function by name."""
    activations = {
        "elu": nn.ELU(),
        "relu": nn.ReLU(),
        "leaky_relu": nn.LeakyReLU(),
        "tanh": nn.Tanh(),
    }
    return activations.get(name.lower(), nn.ELU())


class VisualActorCritic(nn.Module):
    """Actor-Critic with multi-stream fusion for GridSensor observations.
    
    多流融合架构:
        1. 视觉流: GridSensor(H×W×C) → CNN → Visual_Embedding (256维)
        2. 本体流: Agent状态(13维: pos+quat+v+w) → MLP → Pose_Embedding (64维)
        3. 物理流: 物理参数(5维) → MLP → Physics_Embedding (64维)
        4. 融合: Concat(256 + 64 + 64 = 384) → Actor/Critic MLP
    
    FiLM 模式 (use_film=True):
        1. 视觉流: GridSensor(H×W×C) → CNN → Visual_Embedding (256维)
        2. 本体流: Agent状态(13维: pos+quat+v+w) → MLP → Pose_Embedding (64维)
        3. FiLM: 物理参数(5维) → MLP → gamma, beta → 调制 Visual_Embedding
        4. 融合: Concat(256 + 64 = 320) → Actor/Critic MLP
        
        物理参数通过 FiLM 调制视觉特征，而非简单拼接。
    
    Observation format (flattened):
        - (batch, obs_dim) = GridSensor + Agent状态 + [物理参数 (5) if physics_dim>0]
        - Default: 5012 (with physics) or 5007 (without physics)
    """
    
    is_recurrent: bool = False
    
    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        # Visual encoder settings
        visual_feature_dim: int = 256,
        grid_size: int = 50,
        grid_channels: int = 2,
        # Proprioception encoder settings
        pose_dim: int = 13,
        pose_feature_dim: int = 64,
        # Physics encoder settings
        physics_dim: int = 5,
        physics_feature_dim: int = 64,
        # FiLM settings
        use_film: bool = False,
        film_hidden_dim: int = 64,
        # MLP settings
        actor_hidden_dims: list[int] = [256, 128],
        critic_hidden_dims: list[int] = [256, 128],
        activation: str = "elu",
        # Noise settings
        init_noise_std: float = 1.0,
        noise_std_type: str = "log",
        # Normalization
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        **kwargs,
    ) -> None:
        if kwargs:
            print(f"VisualActorCritic got unexpected arguments: {list(kwargs.keys())}")
        super().__init__()
        
        self.obs_groups = obs_groups
        self.grid_size = grid_size
        self.grid_channels = grid_channels
        self.pose_dim = pose_dim
        self.physics_dim = physics_dim
        self.use_film = use_film
        self.grid_flat_size = grid_size * grid_size * grid_channels
        
        # ==================== Multi-Stream Encoders ====================
        # 1. Visual encoder for grid sensor
        self.visual_encoder = VisualEncoder(
            input_channels=grid_channels,
            feature_dim=visual_feature_dim,
            grid_size=grid_size,
        )
        
        # 2. Proprioception encoder for agent state
        self.pose_encoder = ProprioceptionEncoder(
            input_dim=pose_dim,
            feature_dim=pose_feature_dim,
        )
        
        # 3. Physics fusion: FiLM or Concat
        if physics_dim > 0:
            if use_film:
                # FiLM 模式: 物理参数调制视觉特征
                self.film_layer = FiLMLayer(
                    input_dim=physics_dim,
                    feature_dim=visual_feature_dim,
                    hidden_dim=film_hidden_dim,
                )
                self.physics_encoder = None
                # FiLM 模式下不需要 physics_feature_dim
                effective_physics_dim = 0
            else:
                # Concat 模式: 物理参数编码后拼接
                self.film_layer = None
                self.physics_encoder = PhysicsEncoder(
                    input_dim=physics_dim,
                    feature_dim=physics_feature_dim,
                )
                effective_physics_dim = physics_feature_dim
        else:
            self.film_layer = None
            self.physics_encoder = None
            effective_physics_dim = 0
        
        # ==================== Fusion Layer ====================
        # Combined feature dimension after fusion
        # FiLM 模式: visual_dim + pose_dim (物理参数已融合进视觉特征)
        # Concat 模式: visual_dim + pose_dim + physics_dim
        combined_dim = visual_feature_dim + pose_feature_dim + effective_physics_dim
        
        # ==================== Actor MLP ====================
        actor_layers = []
        prev_dim = combined_dim
        for hidden_dim in actor_hidden_dims:
            actor_layers.append(nn.Linear(prev_dim, hidden_dim))
            actor_layers.append(_get_activation(activation))
            prev_dim = hidden_dim
        actor_layers.append(nn.Linear(prev_dim, num_actions))
        # Bound the Gaussian mean once; sampled actions are sanitized by RheoEnvBase.
        actor_layers.append(nn.Tanh())
        self.actor = nn.Sequential(*actor_layers)
        
        # ==================== Critic MLP ====================
        critic_layers = []
        prev_dim = combined_dim
        for hidden_dim in critic_hidden_dims:
            critic_layers.append(nn.Linear(prev_dim, hidden_dim))
            critic_layers.append(_get_activation(activation))
            prev_dim = hidden_dim
        critic_layers.append(nn.Linear(prev_dim, 1))
        self.critic = nn.Sequential(*critic_layers)
        
        # ==================== Observation Normalization ====================
        # Only for pose (proprioception) part
        self.actor_obs_normalization = actor_obs_normalization
        self.critic_obs_normalization = critic_obs_normalization
        if actor_obs_normalization:
            self.actor_pose_normalizer = Normalizer(pose_dim)
        else:
            self.actor_pose_normalizer = nn.Identity()
        if critic_obs_normalization:
            self.critic_pose_normalizer = Normalizer(pose_dim)
        else:
            self.critic_pose_normalizer = nn.Identity()
        
        # ==================== Action Noise ====================
        self.noise_std_type = noise_std_type
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown noise_std_type: {noise_std_type}")
        
        self.distribution = None
        Normal.set_default_validate_args(False)
        
        fusion_mode = "FiLM" if use_film else "Concat"
        print(f"VisualActorCritic ({fusion_mode} Fusion):")
        print(f"  Visual encoder: {grid_channels}x{grid_size}x{grid_size} -> {visual_feature_dim}")
        print(f"  Pose encoder: {pose_dim} -> {pose_feature_dim}")
        if physics_dim > 0:
            if use_film:
                print(f"  FiLM layer: physics({physics_dim}) -> modulate visual({visual_feature_dim})")
            else:
                print(f"  Physics encoder: {physics_dim} -> {physics_feature_dim}")
        else:
            print(f"  Physics: 禁用 (physics_dim=0)")
        print(f"  Fusion dim: {combined_dim}")
        print(f"  Actor: {actor_hidden_dims} -> {num_actions}")
        print(f"  Critic: {critic_hidden_dims} -> 1")
    
    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass
    
    def forward(self) -> NoReturn:
        raise NotImplementedError
    
    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean
    
    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev
    
    @property
    def entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)
    
    def _split_obs(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split flattened observation into grid, pose, and physics parts.
        
        Args:
            obs: Flattened observation (batch, obs_dim)
                 = GridSensor + Agent状态 + [物理参数 (5) if enabled]
            
        Returns:
            grid: (batch, 2, 50, 50) in NCHW format
            pose: (batch, 7)
            physics: (batch, physics_dim) or empty tensor if physics_dim=0
        """
        batch_size = obs.shape[0]
        
        # Split observation
        grid_end = self.grid_flat_size
        pose_end = grid_end + self.pose_dim
        
        grid_flat = obs[:, :grid_end]
        pose = obs[:, grid_end:pose_end]
        
        if self.physics_dim > 0:
            physics = obs[:, pose_end:pose_end + self.physics_dim]
        else:
            # Return empty tensor when physics is disabled
            physics = torch.empty(batch_size, 0, dtype=obs.dtype, device=obs.device)
        
        # Reshape grid to NCHW.
        grid = grid_flat.reshape(batch_size, self.grid_channels, self.grid_size, self.grid_size)
        
        return grid, pose, physics
    
    def _encode_obs(self, obs: TensorDict, normalize_pose: bool = False) -> torch.Tensor:
        """Encode observation using multi-stream encoders.
        
        Args:
            obs: TensorDict with "policy" key
            normalize_pose: Whether to normalize the pose part
            
        Returns:
            Fused features:
            - FiLM 模式: (batch, visual_dim + pose_dim)
            - Concat 模式: (batch, visual_dim + pose_dim + physics_dim)
        """
        # Get raw observation
        raw_obs = self.get_actor_obs(obs)
        
        # Split into three streams
        grid, pose, physics = self._split_obs(raw_obs)
        
        # Encode visual features
        visual_features = self.visual_encoder(grid)
        
        # Normalize pose if enabled
        if normalize_pose and self.actor_obs_normalization:
            pose = self.actor_pose_normalizer(pose)
        pose_features = self.pose_encoder(pose)
        
        # Fuse physics: FiLM or Concat
        if self.use_film and self.film_layer is not None:
            # FiLM 模式: 物理参数调制视觉特征
            modulated_visual = self.film_layer(physics, visual_features)
            return torch.cat([modulated_visual, pose_features], dim=-1)
        elif self.physics_encoder is not None:
            # Concat 模式: 物理参数编码后拼接
            physics_features = self.physics_encoder(physics)
            return torch.cat([visual_features, pose_features, physics_features], dim=-1)
        else:
            # 无物理参数
            return torch.cat([visual_features, pose_features], dim=-1)
    
    def _update_distribution(self, combined_features: torch.Tensor) -> None:
        """Update action distribution."""
        mean = self.actor(combined_features)
        
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
            # Clamp scalar std to ensure it's always >= minimum value
            std = torch.clamp(std, min=1e-6)
        else:  # log
            # Clamp log_std to reasonable range to prevent numerical issues
            # Range [-10, 2] corresponds to std in [exp(-10)≈4.5e-5, exp(2)≈7.4]
            log_std_clamped = torch.clamp(self.log_std, min=-10.0, max=2.0)
            std = torch.exp(log_std_clamped).expand_as(mean)
            # Additional safety clamp (shouldn't be needed but ensures robustness)
            std = torch.clamp(std, min=1e-6, max=10.0)
        
        # Check for NaN/Inf and replace with safe default
        if torch.isnan(std).any() or torch.isinf(std).any():
            print(f"[WARNING] Invalid std values detected! NaN: {torch.isnan(std).any()}, Inf: {torch.isinf(std).any()}")
            std = torch.where(torch.isnan(std) | torch.isinf(std), torch.ones_like(std) * 1e-6, std)
        
        self.distribution = Normal(mean, std)
    
    def act(self, obs: TensorDict, **kwargs) -> torch.Tensor:
        """Sample action from policy."""
        combined = self._encode_obs(obs, normalize_pose=True)
        self._update_distribution(combined)
        return self.distribution.sample()
    
    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        """Get deterministic action for inference."""
        combined = self._encode_obs(obs, normalize_pose=True)
        return self.actor(combined)
    
    def evaluate(self, obs: TensorDict, **kwargs) -> torch.Tensor:
        """Evaluate state value."""
        # Use same encoding as actor (shared visual encoder)
        raw_obs = self.get_critic_obs(obs)
        grid, pose, physics = self._split_obs(raw_obs)
        
        visual_features = self.visual_encoder(grid)
        
        if self.critic_obs_normalization:
            pose = self.critic_pose_normalizer(pose)
        pose_features = self.pose_encoder(pose)
        
        # Fuse physics: FiLM or Concat
        if self.use_film and self.film_layer is not None:
            # FiLM 模式: 物理参数调制视觉特征
            modulated_visual = self.film_layer(physics, visual_features)
            combined = torch.cat([modulated_visual, pose_features], dim=-1)
        elif self.physics_encoder is not None:
            # Concat 模式: 物理参数编码后拼接
            physics_features = self.physics_encoder(physics)
            combined = torch.cat([visual_features, pose_features, physics_features], dim=-1)
        else:
            # 无物理参数
            combined = torch.cat([visual_features, pose_features], dim=-1)
        return self.critic(combined)
    
    def get_actor_obs(self, obs: TensorDict) -> torch.Tensor:
        """Get actor observation from TensorDict."""
        obs_list = [obs[g] for g in self.obs_groups["policy"]]
        return torch.cat(obs_list, dim=-1)
    
    def get_critic_obs(self, obs: TensorDict) -> torch.Tensor:
        """Get critic observation from TensorDict."""
        obs_list = [obs[g] for g in self.obs_groups["critic"]]
        return torch.cat(obs_list, dim=-1)
    
    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        """Get log probability of actions."""
        return self.distribution.log_prob(actions).sum(dim=-1)
    
    def update_normalization(self, obs: TensorDict) -> None:
        """Update normalization statistics."""
        if self.actor_obs_normalization:
            raw_obs = self.get_actor_obs(obs)
            _, pose, _ = self._split_obs(raw_obs)
            self.actor_pose_normalizer.update(pose)
        if self.critic_obs_normalization:
            raw_obs = self.get_critic_obs(obs)
            _, pose, _ = self._split_obs(raw_obs)
            self.critic_pose_normalizer.update(pose)
    
    def load_state_dict(self, state_dict: dict, strict: bool = True) -> bool:
        super().load_state_dict(state_dict, strict=strict)
        return True
