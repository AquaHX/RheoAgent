# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Wrapper to configure RheoAgent environment for rsl_rl library.

The following example shows how to wrap an environment for rsl_rl:

.. code-block:: python

    from rheo_env.rsl_rl_wrapper import RslRlVecEnvWrapper

    env = RslRlVecEnvWrapper(env)

"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import torch
from tensordict import TensorDict

from rsl_rl.env import VecEnv

from rheo.vector_env import RheoVectorEnv


class RslRlVecEnvWrapper(VecEnv):
    """Wraps around RheoAgent environment for the RSL-RL library.

    Reference:
        https://github.com/leggedrobotics/rsl_rl/blob/master/rsl_rl/env/vec_env.py
    """

    def __init__(self, env: gym.Env, clip_actions: float | None = None):
        """Initialize the wrapper.

        Args:
            env: The environment to wrap around.
            clip_actions: The clipping value for actions. If None, no clipping.
        """
        vector_env = env.unwrapped
        if not isinstance(vector_env, RheoVectorEnv):
            raise ValueError(
                "The environment must implement the RheoAgent vector environment "
                f"contract. Got: {type(vector_env)}"
            )

        self.env = env
        self.clip_actions = clip_actions

        self.num_envs = self.unwrapped.num_envs
        self.device = self.unwrapped.device
        decimation = max(1, int(self.unwrapped.decimation))
        self.max_episode_length = max(
            1, int(self.unwrapped.max_episode_length) // decimation
        )

        self.num_actions = gym.spaces.flatdim(self.unwrapped.single_action_space)

        self._modify_action_space()
        
        # Render counter for throttling (render every N steps)
        self._render_counter = 0
        self._render_interval = 1  # Render every step (can be increased for performance)

        # Per-term reward tracking: accumulate weighted rewards per env per episode
        self._cur_term_sums: dict[str, torch.Tensor] = {}
        self._cur_reward_sums = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        # Reset at start since rsl_rl runner does not call reset
        self.env.reset()
        self._episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def __str__(self):
        return f"<{type(self).__name__}{self.env}>"

    def __repr__(self):
        return str(self)

    @property
    def cfg(self) -> object:
        return self.unwrapped.cfg

    @property
    def render_mode(self) -> str | None:
        return self.env.render_mode

    @property
    def observation_space(self) -> gym.Space:
        return self.env.observation_space

    @property
    def action_space(self) -> gym.Space:
        return self.env.action_space

    @classmethod
    def class_name(cls) -> str:
        return cls.__name__

    @property
    def unwrapped(self) -> RheoVectorEnv:
        return self.env.unwrapped

    @property
    def episode_length_buf(self) -> torch.Tensor:
        if not hasattr(self, '_episode_length_buf'):
            self._episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        return self._episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor):
        self._episode_length_buf = value
        env_counters = getattr(self.unwrapped, "_env_step_counters", None)
        if env_counters is not None:
            env_counters.copy_(value.to(device=env_counters.device, dtype=env_counters.dtype))

    def seed(self, seed: int = -1) -> int:
        return seed

    def reset(self) -> tuple[TensorDict, dict]:
        obs, extras = self.env.reset()
        self._episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        return self._process_obs(obs), extras

    def get_observations(self) -> TensorDict:
        """Returns the current observations of the environment."""
        obs = self.unwrapped._get_obs()
        return self._process_obs(obs)

    def _process_obs(self, obs: torch.Tensor) -> TensorDict:
        """Process observation to TensorDict format for rsl_rl.
        
        Args:
            obs: Raw observation tensor of shape (num_envs, obs_dim)
            
        Returns:
            TensorDict with "policy" key (and "critic" key if the env produces a
            privileged critic observation, i.e. asymmetric actor-critic).
        """
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        obs = obs.to(device=self.device, dtype=torch.float32)

        td = {"policy": obs}
        # 非对称 actor-critic：env._get_obs() 在配置了 critic_min_distance 时会缓存特权观测。
        # 需与 rsl_rl cfg 的 obs_groups["critic"]=["critic"] 配套。
        critic_obs = getattr(self.unwrapped, '_critic_obs_buffer', None)
        if critic_obs is not None:
            td["critic"] = critic_obs.to(device=self.device, dtype=torch.float32)

        return TensorDict(td, batch_size=[self.num_envs])

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        
        obs, rew, terminated, truncated, extras = self.env.step(actions)
        
        # Ensure reward has shape (num_envs,)
        if not isinstance(rew, torch.Tensor):
            rew = torch.tensor(rew, device=self.device, dtype=torch.float32)
        if rew.dim() > 1:
            rew = rew.squeeze(-1)  # (num_envs, 1) -> (num_envs,)
        elif rew.dim() == 0:
            rew = rew.unsqueeze(0)  # scalar -> (1,)
        
        # Ensure terminated/truncated have shape (num_envs,)
        if not isinstance(terminated, torch.Tensor):
            terminated = torch.tensor(terminated, device=self.device, dtype=torch.bool)
        if terminated.dim() > 1:
            terminated = terminated.squeeze(-1)
        elif terminated.dim() == 0:
            terminated = terminated.unsqueeze(0)
        
        if not isinstance(truncated, torch.Tensor):
            truncated = torch.tensor(truncated, device=self.device, dtype=torch.bool)
        if truncated.dim() > 1:
            truncated = truncated.squeeze(-1)
        elif truncated.dim() == 0:
            truncated = truncated.unsqueeze(0)
        
        # Compute dones for rsl_rl (long tensor, shape: num_envs)
        dones = (terminated | truncated).to(dtype=torch.long)
        
        # Update episode length buffer (per-env)
        self._episode_length_buf += 1
        
        # ---- Per-term reward tracking ----
        self._cur_reward_sums += rew
        weighted = getattr(self.unwrapped, '_last_reward_terms_weighted', None)
        if weighted and isinstance(weighted, dict):
            for name, val in weighted.items():
                if not isinstance(val, torch.Tensor):
                    continue
                v = val.detach()
                if v.dim() != 1:
                    v = v.view(-1)
                if name not in self._cur_term_sums:
                    self._cur_term_sums[name] = torch.zeros(
                        self.num_envs, dtype=torch.float32, device=self.device
                    )
                self._cur_term_sums[name] += v
        
        # When episodes finish, inject per-term episode returns into extras["log"]
        # rsl_rl's ep_infos mechanism handles printing and TensorBoard logging
        done_indices = dones.nonzero(as_tuple=True)[0]
        if len(done_indices) > 0:
            invalid_ids = set(int(env_id) for env_id in extras.get("invalid_envs", []))
            valid_done_indices = torch.as_tensor(
                [int(env_id) for env_id in done_indices.tolist() if int(env_id) not in invalid_ids],
                dtype=torch.long,
                device=self.device,
            )
            log_dict = extras.get("log", {}) if isinstance(extras.get("log"), dict) else {}

            if valid_done_indices.numel() > 0:
                ep_lengths = self._episode_length_buf[valid_done_indices].float().clamp(min=1)
                log_dict["Train/mean_reward_per_step"] = (
                    self._cur_reward_sums[valid_done_indices] / ep_lengths
                ).clone()
                if self._cur_term_sums:
                    for name, acc in self._cur_term_sums.items():
                        log_dict[f"reward_terms/{name}_episode_mean"] = acc[
                            valid_done_indices
                        ].clone()

            self._cur_reward_sums[done_indices] = 0
            self._episode_length_buf[done_indices] = 0
            for acc in self._cur_term_sums.values():
                if acc is not None:
                    acc[done_indices] = 0

            extras["log"] = log_dict
        
        # Move time_outs to extras for infinite horizon tasks
        if not self.unwrapped.cfg.is_finite_horizon:
            extras["time_outs"] = truncated
        
        # Track per-env done status for proper episode handling
        extras["terminated"] = terminated
        extras["truncated"] = truncated
        
        # Per-env reset is now handled internally by the environment
        # obs already contains reset observations for done environments
        
        # Render if not headless mode
        if self.render_mode == 'human':
            self._render_counter += 1
            if self._render_counter >= self._render_interval:
                self._render_counter = 0
                if hasattr(self.env, 'render'):
                    self.env.render()

        # Return (obs, reward, dones, extras) format for rsl_rl
        return self._process_obs(obs), rew, dones, extras

    def close(self):
        return self.env.close()

    def _modify_action_space(self):
        if self.clip_actions is None:
            return

        self.env.unwrapped.single_action_space = gym.spaces.Box(
            low=-self.clip_actions, high=self.clip_actions, shape=(self.num_actions,)
        )
        self.env.unwrapped.action_space = gym.vector.utils.batch_space(
            self.env.unwrapped.single_action_space, self.num_envs
        )
