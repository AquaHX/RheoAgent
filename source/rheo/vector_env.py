"""Shared contract for RheoAgent vectorized Gym environments."""

import gymnasium as gym


class RheoVectorEnv(gym.Env):
    """Marker base for batched environments accepted by training adapters."""

    is_vector_env: bool = True


__all__ = ["RheoVectorEnv"]
