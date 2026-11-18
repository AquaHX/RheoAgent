"""Container transport environment."""

import gymnasium as gym

from . import agents
from .transport_env import TransportEnv
from .transport_env_cfg import TransportEnvCfg

__all__ = ["TransportEnv", "TransportEnvCfg"]

gym.register(
    id="Transport-v0",
    entry_point=f"{__name__}.transport_env:TransportEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.transport_env_cfg:TransportEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}:TransportPPORunnerCfg",
    },
)
