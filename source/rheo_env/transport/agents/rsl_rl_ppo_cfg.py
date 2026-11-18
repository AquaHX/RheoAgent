"""RSL-RL PPO configuration for container transport."""

from dataclasses import dataclass, field

from rheo_env.pouring.agents.rsl_rl_ppo_cfg import (
    PouringPPORunnerCfg,
    RslRlPpoActorCriticCfg,
)


@dataclass
class TransportPPORunnerCfg(PouringPPORunnerCfg):
    num_steps_per_env: int = 200
    experiment_name: str = "transport_ppo"
    policy: RslRlPpoActorCriticCfg = field(
        default_factory=lambda: RslRlPpoActorCriticCfg(
            init_noise_std=0.5,
            grid_channels=3,
            pose_dim=16,
        )
    )


__all__ = ["TransportPPORunnerCfg"]
