"""RSL-RL runner with environment training-state checkpointing."""

from __future__ import annotations

import math
from types import MethodType
from typing import Any

import torch
from rsl_rl.runners import OnPolicyRunner


class RheoOnPolicyRunner(OnPolicyRunner):
    """Persist environment-side curriculum state alongside PPO state."""

    _ENV_STATE_KEY = "rheo_env_state"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._install_invalid_episode_log_filter()

    def _install_invalid_episode_log_filter(self) -> None:
        logger = self.logger
        original_process_env_step = logger.process_env_step

        def process_env_step(
            logger_self,
            rewards: torch.Tensor,
            dones: torch.Tensor,
            extras: dict,
            intrinsic_rewards: torch.Tensor | None = None,
        ) -> None:
            invalid_ids = torch.as_tensor(
                extras.get("invalid_envs", []),
                dtype=torch.long,
                device=dones.device,
            ).flatten()
            if invalid_ids.numel() == 0:
                original_process_env_step(rewards, dones, extras, intrinsic_rewards)
                return

            logger_dones = dones.clone()
            logger_dones[invalid_ids] = 0
            original_process_env_step(
                rewards,
                logger_dones,
                extras,
                intrinsic_rewards,
            )
            for name in (
                "cur_reward_sum",
                "cur_episode_length",
                "cur_ereward_sum",
                "cur_ireward_sum",
            ):
                buffer = getattr(logger_self, name, None)
                if buffer is not None:
                    buffer[invalid_ids] = 0

        logger.process_env_step = MethodType(process_env_step, logger)

    def save(self, path: str, infos: dict | None = None) -> None:
        checkpoint_infos = dict(infos or {})
        env = self.env.unwrapped
        if hasattr(env, "get_training_state"):
            checkpoint_infos[self._ENV_STATE_KEY] = env.get_training_state()
        super().save(path, infos=checkpoint_infos)

    def load(
        self,
        path: str,
        load_optimizer: bool = True,
        map_location: str | None = None,
        restore_env_state: bool = True,
    ) -> dict[str, Any] | None:
        infos = super().load(
            path,
            load_optimizer=load_optimizer,
            map_location=map_location,
        )
        if restore_env_state:
            env_state = infos.get(self._ENV_STATE_KEY) if isinstance(infos, dict) else None
            env = self.env.unwrapped
            if env_state is not None and hasattr(env, "load_training_state"):
                env.load_training_state(env_state)
            else:
                print(
                    "[RheoOnPolicyRunner] Checkpoint has no environment training state; "
                    "curriculum starts fresh."
                )
        return infos

    def reset_policy_noise_std(self, init_noise_std: float) -> None:
        """Reset checkpointed action noise and discard its optimizer history."""
        if not math.isfinite(init_noise_std) or init_noise_std <= 0.0:
            raise ValueError("init_noise_std must be finite and greater than zero")

        policy = self.alg.policy
        noise_std_type = getattr(policy, "noise_std_type", None)
        if noise_std_type == "log":
            noise_parameter = policy.log_std
            reset_value = math.log(init_noise_std)
        elif noise_std_type == "scalar":
            noise_parameter = policy.std
            reset_value = init_noise_std
        else:
            raise ValueError(
                f"Cannot reset unsupported policy noise_std_type: {noise_std_type!r}"
            )

        with torch.no_grad():
            noise_parameter.fill_(reset_value)
        policy.distribution = None

        optimizer = getattr(self.alg, "optimizer", None)
        if optimizer is not None:
            optimizer.state.pop(noise_parameter, None)
