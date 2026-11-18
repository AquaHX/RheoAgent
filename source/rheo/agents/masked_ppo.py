"""PPO storage and return computation with invalid-transition filtering."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import torch
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage


def build_valid_transition_mask(
    num_envs: int,
    extras: dict[str, Any],
    device: torch.device | str,
) -> torch.Tensor:
    """Return a per-environment mask excluding numerically invalid steps."""
    valid = torch.ones(num_envs, dtype=torch.bool, device=device)
    invalid_envs = extras.get("invalid_envs")
    if invalid_envs is None:
        return valid

    invalid_ids = torch.as_tensor(
        invalid_envs, dtype=torch.long, device=device
    ).flatten()
    if invalid_ids.numel() == 0:
        return valid
    if torch.any((invalid_ids < 0) | (invalid_ids >= num_envs)):
        raise ValueError("invalid_envs contains an out-of-range environment id")
    valid[invalid_ids] = False
    return valid


class MaskedRolloutStorage(RolloutStorage):
    """Rollout storage that excludes invalid transitions from PPO batches."""

    class Transition(RolloutStorage.Transition):
        def __init__(self) -> None:
            super().__init__()
            self.valid: torch.Tensor | None = None

    def __init__(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int] | list[int],
        device: str = "cpu",
    ) -> None:
        super().__init__(
            training_type,
            num_envs,
            num_transitions_per_env,
            obs,
            actions_shape,
            device,
        )
        self.valid = torch.ones(
            num_transitions_per_env,
            num_envs,
            1,
            dtype=torch.bool,
            device=device,
        )

    def add_transition(self, transition: Transition) -> None:
        step = self.step
        super().add_transition(transition)
        if transition.valid is None:
            self.valid[step].fill_(True)
        else:
            self.valid[step].copy_(transition.valid.view(-1, 1))

    def clear(self) -> None:
        super().clear()
        self.valid.fill_(True)

    def mini_batch_generator(
        self, num_mini_batches: int, num_epochs: int = 8
    ) -> Generator:
        if self.training_type != "rl":
            raise ValueError(
                "This function is only available for reinforcement learning training."
            )

        valid_indices = self.valid.flatten().nonzero(as_tuple=False).squeeze(-1)
        num_valid = valid_indices.numel()
        if num_valid < num_mini_batches:
            raise RuntimeError(
                "Not enough valid PPO transitions to create the configured mini-batches: "
                f"valid={num_valid}, mini_batches={num_mini_batches}"
            )

        observations = self.observations.flatten(0, 1)
        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)

        permutation = torch.randperm(num_valid, device=self.device)
        shuffled_indices = valid_indices[permutation]
        for _ in range(num_epochs):
            for batch_idx in torch.tensor_split(shuffled_indices, num_mini_batches):
                yield (
                    observations[batch_idx],
                    actions[batch_idx],
                    values[batch_idx],
                    advantages[batch_idx],
                    returns[batch_idx],
                    old_actions_log_prob[batch_idx],
                    old_mu[batch_idx],
                    old_sigma[batch_idx],
                    (None, None),
                    None,
                )


class MaskedPPO(PPO):
    """PPO variant that removes numerically invalid transitions from updates."""

    def __init__(self, policy, storage: RolloutStorage, **kwargs) -> None:
        if policy.is_recurrent:
            raise ValueError("MaskedPPO currently supports feed-forward policies only")

        if not isinstance(storage, MaskedRolloutStorage):
            storage = MaskedRolloutStorage(
                storage.training_type,
                storage.num_envs,
                storage.num_transitions_per_env,
                storage.observations[0].clone(),
                storage.actions_shape,
                storage.device,
            )
        super().__init__(policy, storage, **kwargs)
        self.transition = MaskedRolloutStorage.Transition()

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict[str, Any],
    ) -> None:
        self.transition.valid = build_valid_transition_mask(
            self.storage.num_envs,
            extras,
            self.device,
        )
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs: TensorDict) -> None:
        storage = self.storage
        last_values = self.policy.evaluate(obs).detach()
        advantage = torch.zeros_like(last_values)

        for step in reversed(range(storage.num_transitions_per_env)):
            next_values = (
                last_values
                if step == storage.num_transitions_per_env - 1
                else storage.values[step + 1]
            )
            next_is_not_terminal = 1.0 - storage.dones[step].float()
            delta = (
                storage.rewards[step]
                + next_is_not_terminal * self.gamma * next_values
                - storage.values[step]
            )
            candidate_advantage = (
                delta
                + next_is_not_terminal * self.gamma * self.lam * advantage
            )
            advantage = torch.where(
                storage.valid[step],
                candidate_advantage,
                torch.zeros_like(candidate_advantage),
            )
            storage.returns[step] = torch.where(
                storage.valid[step],
                advantage + storage.values[step],
                storage.values[step],
            )

        storage.advantages = storage.returns - storage.values
        valid_advantages = storage.advantages[storage.valid]
        if valid_advantages.numel() == 0:
            raise RuntimeError("The rollout contains no valid PPO transitions")

        if not self.normalize_advantage_per_mini_batch:
            advantage_std = (
                valid_advantages.std()
                if valid_advantages.numel() > 1
                else torch.zeros((), device=valid_advantages.device)
            )
            normalized = (valid_advantages - valid_advantages.mean()) / (
                advantage_std + 1e-8
            )
            storage.advantages.zero_()
            storage.advantages[storage.valid] = normalized
        else:
            storage.advantages[~storage.valid] = 0.0
