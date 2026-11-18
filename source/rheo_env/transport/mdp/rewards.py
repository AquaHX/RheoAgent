"""Transport-specific reward terms and batch dispatch."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from rheo.tensor_state import compatible_tensor_state
from rheo_env.pouring.mdp.rewards import compute_rewards as _pouring_compute_rewards

if TYPE_CHECKING:
    from rheo.env_base import RheoEnvBase


def target_distance_reward(
    env: "RheoEnvBase",
    env_id: int = 0,
    clip_reward: float = 1.0,
    debug: bool = False,
) -> float:
    """Reward progress of the transported cup toward the target cup."""
    body_positions = env.agent.effectors[0].get_latest_pos(device=env.device)
    rewards = compute_target_distance_reward_batch(
        env,
        body_positions,
        clip_reward=clip_reward,
        debug=debug,
    )
    return float(rewards[int(env_id)].item())


def compute_target_distance_reward_batch(
    env: "RheoEnvBase",
    body_positions: torch.Tensor,
    *,
    clip_reward: float = 1.0,
    debug: bool = False,
) -> torch.Tensor:
    """Return ``previous_distance - current_distance`` for each environment."""
    target_positions = torch.as_tensor(
        env._target_positions,
        dtype=body_positions.dtype,
        device=body_positions.device,
    )
    if target_positions.shape != body_positions.shape:
        raise ValueError(
            "transport target and body positions must have matching shapes, "
            f"got {tuple(target_positions.shape)} and {tuple(body_positions.shape)}"
        )

    current_distances = torch.linalg.vector_norm(
        target_positions - body_positions,
        dim=1,
    )
    previous_distances = compatible_tensor_state(
        getattr(env, "_transport_last_target_distance_batch", None),
        shape=current_distances.shape,
        reference=current_distances,
        dtype=current_distances.dtype,
    )
    rewards = torch.zeros_like(current_distances)
    if previous_distances is not None:
        valid = torch.isfinite(previous_distances) & torch.isfinite(current_distances)
        delta = previous_distances - current_distances
        rewards = torch.where(valid, delta, rewards)
        rewards = torch.nan_to_num(rewards).clamp(
            -float(clip_reward),
            float(clip_reward),
        )

    env._transport_last_target_distance_batch = current_distances.detach().clone()
    if debug:
        print(
            f"[transport_target_distance] distance={current_distances[:4].tolist()}, "
            f"rewards={rewards[:4].tolist()}"
        )
    return rewards


def spill_penalty(
    env: "RheoEnvBase",
    env_id: int = 0,
    threshold_y: float = 0.08,
    clip_penalty: float = 1.0,
    debug: bool = False,
) -> float:
    """Return the current fraction of active particles below the spill plane."""
    state = env.taichi_env.simulator.get_rl_state(env_ids=env_id, device=env.device)
    particles = state["x"][0]
    used = state["used"][0] > 0
    total = int(used.sum().item())
    if total == 0:
        return 0.0
    spilled = int(((particles[:, 1] < threshold_y) & used).sum().item())
    penalty = min(float(spilled) / float(total), float(clip_penalty))
    if debug and env_id == 0:
        print(f"[transport_spill] spilled={spilled}/{total}, penalty={penalty:.6f}")
    return penalty


def compute_spill_penalty_batch(
    env: "RheoEnvBase",
    all_x: torch.Tensor,
    all_used: torch.Tensor,
    *,
    threshold_y: float = 0.08,
    clip_penalty: float = 1.0,
    debug: bool = False,
) -> torch.Tensor:
    """Penalize only increases in the historical maximum spilled fraction."""
    if all_x is None or all_used is None:
        return torch.zeros(
            env.num_envs,
            dtype=torch.float32,
            device=env.device,
        )
    num_envs = all_x.shape[0]
    penalties = torch.zeros(num_envs, dtype=torch.float32, device=all_x.device)

    active = all_used > 0
    active_counts = active.sum(dim=1).to(dtype=torch.float32)
    spilled_counts = (
        active & (all_x[..., 1] < float(threshold_y))
    ).sum(dim=1).to(dtype=torch.float32)

    last_max = compatible_tensor_state(
        getattr(env, "_spill_max_count_batch", None),
        shape=spilled_counts.shape,
        reference=spilled_counts,
        dtype=spilled_counts.dtype,
    )
    if last_max is None:
        env._spill_max_count_batch = spilled_counts.clone()
        return penalties

    valid = (active_counts > 0) & ~torch.isnan(last_max)
    baseline = torch.where(valid, last_max, spilled_counts)
    current_max = torch.maximum(baseline, spilled_counts)
    new_spills = current_max - baseline
    penalties = torch.where(
        valid,
        new_spills / active_counts.clamp(min=1.0),
        torch.zeros_like(new_spills),
    )
    penalties = torch.nan_to_num(penalties, nan=0.0).clamp(0.0, float(clip_penalty))
    env._spill_max_count_batch = current_max.clone()

    if debug:
        print(
            f"[transport_spill_batch] spilled={spilled_counts[:4].tolist()}, "
            f"max={current_max[:4].tolist()}, penalties={penalties[:4].tolist()}"
        )
    return penalties


def compute_rewards(env: "RheoEnvBase", reward_terms: dict) -> torch.Tensor:
    """Compute shared terms plus Transport's distance reward and spill penalty."""
    distance_terms = {
        name: term for name, term in reward_terms.items()
        if term.func.__name__ == "target_distance_reward"
    }
    spill_terms = {
        name: term for name, term in reward_terms.items()
        if term.func.__name__ == "spill_penalty"
    }
    base_terms = {
        name: term for name, term in reward_terms.items()
        if term.func.__name__ not in {"target_distance_reward", "spill_penalty"}
    }
    rewards = _pouring_compute_rewards(env, base_terms)

    if distance_terms:
        body_positions = env.agent.effectors[0].get_latest_pos(device=env.device)
        for name, term_cfg in distance_terms.items():
            progress = compute_target_distance_reward_batch(
                env,
                body_positions,
                **term_cfg.params,
            )
            weighted = term_cfg.weight * progress
            rewards[:, 0] += weighted
            env._last_reward_terms_raw[name] = progress
            env._last_reward_terms_weighted[name] = weighted

    if spill_terms:
        batch_state = getattr(env, "_cached_rl_state", None)
        if batch_state is None:
            batch_state = env.taichi_env.simulator.get_rl_state(device=env.device)
        all_x = batch_state.get("x")
        all_used = batch_state.get("used")
        if all_x is None or all_used is None:
            return rewards

        for name, term_cfg in spill_terms.items():
            penalties = compute_spill_penalty_batch(
                env,
                all_x,
                all_used,
                **term_cfg.params,
            )
            weighted = term_cfg.weight * penalties
            rewards[:, 0] += weighted
            env._last_reward_terms_raw[name] = penalties
            env._last_reward_terms_weighted[name] = weighted
    return rewards


__all__ = [
    "compute_rewards",
    "compute_spill_penalty_batch",
    "compute_target_distance_reward_batch",
    "spill_penalty",
    "target_distance_reward",
]
