"""Vectorized runtime state for container transport."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


def decision_steps_for_seconds(env, seconds: float) -> int:
    """Convert a physical duration to a whole number of policy decisions."""
    simulator_step_time = float(env.cfg.simulator_step_time)
    control_dt = simulator_step_time * int(env.decimation)
    if control_dt <= 0.0:
        raise ValueError("transport control timestep must be positive")
    return max(1, int(math.ceil(float(seconds) / control_dt - 1e-9)))


@dataclass
class TransportBatchState:
    collection_rate: torch.Tensor
    success_hold_steps: torch.Tensor
    spill_hold_steps: torch.Tensor
    success: torch.Tensor
    failure: torch.Tensor

    @classmethod
    def create(cls, num_envs: int, *, device) -> "TransportBatchState":
        return cls(
            collection_rate=torch.zeros(num_envs, dtype=torch.float32, device=device),
            success_hold_steps=torch.zeros(num_envs, dtype=torch.long, device=device),
            spill_hold_steps=torch.zeros(num_envs, dtype=torch.long, device=device),
            success=torch.zeros(num_envs, dtype=torch.bool, device=device),
            failure=torch.zeros(num_envs, dtype=torch.bool, device=device),
        )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        index = slice(None) if env_ids is None else env_ids
        self.collection_rate[index] = 0.0
        self.success_hold_steps[index] = 0
        self.spill_hold_steps[index] = 0
        self.success[index] = False
        self.failure[index] = False


def update_transport_state(env, all_x, all_used) -> TransportBatchState:
    """Advance collection and spill hold timers for one policy decision."""
    state = env.transport_state
    if state is None or state.collection_rate.shape != (env.num_envs,):
        state = TransportBatchState.create(env.num_envs, device=all_x.device)
        env.transport_state = state

    active = all_used > 0
    active_counts = active.sum(dim=1).to(dtype=torch.float32)
    target_counts = env.region_manager.count_particles_inside_batch(all_x, all_used)
    state.collection_rate = torch.where(
        active_counts > 0,
        target_counts.to(dtype=torch.float32) / active_counts,
        torch.zeros_like(active_counts),
    )

    task_cfg = env.cfg.task
    live = ~(state.success | state.failure)
    collection_satisfied = state.collection_rate >= float(task_cfg.collection_threshold)
    state.success_hold_steps = torch.where(
        live & collection_satisfied,
        state.success_hold_steps + 1,
        torch.where(live, torch.zeros_like(state.success_hold_steps), state.success_hold_steps),
    )

    particle_y = all_x[..., 1]
    any_particle_at_or_above_threshold = (
        active & (particle_y >= float(task_cfg.spill_height_threshold))
    ).any(dim=1)
    all_spilled = ~any_particle_at_or_above_threshold
    state.spill_hold_steps = torch.where(
        live & all_spilled,
        state.spill_hold_steps + 1,
        torch.where(live, torch.zeros_like(state.spill_hold_steps), state.spill_hold_steps),
    )

    success_steps = decision_steps_for_seconds(env, task_cfg.success_hold_seconds)
    spill_steps = decision_steps_for_seconds(env, task_cfg.spill_hold_seconds)
    state.success |= live & (state.success_hold_steps >= success_steps)
    state.failure |= live & ~state.success & (state.spill_hold_steps >= spill_steps)
    return state


__all__ = [
    "TransportBatchState",
    "decision_steps_for_seconds",
    "update_transport_state",
]
