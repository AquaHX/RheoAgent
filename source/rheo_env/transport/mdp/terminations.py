"""Termination conditions for container transport."""

import torch

from rheo_env.pouring.mdp.terminations import time_out
from .state import update_transport_state


def task_complete(env, all_x=None, all_used=None):
    if env.transport_state is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return env.transport_state.success


def fluid_spilled(env, all_x=None, all_used=None):
    if env.transport_state is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return env.transport_state.failure


def compute_terminations(env, termination_terms):
    terminated = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    truncated = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    batch_state = env._cached_rl_state or env.taichi_env.simulator.get_rl_state(
        device=env.device
    )
    all_x = batch_state.get("x")
    all_used = batch_state.get("used")
    if all_x is not None and all_used is not None:
        update_transport_state(env, all_x, all_used)

    functions = {
        "time_out": time_out,
        "task_complete": task_complete,
        "fluid_spilled": fluid_spilled,
    }
    for term_cfg in termination_terms.values():
        function = functions[term_cfg.func.__name__]
        result = function(env, all_x, all_used, **term_cfg.params)
        if term_cfg.time_out:
            truncated |= result
        else:
            terminated |= result
    return terminated.unsqueeze(1), truncated.unsqueeze(1)


__all__ = ["compute_terminations", "fluid_spilled", "task_complete", "time_out"]
