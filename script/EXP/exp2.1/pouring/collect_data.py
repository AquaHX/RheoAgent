#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combined Sensitivity Analysis
==============================

敏感性分析脚本，支持多种模型的对比测试：
- Oracle Model (有全部5个物理参数输入): 运行 Real vs Blind Param 测试
- Blind All Model (无物理参数输入): 运行 Blind Model 测试
- Blind X Model (排除单个参数，4个输入): 运行对应参数的 Blind 测试
- Only X Model (只保留单个参数): 与 ``train.py --no_physics_obs <其余4个键>`` 一致

采集结果可交给 plot_collection_rate.py，按可用模型绘制以下曲线:
1. Real (蓝色): Oracle 模型看到真实参数
2. Blind Param (红色): Oracle 模型看到固定参数值 (perception blind)
3. Blind All Model (绿色): 无物理参数输入的模型
4. Blind X Model (紫色): 排除该参数的4输入模型 (如果提供)

各消融模型均保留 5 维物性 observation 尾部，被排除的列置零。

Usage:
    python script/EXP/exp2.1/pouring/collect_data.py \
        --oracle logs/.../oracle_model.pt \
        --blind_all logs/.../blind_all_model.pt \
        --blind_mu logs/.../blind_mu_model.pt \
        --blind_rho logs/.../blind_rho_model.pt \
        --blind_yield_stress logs/.../blind_ys_model.pt \
        --blind_flow_index logs/.../blind_fi_model.pt \
        --blind_slip_length logs/.../blind_slip_length_model.pt \
        --only_flow_index logs/.../only_fi.pt \
        --num_samples 256 --headless

    # 只保留 flow_index（训练: --no_physics_obs mu rho yield_stress slip_length）
    python collect_data.py --only_flow_index logs/.../model.pt --num_samples 256 --headless

Parameters:
    - mu (viscosity): read from PouringEnvCfg, log-uniform
    - rho (density): read from PouringEnvCfg, linear
    - yield_stress: read from PouringEnvCfg, linear
    - flow_index: read from PouringEnvCfg, linear
    - slip_length b: loaded from PouringEnvCfg (currently [0.0, 0.1] m)
"""

from __future__ import annotations

import argparse
import os
import sys
import numpy as np
import torch
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

# Add source to path
_script_dir = Path(__file__).resolve().parent
_project_root = _script_dir.parents[3]
if str(_project_root / "source") not in sys.path:
    sys.path.insert(0, str(_project_root / "source"))
if str(_project_root / "script" / "RL" / "ppo") not in sys.path:
    sys.path.insert(0, str(_project_root / "script" / "RL" / "ppo"))
if str(_script_dir) not in sys.path:
    sys.path.insert(0, str(_script_dir))
sys.path.insert(0, str(_project_root / "script/EXP/common"))
from initial_state_panel import repeated_panel, save_plan

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

from tqdm import tqdm
from rheo.utils.physics_normalization import (
    PHYSICS_PARAMETER_NAMES,
    get_mu_log_scale,
    get_physics_midpoints,
    get_physics_parameter_ranges,
    normalize_physics_numpy,
)
from rheo_env.pouring import PouringEnvCfg
from pour_parameter_utils import (
    PARAM_NAMES,
    WALL_PARAMETER,
    analysis_parameter_config,
)
from evaluation_positions import generate_paired_positions
from result_npz import (
    PARAMETER_NAMES as RESULT_PARAMETER_NAMES,
    save_condition_result,
    save_single_result,
)


# ==================== Parameter Configuration ====================
_PHYSICS_CFG = PouringEnvCfg()
_PHYSICS_RANGES = get_physics_parameter_ranges(_PHYSICS_CFG)
_PHYSICS_INDEX = {name: index for index, name in enumerate(PHYSICS_PARAMETER_NAMES)}
_PARAM_CONFIG = analysis_parameter_config(_PHYSICS_CFG)

PARAM_CONFIG = {
    "mu": {
        "range": _PHYSICS_RANGES["mu"],
        "log_scale": get_mu_log_scale(_PHYSICS_CFG),
        "obs_index": -4,
        "unit": "Pa·s",
        "display_name": "Viscosity μ",
        "blind_col": "blind_mu_ratio",
    },
    "rho": {
        "range": _PHYSICS_RANGES["rho"],
        "log_scale": False,
        "obs_index": -5,
        "unit": "kg/m³",
        "display_name": "Density ρ",
        "blind_col": "blind_rho_ratio",
    },
    "yield_stress": {
        "range": _PHYSICS_RANGES["yield_stress"],
        "log_scale": False,
        "obs_index": -3,
        "unit": "Pa",
        "display_name": "Yield Stress τ_y",
        "blind_col": "blind_yield_stress_ratio",
    },
    "flow_index": {
        "range": _PHYSICS_RANGES["flow_index"],
        "log_scale": False,
        "obs_index": -2,
        "unit": "",
        "display_name": "Flow Index n",
        "blind_col": "blind_flow_index_ratio",
    },
    "slip_length": {
        "range": _PARAM_CONFIG["slip_length"]["range"],
        "log_scale": _PARAM_CONFIG["slip_length"]["log_scale"],
        "obs_index": -1,
        "unit": "m",
        "display_name": "Wall slip length b",
        "blind_col": "blind_slip_length_ratio",
    },
}

# Environment indices for oracle model (6 envs per sample)
ENV_REAL = 0
ENV_BLIND_MU = 1
ENV_BLIND_RHO = 2
ENV_BLIND_YIELD_STRESS = 3
ENV_BLIND_FLOW_INDEX = 4
ENV_BLIND_SLIP_LENGTH = 5
NUM_ENVS_PER_SAMPLE = 6

PARAM_NAMES = list(PARAM_NAMES)
if tuple(PARAM_NAMES) != RESULT_PARAMETER_NAMES:
    raise RuntimeError(
        f"Sensitivity parameter order {tuple(PARAM_NAMES)} does not match "
        f"result NPZ schema {RESULT_PARAMETER_NAMES}"
    )
BLIND_ENV_MAP = {
    "mu": ENV_BLIND_MU,
    "rho": ENV_BLIND_RHO,
    "yield_stress": ENV_BLIND_YIELD_STRESS,
    "flow_index": ENV_BLIND_FLOW_INDEX,
    "slip_length": ENV_BLIND_SLIP_LENGTH,
}

# 科研配色方案 (ColorBrewer + Nature 风格)
COLORS = {
    'real': '#2166AC',        # 深蓝 - Real (Oracle sees true)
    'blind_param': '#D6604D', # 砖红 - Blind Param (Oracle sees fixed)
    'blind_all': '#1B9E77',   # 青绿 - Blind All Model
    'blind_x': '#7570B3',     # 紫色 - Blind X Model (4 inputs)
}


def parse_args():
    parser = argparse.ArgumentParser(description="Combined sensitivity analysis for multiple models")
    
    # Optional: Oracle model (no longer required)
    parser.add_argument("--oracle", type=str, default=None,
                        help="Checkpoint path for oracle model (with all 5 physics params input)")
    
    # Oracle perception blind test (only used with --oracle)
    parser.add_argument("--wrong", action="store_true",
                        help="Enable Oracle Blind Param tests (perception blind: oracle sees wrong param values)")
    
    # Optional: Blind models
    parser.add_argument("--blind_all", type=str, default=None,
                        help="Checkpoint path for blind_all model (no physics params input)")
    parser.add_argument("--blind_mu", type=str, default=None,
                        help="Checkpoint path for blind_mu model (4 inputs, excluding mu)")
    parser.add_argument("--blind_rho", type=str, default=None,
                        help="Checkpoint path for blind_rho model (4 inputs, excluding rho)")
    parser.add_argument("--blind_yield_stress", type=str, default=None,
                        help="Checkpoint path for blind_yield_stress model (4 inputs, excluding yield_stress)")
    parser.add_argument("--blind_flow_index", type=str, default=None,
                        help="Checkpoint path for blind_flow_index model (4 inputs, excluding flow_index)")
    parser.add_argument("--blind_slip_length", "--blind_friction", dest="blind_slip_length", type=str, default=None,
                        help="Checkpoint path for blind_slip_length model (4 inputs, excluding wall slip length). "
                             "--blind_friction is a legacy alias.")

    # Only-one-param models (physics_dim=1): train 时 ``--no_physics_obs`` 列出要排除的另外 4 个键
    parser.add_argument("--only_mu", type=str, default=None,
                        help="Checkpoint: obs 仅保留 mu（排除 rho,yield_stress,flow_index,slip_length）")
    parser.add_argument("--only_rho", type=str, default=None,
                        help="Checkpoint: obs 仅保留 rho")
    parser.add_argument("--only_yield_stress", type=str, default=None,
                        help="Checkpoint: obs 仅保留 yield_stress")
    parser.add_argument("--only_flow_index", type=str, default=None,
                        help="Checkpoint: obs 仅保留 flow_index")
    parser.add_argument("--only_slip_length", "--only_friction", dest="only_slip_length", type=str, default=None,
                        help="Checkpoint: obs 仅保留 wall slip length; --only_friction is a legacy alias")
    
    # Experiment settings
    parser.add_argument("--num_samples", type=int, default=256,
                        help="SALib Sobol base size N; with D=5 and no second-order terms, "
                             "the evaluator runs N*(D+2)=7N parameter rows.")
    parser.add_argument("--num_envs", type=int, default=60,
                        help="Number of parallel environments (default: 60)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--material-panel", help="Fixed K x 5 NPZ; enables crossed initial-state evaluation, not Sobol sampling")
    parser.add_argument("--initial-state-repeats", type=int, default=32)
    parser.add_argument("--initial-state-seed", type=int, default=31415)
    parser.add_argument(
        "--paired_random_positions",
        action="store_true",
        help=(
            "Randomize cup positions once per Saltelli base group and reuse the "
            "same pair for its 7 material rows and across all evaluated models."
        ),
    )
    parser.add_argument("--headless", action="store_true", help="Headless mode")
    parser.add_argument("--blind_percentile", type=float, nargs='+', default=[50.0],
                        help="Percentile(s) for blind parameter values (0-100). Can specify multiple values, e.g. --blind_percentile 10 20 30 50")
    parser.add_argument("--record_reward_debug", action="store_true",
                        help="Add reward-alignment diagnostic arrays to result NPZs")
    parser.add_argument("--stochastic_eval", action="store_true",
                        help="Evaluate with stochastic training action sampling policy.act() instead of deterministic act_inference().")
    parser.add_argument("--speed_scale", type=float, default=1.0,
                        help="Action scale multiplier used during training (default: 1.0).")
    parser.add_argument("--film", action="store_true",
                        help="Checkpoint was trained with FiLM physics fusion.")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory")
    return parser.parse_args()


def normalize_param(value: float, param_name: str) -> float:
    """Normalize parameter value for observation."""
    index = _PHYSICS_INDEX["friction" if param_name == WALL_PARAMETER else param_name]
    values = get_physics_midpoints(_PHYSICS_CFG)
    values[index] = value
    return float(normalize_physics_numpy(values, cfg=_PHYSICS_CFG)[index])


def get_blind_value(param_name: str, percentile: float) -> float:
    """Get blind value at given percentile within parameter range."""
    config = PARAM_CONFIG[param_name]
    low, high = config["range"]
    
    if config["log_scale"]:
        log_low = np.log10(low)
        log_high = np.log10(high)
        log_value = log_low + (log_high - log_low) * (percentile / 100.0)
        return 10.0 ** log_value
    else:
        return low + (high - low) * (percentile / 100.0)


def generate_sobol_samples(n_samples: int, seed: int = 42) -> np.ndarray:
    """Generate Sobol samples covering the 5D parameter space."""
    try:
        from SALib.sample import sobol as sobol_sampler
    except ImportError:
        print("[ERROR] SALib not installed. Please install with: pip install SALib")
        sys.exit(1)
    
    bounds = []
    for name in PARAM_NAMES:
        low, high = PARAM_CONFIG[name]["range"]
        if PARAM_CONFIG[name]["log_scale"]:
            if low <= 0.0:
                raise ValueError(f"Log-scale range for {name} must be positive: {(low, high)}")
            bounds.append([np.log10(low), np.log10(high)])
        else:
            bounds.append([low, high])

    problem = {
        'num_vars': 5,
        'names': list(PARAM_NAMES),
        'bounds': bounds,
    }
    
    samples = sobol_sampler.sample(problem, n_samples, calc_second_order=False, seed=seed)
    for index, name in enumerate(PARAM_NAMES):
        if PARAM_CONFIG[name]["log_scale"]:
            samples[:, index] = 10.0 ** samples[:, index]
    
    return samples.astype(np.float32)


def set_physics_params_batch(env, params: Dict[str, np.ndarray]):
    """Set physics parameters for all environments."""
    unwrapped = env.unwrapped
    taichi_env = unwrapped.taichi_env
    simulator = taichi_env.simulator
    num_envs = unwrapped.num_envs
    
    env_ids = np.arange(num_envs, dtype=np.int32)
    
    simulator.set_physical_props(
        env_ids=env_ids,
        rho=params["rho"],
        mu=params["mu"],
        yield_stress=params["yield_stress"],
        flow_index=params["flow_index"],
    )
    
    wall_model = getattr(
        getattr(unwrapped.cfg, "actions", None),
        "kinematic_boundary_friction_model",
        "coulomb",
    )
    if wall_model == "hb_wall_traction":
        simulator.set_slip_length(env_ids=env_ids, slip_length=params[WALL_PARAMETER])
    else:
        raise RuntimeError(
            "Pouring sensitivity evaluation requires "
            "kinematic_boundary_friction_model='hb_wall_traction'; "
            "the fifth parameter is wall slip length."
        )


def set_physics_params_for_lanes(
    env,
    lane_ids: np.ndarray,
    samples: np.ndarray,
) -> None:
    """Assign Sobol physics rows to selected vector-environment lanes."""
    lane_ids = np.asarray(lane_ids, dtype=np.int32).reshape(-1)
    samples = np.asarray(samples, dtype=np.float32)
    if lane_ids.size == 0:
        return
    if samples.shape != (lane_ids.size, len(PARAM_NAMES)):
        raise ValueError(
            f"samples must have shape {(lane_ids.size, len(PARAM_NAMES))}, "
            f"got {samples.shape}"
        )

    unwrapped = env.unwrapped
    simulator = unwrapped.taichi_env.simulator
    simulator.set_physical_props(
        env_ids=lane_ids,
        rho=samples[:, 1],
        mu=samples[:, 0],
        yield_stress=samples[:, 2],
        flow_index=samples[:, 3],
    )

    wall_model = getattr(
        getattr(unwrapped.cfg, "actions", None),
        "kinematic_boundary_friction_model",
        "coulomb",
    )
    if wall_model != "hb_wall_traction":
        raise RuntimeError(
            "Pouring sensitivity evaluation requires "
            "kinematic_boundary_friction_model='hb_wall_traction'; "
            "the fifth parameter is wall slip length."
        )
    simulator.set_slip_length(env_ids=lane_ids, slip_length=samples[:, 4])


def refresh_physics_observations(env, obs, lane_ids: np.ndarray) -> None:
    """Refresh only physics-tail values after assigning a reset lane new props."""
    lane_ids = np.asarray(lane_ids, dtype=np.int64).reshape(-1)
    if lane_ids.size == 0:
        return
    policy_obs = obs["policy"]
    lane_ids_t = torch.as_tensor(lane_ids, dtype=torch.long, device=policy_obs.device)
    physics = env.unwrapped._get_physics_params()
    physics_names = tuple(env.unwrapped._physics_param_names)
    physics_columns = {name: column for column, name in enumerate(physics_names)}
    missing = set(PARAM_NAMES).difference(physics_columns)
    if missing:
        raise RuntimeError(
            f"environment physics observations are missing parameters: {sorted(missing)}"
        )
    for name in PARAM_NAMES:
        policy_obs[lane_ids_t, PARAM_CONFIG[name]["obs_index"]] = physics[
            lane_ids_t, physics_columns[name]
        ]


def refresh_observations_for_lanes(env, obs, lane_ids: np.ndarray) -> None:
    """Refresh full observations after replacing positions on reset lanes."""
    lane_ids = np.asarray(lane_ids, dtype=np.int64).reshape(-1)
    if lane_ids.size == 0:
        return
    refreshed = env.get_observations()
    lane_ids_t = torch.as_tensor(
        lane_ids, dtype=torch.long, device=obs["policy"].device
    )
    for key in refreshed.keys():
        if key not in obs:
            raise RuntimeError(f"refreshed observation contains unknown key: {key}")
        obs[key][lane_ids_t] = refreshed[key][lane_ids_t]


def apply_training_options(cfg, args) -> None:
    """Apply environment options that must match checkpoint training."""
    # The evaluation scheduler owns cup positions. With no position plan this
    # preserves the configured fixed pose; paired plans are applied after reset.
    cfg.scene.randomize_target_pos = False
    cfg.actions.randomize_agent_pos = False
    if args.speed_scale != 1.0:
        cfg.actions.action_scale_v = tuple(
            value * args.speed_scale for value in cfg.actions.action_scale_v
        )


def apply_policy_options(agent_cfg, args) -> None:
    agent_cfg.policy.use_film = bool(args.film)


def enable_done_collection_rate_cache(env) -> None:
    """Enable pre-reset final-rate cache needed by collect_data final metrics."""
    setattr(env.unwrapped, "_cache_done_collection_rates_enabled", True)


def compute_ratios_batch(env) -> np.ndarray:
    """Compute particle ratios for all environments using region manager."""
    unwrapped = env.unwrapped
    num_envs = unwrapped.num_envs
    
    if hasattr(unwrapped, 'region_manager') and unwrapped.region_manager is not None:
        taichi_env = unwrapped.taichi_env
        simulator = taichi_env.simulator

        all_x_np = simulator.get_x()
        all_used_np = simulator.get_used()

        all_x = torch.from_numpy(all_x_np).float().cuda()
        all_used = torch.from_numpy(all_used_np).int().cuda()

        counts_inside = unwrapped.region_manager.count_particles_inside_batch(all_x, all_used)
        total_particles = (all_used > 0).sum(dim=1).float()
        
        ratios = torch.where(
            total_particles > 0,
            counts_inside.float() / total_particles,
            torch.zeros_like(counts_inside, dtype=torch.float32)
        )
        
        return ratios.cpu().numpy()
    else:
        from rheo_env.pouring.mdp.rewards import compute_target_particle_ratio
        print("[WARNING] region_manager not available, using legacy computation")
        ratios = np.zeros(num_envs, dtype=np.float32)
        for i in range(num_envs):
            ratios[i] = compute_target_particle_ratio(unwrapped, env_id=i)
        return ratios


def apply_done_final_ratios(env, final_ratios: np.ndarray, dones_np: np.ndarray) -> None:
    """Fill final ratios for done envs from the pre-reset cache.

    RheoEnvBase resets done envs inside ``step()``, so computing particle ratios
    after ``step()`` would read the next episode's initial state. The env caches
    done collection rates immediately before reset; use that cache when present.
    """
    done_indices = np.flatnonzero(dones_np)
    if done_indices.size == 0:
        return

    cached = getattr(env.unwrapped, "_last_done_collection_rates", {}) or {}
    missing = [int(env_id) for env_id in done_indices if int(env_id) not in cached]
    if missing:
        cache_error = getattr(env.unwrapped, "_last_done_collection_rates_error", None)
        raise RuntimeError(
            "Missing pre-reset terminal collection rates for envs "
            f"{missing}; refusing to write approximate sensitivity results. "
            f"Cache error: {cache_error or 'none reported'}"
        )
    for env_id in done_indices:
        final_ratios[env_id] = float(cached[int(env_id)])


def _reward_to_numpy(reward, num_envs: int) -> np.ndarray:
    """Convert env reward tensor/array to flat float32 numpy."""
    if isinstance(reward, torch.Tensor):
        arr = reward.detach().cpu().numpy()
    else:
        arr = np.asarray(reward)
    return arr.reshape(num_envs, -1)[:, 0].astype(np.float32)


def _empty_reward_debug(num_envs: int) -> Dict[str, np.ndarray]:
    return {
        "episode_reward_sum": np.zeros(num_envs, dtype=np.float32),
        "first_reward_baseline_ratio": np.full(num_envs, np.nan, dtype=np.float32),
    }


def _finalize_reward_debug(
    reward_debug: Optional[Dict[str, np.ndarray]],
    final_ratios: np.ndarray,
) -> Dict[str, np.ndarray]:
    if reward_debug is None:
        return {}
    baseline = reward_debug["first_reward_baseline_ratio"]
    delta = final_ratios.astype(np.float32) - baseline
    return {
        "episode_reward_sum": reward_debug["episode_reward_sum"],
        "first_reward_baseline_ratio": baseline,
        "final_minus_baseline_ratio": delta,
        "reward_proxy_50x_delta": 50.0 * delta,
    }


def _add_reward_debug_fields(
    result: dict,
    reward_debug: Dict[str, np.ndarray],
    env_idx: int,
    *,
    prefix: str = "",
) -> None:
    for key, values in reward_debug.items():
        result[f"{prefix}{key}"] = float(values[env_idx])


def select_eval_policy(runner, *, stochastic_eval: bool, device):
    """Return deterministic inference policy or stochastic training-style policy."""
    if stochastic_eval:
        runner.train_mode()
        runner.alg.policy.to(device)
        return runner.alg.policy.act
    return runner.get_inference_policy(device=device)


def _ratio_to_percent_scalar(r: float) -> float:
    return float(r * 100.0) if r <= 1.5 else float(r)


def _record_invalid_episodes(
    extras: object,
    invalid_episodes: np.ndarray,
    already_done: np.ndarray,
) -> None:
    """Record numerical failures belonging to each env's first episode."""
    if not isinstance(extras, dict):
        return
    invalid_envs = extras.get("invalid_envs", ())
    for env_id in invalid_envs:
        index = int(env_id)
        if 0 <= index < invalid_episodes.size and not already_done[index]:
            invalid_episodes[index] = True


def _print_invalid_episode_summary(label: str, invalid_episodes: np.ndarray) -> None:
    invalid = np.asarray(invalid_episodes, dtype=bool).reshape(-1)
    print(
        f"[NUMERICAL VALIDITY] {label}: {int(invalid.sum())}/{invalid.size} "
        "invalid episodes (stored for diagnostics, excluded from metrics)"
    )


def run_batch_episode_oracle(
    env,
    policy,
    max_steps: int,
    blind_values_norm: Dict[str, float],
    record_curves: bool = True,
    record_reward_debug: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[List[float]], np.ndarray, Dict[str, np.ndarray]]:
    """Run one episode for oracle model (Real + Blind Param tests).

    返回 episode 结束时的当前收集率，而不是历史峰值。

    这与训练 reward / adaptive sampler 的口径一致：target_region_reward
    使用当前目标区域粒子数的增量，若粒子倒入后又漏出，会产生负增量；
    因此评估也应使用 final ratio，而不是 peak ratio。
    """
    obs = env.get_observations()
    num_envs = env.unwrapped.num_envs
    
    done_mask = np.zeros(num_envs, dtype=bool)
    invalid_episodes = np.zeros(num_envs, dtype=bool)
    episode_lengths = np.full(num_envs, max_steps, dtype=np.int32)
    final_ratios = compute_ratios_batch(env).astype(np.float32)
    traces: List[List[float]] = [[] for _ in range(num_envs)] if record_curves else []
    reward_debug = _empty_reward_debug(num_envs) if record_reward_debug else None
    
    for step in range(max_steps):
        current_ratios = compute_ratios_batch(env).astype(np.float32)
        final_ratios[~done_mask] = current_ratios[~done_mask]
        if record_curves:
            for i in range(num_envs):
                if not done_mask[i]:
                    traces[i].append(_ratio_to_percent_scalar(float(current_ratios[i])))
        
        modified_obs = obs.copy()
        policy_obs = modified_obs["policy"].clone()
        
        for param_name, env_idx in BLIND_ENV_MAP.items():
            obs_idx = PARAM_CONFIG[param_name]["obs_index"]
            for group_start in range(0, num_envs, NUM_ENVS_PER_SAMPLE):
                blind_env = group_start + env_idx
                if blind_env < num_envs:
                    policy_obs[blind_env, obs_idx] = blind_values_norm[param_name]
        
        modified_obs["policy"] = policy_obs
        actions = policy(modified_obs)
        
        obs, reward, dones, extras = env.step(actions)
        _record_invalid_episodes(extras, invalid_episodes, done_mask)
        if record_reward_debug:
            assert reward_debug is not None
            reward_np = _reward_to_numpy(reward, num_envs)
            reward_debug["episode_reward_sum"][~done_mask] += reward_np[~done_mask]

            # The first target_region_reward call only establishes its internal
            # last-count baseline. Capture the post-step ratio that becomes
            # that baseline, so final-baseline approximates reward/50.
            need_baseline = ~done_mask & np.isnan(reward_debug["first_reward_baseline_ratio"])
            if np.any(need_baseline):
                post_step_ratios = compute_ratios_batch(env).astype(np.float32)
                reward_debug["first_reward_baseline_ratio"][need_baseline] = post_step_ratios[need_baseline]
        
        if isinstance(dones, torch.Tensor):
            dones_np = dones.cpu().numpy().astype(bool)
        else:
            dones_np = np.asarray(dones, dtype=bool)
        
        newly_done = dones_np & (~done_mask)
        apply_done_final_ratios(env, final_ratios, newly_done)
        if np.any(newly_done):
            episode_lengths[newly_done] = step + 1
            if record_curves:
                for i in np.flatnonzero(newly_done):
                    traces[i].append(_ratio_to_percent_scalar(float(final_ratios[i])))
        done_mask |= dones_np

        if done_mask.all():
            break
    
    if not done_mask.all():
        current_ratios = compute_ratios_batch(env).astype(np.float32)
        final_ratios[~done_mask] = current_ratios[~done_mask]
        if record_curves:
            for i in range(num_envs):
                if not done_mask[i]:
                    traces[i].append(_ratio_to_percent_scalar(float(current_ratios[i])))
    
    return (
        final_ratios,
        episode_lengths,
        traces,
        invalid_episodes,
        _finalize_reward_debug(reward_debug, final_ratios),
    )


def run_batch_episode_simple(
    env,
    policy,
    max_steps: int,
    record_curves: bool = True,
    record_reward_debug: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[List[float]], np.ndarray, Dict[str, np.ndarray]]:
    """Run one episode for blind models (no observation modification).

    返回 episode 结束时的当前收集率，而不是历史峰值。

    这与训练 reward / adaptive sampler 的口径一致：target_region_reward
    使用当前目标区域粒子数的增量，若粒子倒入后又漏出，会产生负增量；
    因此评估也应使用 final ratio，而不是 peak ratio。
    """
    obs = env.get_observations()
    num_envs = env.unwrapped.num_envs
    
    done_mask = np.zeros(num_envs, dtype=bool)
    invalid_episodes = np.zeros(num_envs, dtype=bool)
    episode_lengths = np.full(num_envs, max_steps, dtype=np.int32)
    final_ratios = compute_ratios_batch(env).astype(np.float32)
    traces: List[List[float]] = [[] for _ in range(num_envs)] if record_curves else []
    reward_debug = _empty_reward_debug(num_envs) if record_reward_debug else None
    
    for step in range(max_steps):
        current_ratios = compute_ratios_batch(env).astype(np.float32)
        final_ratios[~done_mask] = current_ratios[~done_mask]
        if record_curves:
            for i in range(num_envs):
                if not done_mask[i]:
                    traces[i].append(_ratio_to_percent_scalar(float(current_ratios[i])))
        
        actions = policy(obs)
        obs, reward, dones, extras = env.step(actions)
        _record_invalid_episodes(extras, invalid_episodes, done_mask)
        if record_reward_debug:
            assert reward_debug is not None
            reward_np = _reward_to_numpy(reward, num_envs)
            reward_debug["episode_reward_sum"][~done_mask] += reward_np[~done_mask]

            need_baseline = ~done_mask & np.isnan(reward_debug["first_reward_baseline_ratio"])
            if np.any(need_baseline):
                post_step_ratios = compute_ratios_batch(env).astype(np.float32)
                reward_debug["first_reward_baseline_ratio"][need_baseline] = post_step_ratios[need_baseline]
        
        if isinstance(dones, torch.Tensor):
            dones_np = dones.cpu().numpy().astype(bool)
        else:
            dones_np = np.asarray(dones, dtype=bool)
        
        newly_done = dones_np & (~done_mask)
        apply_done_final_ratios(env, final_ratios, newly_done)
        if np.any(newly_done):
            episode_lengths[newly_done] = step + 1
            if record_curves:
                for i in np.flatnonzero(newly_done):
                    traces[i].append(_ratio_to_percent_scalar(float(final_ratios[i])))
        done_mask |= dones_np

        if done_mask.all():
            break
    
    if not done_mask.all():
        current_ratios = compute_ratios_batch(env).astype(np.float32)
        final_ratios[~done_mask] = current_ratios[~done_mask]
        if record_curves:
            for i in range(num_envs):
                if not done_mask[i]:
                    traces[i].append(_ratio_to_percent_scalar(float(current_ratios[i])))
    
    return (
        final_ratios,
        episode_lengths,
        traces,
        invalid_episodes,
        _finalize_reward_debug(reward_debug, final_ratios),
    )


def _policy_actions_for_conditions(
    obs,
    policy,
    lane_conditions: np.ndarray,
    blind_values_norm: Optional[Dict[str, float]],
):
    if blind_values_norm is None:
        return policy(obs)

    modified_obs = obs.copy()
    policy_obs = modified_obs["policy"].clone()
    for param_name, condition in BLIND_ENV_MAP.items():
        lanes = np.flatnonzero(lane_conditions == condition)
        if lanes.size == 0:
            continue
        lanes_t = torch.as_tensor(lanes, dtype=torch.long, device=policy_obs.device)
        policy_obs[lanes_t, PARAM_CONFIG[param_name]["obs_index"]] = (
            blind_values_norm[param_name]
        )
    modified_obs["policy"] = policy_obs
    return policy(modified_obs)


def _run_dynamic_episode_queue(
    env,
    policy,
    max_steps: int,
    sobol_samples: np.ndarray,
    *,
    description: str,
    condition_names: Tuple[str, ...] = ("real",),
    blind_values_norm: Optional[Dict[str, float]] = None,
    record_reward_debug: bool = False,
    position_plan: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    List[List[List[float]]],
    np.ndarray,
    Dict[str, np.ndarray],
]:
    """Continuously refill reset lanes with unevaluated Sobol rows."""
    samples = np.asarray(sobol_samples, dtype=np.float32)
    n_samples = len(samples)
    n_conditions = len(condition_names)
    num_envs = env.unwrapped.num_envs
    if n_samples == 0:
        raise ValueError("sobol_samples must not be empty")
    if n_conditions not in (1, NUM_ENVS_PER_SAMPLE):
        raise ValueError(f"unsupported condition count: {n_conditions}")
    if n_conditions > 1 and num_envs % n_conditions != 0:
        raise ValueError(
            f"num_envs={num_envs} must be divisible by {n_conditions} for wrong evaluation"
        )
    if position_plan is not None:
        agent_positions = np.asarray(position_plan[0], dtype=np.float32)
        target_positions = np.asarray(position_plan[1], dtype=np.float32)
        expected_shape = (n_samples, 3)
        if agent_positions.shape != expected_shape:
            raise ValueError(
                f"agent position plan must have shape {expected_shape}, "
                f"got {agent_positions.shape}"
            )
        if target_positions.shape != expected_shape:
            raise ValueError(
                f"target position plan must have shape {expected_shape}, "
                f"got {target_positions.shape}"
            )

    lane_conditions = (
        np.zeros(num_envs, dtype=np.int32)
        if n_conditions == 1
        else np.arange(num_envs, dtype=np.int32) % n_conditions
    )
    next_sample = np.zeros(n_conditions, dtype=np.int64)
    lane_sample = np.full(num_envs, -1, dtype=np.int64)
    lane_steps = np.zeros(num_envs, dtype=np.int32)
    lane_invalid = np.zeros(num_envs, dtype=bool)
    lane_reward_sum = np.zeros(num_envs, dtype=np.float32)
    lane_reward_baseline = np.full(num_envs, np.nan, dtype=np.float32)

    terminal_ratios = np.full((n_conditions, n_samples), np.nan, dtype=np.float32)
    episode_steps = np.zeros((n_conditions, n_samples), dtype=np.int32)
    invalid_episodes = np.zeros((n_conditions, n_samples), dtype=bool)
    traces: List[List[List[float]]] = [
        [[] for _ in range(n_samples)] for _ in range(n_conditions)
    ]
    debug_sum = np.zeros((n_conditions, n_samples), dtype=np.float32)
    debug_baseline = np.full((n_conditions, n_samples), np.nan, dtype=np.float32)

    def assign_waiting_tasks(candidate_lanes: np.ndarray) -> np.ndarray:
        assigned_lanes: List[int] = []
        assigned_samples: List[int] = []
        for lane in np.asarray(candidate_lanes, dtype=np.int64):
            condition = int(lane_conditions[lane])
            sample_id = int(next_sample[condition])
            if sample_id >= n_samples:
                continue
            next_sample[condition] += 1
            lane_sample[lane] = sample_id
            lane_steps[lane] = 0
            lane_invalid[lane] = False
            lane_reward_sum[lane] = 0.0
            lane_reward_baseline[lane] = np.nan
            assigned_lanes.append(int(lane))
            assigned_samples.append(sample_id)

        if not assigned_lanes:
            return np.asarray([], dtype=np.int64)
        lane_array = np.asarray(assigned_lanes, dtype=np.int64)
        sample_array = np.asarray(assigned_samples, dtype=np.int64)
        if position_plan is not None:
            env.unwrapped.set_episode_initial_positions(
                env_ids=lane_array.tolist(),
                agent_positions=agent_positions[sample_array],
                target_positions=target_positions[sample_array],
            )
        set_physics_params_for_lanes(env, lane_array, samples[sample_array])
        return lane_array

    env.reset()
    initial_lanes = assign_waiting_tasks(np.arange(num_envs, dtype=np.int64))
    obs = env.get_observations()
    if initial_lanes.size == 0:
        raise RuntimeError("dynamic scheduler failed to assign initial tasks")

    total_tasks = n_samples * n_conditions
    completed_tasks = 0
    pbar = tqdm(total=total_tasks, desc=description, ncols=80)
    try:
        while np.any(lane_sample >= 0):
            active = lane_sample >= 0
            current_ratios = compute_ratios_batch(env).astype(np.float32)
            for lane in np.flatnonzero(active):
                condition = int(lane_conditions[lane])
                sample_id = int(lane_sample[lane])
                traces[condition][sample_id].append(
                    _ratio_to_percent_scalar(float(current_ratios[lane]))
                )

            actions = _policy_actions_for_conditions(
                obs, policy, lane_conditions, blind_values_norm
            )
            inactive_lanes = np.flatnonzero(~active)
            if inactive_lanes.size:
                inactive_t = torch.as_tensor(
                    inactive_lanes, dtype=torch.long, device=actions.device
                )
                actions[inactive_t] = 0.0

            obs, reward, dones, extras = env.step(actions)
            lane_steps[active] += 1
            _record_invalid_episodes(extras, lane_invalid, ~active)

            reward_np = None
            if record_reward_debug:
                reward_np = _reward_to_numpy(reward, num_envs)
                lane_reward_sum[active] += reward_np[active]

            if isinstance(dones, torch.Tensor):
                dones_np = dones.detach().cpu().numpy().astype(bool)
            else:
                dones_np = np.asarray(dones, dtype=bool)
            finished = dones_np & active

            overdue = active & (~dones_np) & (lane_steps >= max_steps)
            if np.any(overdue):
                raise RuntimeError(
                    "active evaluation lanes reached max_steps without env done: "
                    f"{np.flatnonzero(overdue).tolist()}"
                )

            terminal_by_lane = current_ratios.copy()
            apply_done_final_ratios(env, terminal_by_lane, finished)

            if record_reward_debug:
                need_baseline = active & np.isnan(lane_reward_baseline)
                if np.any(need_baseline):
                    post_step_ratios = compute_ratios_batch(env).astype(np.float32)
                    post_step_ratios[finished] = terminal_by_lane[finished]
                    lane_reward_baseline[need_baseline] = post_step_ratios[need_baseline]

            finished_lanes = np.flatnonzero(finished)
            for lane in finished_lanes:
                condition = int(lane_conditions[lane])
                sample_id = int(lane_sample[lane])
                terminal = float(terminal_by_lane[lane])
                terminal_ratios[condition, sample_id] = terminal
                episode_steps[condition, sample_id] = int(lane_steps[lane])
                invalid_episodes[condition, sample_id] = bool(lane_invalid[lane])
                traces[condition][sample_id].append(_ratio_to_percent_scalar(terminal))
                if record_reward_debug:
                    debug_sum[condition, sample_id] = lane_reward_sum[lane]
                    debug_baseline[condition, sample_id] = lane_reward_baseline[lane]
                lane_sample[lane] = -1

            refilled_lanes = assign_waiting_tasks(finished_lanes)
            if refilled_lanes.size:
                if position_plan is None:
                    refresh_physics_observations(env, obs, refilled_lanes)
                else:
                    refresh_observations_for_lanes(env, obs, refilled_lanes)

            completed = int(finished_lanes.size)
            completed_tasks += completed
            pbar.update(completed)
    finally:
        pbar.close()

    if completed_tasks != total_tasks:
        raise RuntimeError(
            f"dynamic scheduler completed {completed_tasks}/{total_tasks} tasks"
        )
    if np.any(np.isnan(terminal_ratios) & ~invalid_episodes):
        missing = np.argwhere(np.isnan(terminal_ratios) & ~invalid_episodes).tolist()
        raise RuntimeError(f"missing terminal ratios for valid tasks: {missing[:10]}")
    for condition in range(n_conditions):
        for sample_id in range(n_samples):
            if len(traces[condition][sample_id]) != episode_steps[condition, sample_id] + 1:
                raise RuntimeError(
                    "trace length mismatch for "
                    f"condition={condition}, sample={sample_id}: "
                    f"{len(traces[condition][sample_id])} vs "
                    f"{episode_steps[condition, sample_id] + 1}"
                )

    reward_debug: Dict[str, np.ndarray] = {}
    if record_reward_debug:
        delta = terminal_ratios - debug_baseline
        reward_debug = {
            "episode_reward_sum": debug_sum,
            "first_reward_baseline_ratio": debug_baseline,
            "final_minus_baseline_ratio": delta,
            "reward_proxy_50x_delta": 50.0 * delta,
        }
    return terminal_ratios, episode_steps, traces, invalid_episodes, reward_debug


def run_dynamic_episodes_simple(
    env,
    policy,
    max_steps: int,
    sobol_samples: np.ndarray,
    *,
    description: str,
    record_reward_debug: bool = False,
    position_plan: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[List[float]], np.ndarray, Dict[str, np.ndarray]]:
    ratios, steps, traces, invalid, reward_debug = _run_dynamic_episode_queue(
        env,
        policy,
        max_steps,
        sobol_samples,
        description=description,
        record_reward_debug=record_reward_debug,
        position_plan=position_plan,
    )
    return (
        ratios[0],
        steps[0],
        traces[0],
        invalid[0],
        {name: values[0] for name, values in reward_debug.items()},
    )


def run_dynamic_episodes_oracle(
    env,
    policy,
    max_steps: int,
    sobol_samples: np.ndarray,
    blind_values_norm: Dict[str, float],
    *,
    description: str,
    record_reward_debug: bool = False,
    position_plan: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[List[float]], np.ndarray, Dict[str, np.ndarray]]:
    condition_names = ("real",) + tuple(f"blind_{name}" for name in PARAM_NAMES)
    ratios, steps, traces, invalid, reward_debug = _run_dynamic_episode_queue(
        env,
        policy,
        max_steps,
        sobol_samples,
        description=description,
        condition_names=condition_names,
        blind_values_norm=blind_values_norm,
        record_reward_debug=record_reward_debug,
        position_plan=position_plan,
    )
    interleaved_traces = [
        traces[condition][sample_id]
        for sample_id in range(len(sobol_samples))
        for condition in range(len(condition_names))
    ]
    return (
        ratios.T,
        steps.T,
        interleaved_traces,
        invalid.T,
        {name: values.T for name, values in reward_debug.items()},
    )


def plot_combined(
    df_oracle: pd.DataFrame,
    df_blind_all: Optional[pd.DataFrame],
    df_blind_x: Optional[pd.DataFrame],
    param_name: str,
    output_path: str,
):
    """绘制合并图：Real + Blind Param + Blind All + Blind X"""
    
    try:
        plt.style.use('seaborn-v0_8-paper')
    except OSError:
        try:
            plt.style.use('seaborn-paper')
        except OSError:
            pass
    
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'figure.figsize': (10, 6),
        'figure.dpi': 150,
        'savefig.dpi': 300,
    })
    
    config = PARAM_CONFIG[param_name]
    
    # 从 oracle 结果获取 Real 和 Blind Param
    true_values_oracle = df_oracle[param_name].values
    real_ratios = df_oracle['real_ratio'].values
    blind_param_ratios = df_oracle[config['blind_col']].values
    
    # 排序
    sorted_idx_oracle = np.argsort(true_values_oracle)
    true_sorted_oracle = true_values_oracle[sorted_idx_oracle]
    real_sorted = real_ratios[sorted_idx_oracle]
    blind_param_sorted = blind_param_ratios[sorted_idx_oracle]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 转换为百分比
    real_sorted_pct = real_sorted * 100
    blind_param_sorted_pct = blind_param_sorted * 100
    
    # 散点图 (透明度较低)
    ax.scatter(true_sorted_oracle, real_sorted_pct, c=COLORS['real'], alpha=0.15, s=12,
               edgecolors='none')
    ax.scatter(true_sorted_oracle, blind_param_sorted_pct, c=COLORS['blind_param'], alpha=0.15, s=12,
               edgecolors='none')
    
    # 趋势线 + 方差虚影
    window = max(len(true_sorted_oracle) // 20, 2)
    if window > 1:
        real_smooth = uniform_filter1d(real_sorted_pct, size=window)
        blind_param_smooth = uniform_filter1d(blind_param_sorted_pct, size=window)
        
        real_std = np.sqrt(np.maximum(0, uniform_filter1d((real_sorted_pct - real_smooth)**2, size=window)))
        blind_param_std = np.sqrt(np.maximum(0, uniform_filter1d((blind_param_sorted_pct - blind_param_smooth)**2, size=window)))
        
        ax.fill_between(true_sorted_oracle, real_smooth - real_std, real_smooth + real_std,
                        color=COLORS['real'], alpha=0.2, edgecolor='none')
        ax.fill_between(true_sorted_oracle, blind_param_smooth - blind_param_std, blind_param_smooth + blind_param_std,
                        color=COLORS['blind_param'], alpha=0.2, edgecolor='none')
        
        ax.plot(true_sorted_oracle, real_smooth, color=COLORS['real'], linewidth=2.5, 
                label='Oracle (sees true params)')
        ax.plot(true_sorted_oracle, blind_param_smooth, color=COLORS['blind_param'], linewidth=2.5,
                label=f'Oracle Blind {param_name} (sees fixed {param_name})')
    
    # Blind All Model (如果提供)
    if df_blind_all is not None:
        true_values_blind_all = df_blind_all[param_name].values
        blind_all_ratios = df_blind_all['ratio'].values
        
        sorted_idx_blind_all = np.argsort(true_values_blind_all)
        true_sorted_blind_all = true_values_blind_all[sorted_idx_blind_all]
        blind_all_sorted = blind_all_ratios[sorted_idx_blind_all]
        blind_all_sorted_pct = blind_all_sorted * 100
        
        ax.scatter(true_sorted_blind_all, blind_all_sorted_pct, c=COLORS['blind_all'], alpha=0.15, s=12,
                   edgecolors='none')
        
        if window > 1:
            blind_all_smooth = uniform_filter1d(blind_all_sorted_pct, size=window)
            blind_all_std = np.sqrt(np.maximum(0, uniform_filter1d((blind_all_sorted_pct - blind_all_smooth)**2, size=window)))
            
            ax.fill_between(true_sorted_blind_all, blind_all_smooth - blind_all_std, blind_all_smooth + blind_all_std,
                            color=COLORS['blind_all'], alpha=0.2, edgecolor='none')
            ax.plot(true_sorted_blind_all, blind_all_smooth, color=COLORS['blind_all'], linewidth=2.5,
                    label='Blind All Model (no physics input)')
    
    # Blind X Model (如果提供)
    if df_blind_x is not None:
        true_values_blind_x = df_blind_x[param_name].values
        blind_x_ratios = df_blind_x['ratio'].values
        
        sorted_idx_blind_x = np.argsort(true_values_blind_x)
        true_sorted_blind_x = true_values_blind_x[sorted_idx_blind_x]
        blind_x_sorted = blind_x_ratios[sorted_idx_blind_x]
        blind_x_sorted_pct = blind_x_sorted * 100
        
        ax.scatter(true_sorted_blind_x, blind_x_sorted_pct, c=COLORS['blind_x'], alpha=0.15, s=12,
                   edgecolors='none')
        
        if window > 1:
            blind_x_smooth = uniform_filter1d(blind_x_sorted_pct, size=window)
            blind_x_std = np.sqrt(np.maximum(0, uniform_filter1d((blind_x_sorted_pct - blind_x_smooth)**2, size=window)))
            
            ax.fill_between(true_sorted_blind_x, blind_x_smooth - blind_x_std, blind_x_smooth + blind_x_std,
                            color=COLORS['blind_x'], alpha=0.2, edgecolor='none')
            ax.plot(true_sorted_blind_x, blind_x_smooth, color=COLORS['blind_x'], linewidth=2.5,
                    label=f'Blind {param_name} Model (4 inputs)')
    
    if config["log_scale"]:
        ax.set_xscale('log')
    
    unit_str = f" {config['unit']}" if config['unit'] else ""
    ax.set_xlabel(f'True {config["display_name"]}{unit_str} {"[Log Scale]" if config["log_scale"] else ""}')
    ax.set_ylabel('Success Rate (%)')
    ax.set_ylim(80, 102)
    ax.set_yticks([80, 85, 90, 95, 100])
    ax.set_title(f'Policy Performance vs {config["display_name"]}', fontweight='bold', pad=15)
    ax.legend(loc='lower right', framealpha=0.95, edgecolor='gray')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # 材料参考标注
    if param_name == "mu":
        material_refs = [(0.001, 'Water'), (0.004, 'Blood'), (10, 'Yogurt'), (100, 'Honey')]
        for mu_val, name in material_refs:
            if config["range"][0] <= mu_val <= config["range"][1]:
                ax.annotate(name, xy=(mu_val, 82), ha='center', fontsize=8, color='#666666')
    elif param_name == "rho":
        material_refs = [(1000, 'Water'), (1050, 'Blood'), (1400, 'Honey')]
        for rho_val, name in material_refs:
            if config["range"][0] <= rho_val <= config["range"][1]:
                ax.annotate(name, xy=(rho_val, 82), ha='center', fontsize=8, color='#666666')
    elif param_name == "flow_index":
        material_refs = [(0.6, 'Yogurt'), (0.7, 'Honey'), (1.0, 'Water')]
        for fi_val, name in material_refs:
            if config["range"][0] <= fi_val <= config["range"][1]:
                ax.annotate(name, xy=(fi_val, 82), ha='center', fontsize=8, color='#666666')
    
    plt.tight_layout()
    fig.savefig(output_path.replace('.png', '.pdf'), format='pdf', bbox_inches='tight')
    fig.savefig(output_path, format='png', dpi=150, bbox_inches='tight')
    print(f"📊 Saved: {output_path}")
    plt.close(fig)


def main():
    args = parse_args()
    
    # Collect available blind_x checkpoints
    blind_x_checkpoints = {
        "mu": args.blind_mu,
        "rho": args.blind_rho,
        "yield_stress": args.blind_yield_stress,
        "flow_index": args.blind_flow_index,
        "slip_length": args.blind_slip_length,
    }
    available_blind_x = {k: v for k, v in blind_x_checkpoints.items() if v is not None}

    only_x_checkpoints = {
        "mu": args.only_mu,
        "rho": args.only_rho,
        "yield_stress": args.only_yield_stress,
        "flow_index": args.only_flow_index,
        "slip_length": args.only_slip_length,
    }
    available_only_x = {k: v for k, v in only_x_checkpoints.items() if v is not None}
    
    # Validate: at least one model must be provided
    has_any_model = (
        args.oracle is not None or
        args.blind_all is not None or
        len(available_blind_x) > 0 or
        len(available_only_x) > 0
    )
    if not has_any_model:
        print("[ERROR] At least one model checkpoint must be provided!")
        print("  --oracle <path>           : Oracle model (5 physics params)")
        print("  --blind_all <path>        : Blind all model (0 physics params)")
        print("  --blind_mu <path>         : Blind mu model (4 params)")
        print("  --blind_rho <path>        : Blind rho model (4 params)")
        print("  --blind_yield_stress <path>: Blind yield_stress model (4 params)")
        print("  --blind_flow_index <path> : Blind flow_index model (4 params)")
        print("  --blind_slip_length <path>: Blind wall slip length model (4 params)")
        print("  --only_mu / --only_rho / ... : Only-one-param models (1 physics dim)")
        sys.exit(1)
    
    # Parse blind percentiles (support multiple values)
    blind_percentiles = args.blind_percentile  # Already a list due to nargs='+'
    
    # Output directory structure:
    # output_dir/
    #   oracle/           <- Oracle Real results
    #   wrong/            <- Oracle Blind Param results (if --wrong)
    #     p10/            <- percentile 10
    #     p20/            <- percentile 20
    #     ...
    #   blind_all/        <- Blind All Model results
    #   blind_mu/         <- Blind mu Model results
    #   ...
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(f"outputs/sensitivity_analysis_{timestamp}")
    if args.material_panel and output_dir.exists():
        raise FileExistsError(f"initial-state output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Flat directory structure: all expanded result NPZs live in output_dir.
    
    print(f"\n{'='*70}")
    print("Combined Sensitivity Analysis")
    print(f"{'='*70}")
    print(f"Oracle Model: {args.oracle or '(not provided)'}")
    print(f"Oracle Blind Param (--wrong): {'Enabled' if args.wrong else 'Disabled'}")
    if args.wrong:
        print(f"  Blind percentiles: {blind_percentiles}")
    print(f"Blind All Model: {args.blind_all or '(not provided)'}")
    for name in PARAM_NAMES:
        ckpt = blind_x_checkpoints[name]
        print(f"Blind {name} Model: {ckpt or '(not provided)'}")
    for name in PARAM_NAMES:
        ckpt = only_x_checkpoints[name]
        print(f"Only {name} Model: {ckpt or '(not provided)'}")
    print(f"\nNum envs: {args.num_envs}")
    print(f"Sobol base size: {args.num_samples} (expected rows: {args.num_samples * 7})")
    position_mode = (
        "paired random (one pair per 7-row Saltelli group)"
        if args.paired_random_positions
        else "fixed configured positions"
    )
    print(f"Cup positions: {position_mode}")
    print(f"Reward debug columns: {'Enabled' if args.record_reward_debug else 'Disabled'}")
    print(f"Action mode: {'stochastic policy.act()' if args.stochastic_eval else 'deterministic act_inference()'}")
    print(f"Speed scale: {args.speed_scale}x")
    print(f"Physics fusion: {'FiLM' if args.film else 'Concat'}")
    print(f"\nOutput: {output_dir}")
    print(f"{'='*70}\n")
    
    # Import after args parsing to avoid slow startup
    from rheo import init_taichi
    from rheo.utils.misc import set_random_seed, set_headless_mode
    from rheo_env.rsl_rl_wrapper import RslRlVecEnvWrapper
    from rheo_env.pouring.models import VisualActorCritic
    from rheo_env.pouring.agents.rsl_rl_ppo_cfg import PouringPPORunnerCfg, RslRlPpoActorCriticCfg
    
    if args.headless:
        set_headless_mode(True)
    
    set_random_seed(args.seed)
    
    # Generate Sobol samples
    print("[INFO] Generating Sobol samples...")
    if args.material_panel:
        sobol_samples, material_ids, state_ids = repeated_panel(
            args.material_panel, args.initial_state_repeats, PARAM_CONFIG)
        args.paired_random_positions = True
    else:
        sobol_samples = generate_sobol_samples(args.num_samples, seed=args.seed)
    actual_samples = len(sobol_samples)
    print(f"[INFO] Generated {actual_samples} {'initial-state panel' if args.material_panel else 'Sobol'} rows")
    position_plan: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if args.paired_random_positions:
        rows_per_group = len(np.unique(material_ids)) if args.material_panel else len(PARAM_NAMES) + 2
        position_plan = generate_paired_positions(
            base_sample_count=args.initial_state_repeats if args.material_panel else args.num_samples,
            rows_per_group=rows_per_group,
            seed=args.initial_state_seed if args.material_panel else args.seed,
            agent_x_range=tuple(_PHYSICS_CFG.actions.agent_pos_range_x),
            agent_y_range=tuple(_PHYSICS_CFG.actions.agent_pos_range_y),
            agent_z_range=tuple(_PHYSICS_CFG.actions.agent_pos_range_z),
            target_x_range=tuple(_PHYSICS_CFG.scene.target_pos_range_x),
            target_y=float(_PHYSICS_CFG.scene.target_pos_range_y),
            target_z_range=tuple(_PHYSICS_CFG.scene.target_pos_range_z),
        )
        if len(position_plan[0]) != actual_samples:
            raise RuntimeError(
                "paired position plan does not match generated Sobol rows: "
                f"{len(position_plan[0])} vs {actual_samples}"
            )
        position_path = output_dir / "evaluation_positions.npz"
        np.savez_compressed(
            position_path,
            agent_positions=position_plan[0],
            target_positions=position_plan[1],
            saltelli_group_ids=np.arange(actual_samples, dtype=np.int32)
            // rows_per_group,
            rows_per_group=np.int32(rows_per_group),
            seed=np.int64(args.initial_state_seed if args.material_panel else args.seed),
            sampling_design=np.asarray("initial_state_repeats" if args.material_panel else "saltelli"),
        )
        if args.material_panel:
            position_mode = "paired random positions crossed with fixed material panel"
            save_plan(output_dir, args.material_panel, sobol_samples, material_ids,
                      state_ids, args.initial_state_seed,
                      agent_positions=position_plan[0], target_positions=position_plan[1])
        print(
            f"[Positions] Generated {args.num_samples} paired random position "
            f"groups and saved row mapping to {position_path}"
        )
    print("[Physics Space] Loaded from PouringEnvCfg:")
    for name in PARAM_NAMES:
        config = PARAM_CONFIG[name]
        scale = "log" if config["log_scale"] else "linear"
        unit = f" {config['unit']}" if config["unit"] else ""
        print(f"  - {name}: {config['range']}{unit}, {scale}")
    
    # ==================== Phase 1: Oracle Model ====================
    df_oracle = None
    results_oracle = []
    taichi_initialized = False
    device = torch.device("cuda")
    
    import gymnasium as gym
    import rheo_env  # noqa: F401
    from rsl_rl.runners import OnPolicyRunner
    
    render_mode = None if args.headless else "human"
    
    if args.oracle:
        # Phase 1a: Oracle Real (always run if --oracle is provided)
        print(f"\n{'='*70}")
        print("Phase 1a: Running Oracle Model (Real)")
        print(f"{'='*70}\n")
        
        num_envs_oracle = args.num_envs
        print(f"[INFO] Using {num_envs_oracle} dynamic evaluation lanes")
        
        init_taichi(num_envs=num_envs_oracle)
        taichi_initialized = True
        
        cfg_oracle = PouringEnvCfg()
        apply_training_options(cfg_oracle, args)
        
        env_oracle = gym.make(
            "Pouring-v0",
            num_envs=num_envs_oracle,
            seed=args.seed,
            device="cuda",
            material="WATER",
            render_mode=render_mode,
            cfg=cfg_oracle,
        )
        
        env_oracle = RslRlVecEnvWrapper(env_oracle)
        enable_done_collection_rate_cache(env_oracle)
        env_cfg = env_oracle.unwrapped.cfg
        
        decimation = getattr(env_cfg, 'decimation', 1)
        max_steps = env_cfg.max_episode_length // decimation
        
        agent_cfg_oracle = PouringPPORunnerCfg(seed=args.seed, device=str(device), num_steps_per_env=max_steps)
        apply_policy_options(agent_cfg_oracle, args)
        train_cfg_oracle = agent_cfg_oracle.to_dict()
        train_cfg_oracle["policy"]["class_name"] = VisualActorCritic
        
        runner_oracle = OnPolicyRunner(env=env_oracle, train_cfg=train_cfg_oracle, log_dir=None, device=str(device))
        runner_oracle.load(args.oracle)
        policy_oracle = select_eval_policy(runner_oracle, stochastic_eval=args.stochastic_eval, device=device)
        
        print(f"[INFO] Loaded oracle checkpoint, max_steps={max_steps}")
        
        with torch.inference_mode():
            final_ratios, final_steps, episode_curves_oracle, invalid_episodes, reward_debug = (
                run_dynamic_episodes_simple(
                    env_oracle,
                    policy_oracle,
                    max_steps,
                    sobol_samples,
                    description="Oracle Model (Real)",
                    record_reward_debug=args.record_reward_debug,
                    position_plan=position_plan,
                )
            )

        for i, sample in enumerate(sobol_samples):
            result = {
                'params': {
                    'mu': float(sample[0]),
                    'rho': float(sample[1]),
                    'yield_stress': float(sample[2]),
                    'flow_index': float(sample[3]),
                    WALL_PARAMETER: float(sample[4]),
                },
                'real_ratio': float(final_ratios[i]),
                'step': int(final_steps[i]),
                'invalid_episode': bool(invalid_episodes[i]),
                'efficiency': float((final_ratios[i] * 100.0) / max(int(final_steps[i]), 1)),
            }
            if args.record_reward_debug:
                _add_reward_debug_fields(result, reward_debug, i)
            results_oracle.append(result)
        
        env_oracle.close()
        
        # Build an in-memory table for summaries, then save one canonical NPZ.
        rows_oracle = []
        for r in results_oracle:
            row = {**r['params']}
            row['real_ratio'] = r['real_ratio']
            row['step'] = r['step']
            row['invalid_episode'] = r['invalid_episode']
            row['efficiency'] = r['efficiency']
            for key in (
                "episode_reward_sum",
                "first_reward_baseline_ratio",
                "final_minus_baseline_ratio",
                "reward_proxy_50x_delta",
            ):
                if key in r:
                    row[key] = r[key]
            rows_oracle.append(row)

        df_oracle = pd.DataFrame(rows_oracle)
        result_path_oracle = output_dir / "oracle_real_results.npz"
        save_single_result(
            result_path_oracle,
            model_name="oracle_real",
            parameters=df_oracle[PARAM_NAMES].to_numpy(dtype=np.float32),
            episode_traces=episode_curves_oracle,
            terminal_ratios=df_oracle["real_ratio"].to_numpy(dtype=np.float32),
            episode_steps=df_oracle["step"].to_numpy(dtype=np.int32),
            invalid_episodes=df_oracle["invalid_episode"].to_numpy(dtype=bool),
            extra_fields={
                key: df_oracle[key].to_numpy()
                for key in (
                    "episode_reward_sum",
                    "first_reward_baseline_ratio",
                    "final_minus_baseline_ratio",
                    "reward_proxy_50x_delta",
                )
                if key in df_oracle
            },
        )
        _print_invalid_episode_summary(
            "oracle_real", df_oracle["invalid_episode"].to_numpy(dtype=bool)
        )
        print(f"📁 Saved oracle real results to: {result_path_oracle}")
        
        # Phase 1b: Oracle Wrong (perception blind) - for each percentile
        if args.wrong:
            print(f"\n{'='*70}")
            print(f"Phase 1b: Running Oracle Model (Wrong) - {len(blind_percentiles)} percentile(s)")
            print(f"{'='*70}\n")
            
            for percentile in blind_percentiles:
                print(f"\n--- Percentile {percentile}% ---")
                
                # Calculate blind values for this percentile
                blind_values = {name: get_blind_value(name, percentile) for name in PARAM_NAMES}
                blind_values_norm = {name: normalize_param(val, name) for name, val in blind_values.items()}
                
                print(f"Blind values:")
                for name in PARAM_NAMES:
                    config = PARAM_CONFIG[name]
                    unit_str = f" {config['unit']}" if config['unit'] else ""
                    print(f"  {name}: {blind_values[name]:.6g}{unit_str} (norm: {blind_values_norm[name]:.4f})")
                
                # Use 6 envs per sample (Real + 5 Blind Params)
                total_envs_wrong = (args.num_envs // NUM_ENVS_PER_SAMPLE) * NUM_ENVS_PER_SAMPLE
                if total_envs_wrong < NUM_ENVS_PER_SAMPLE:
                    total_envs_wrong = NUM_ENVS_PER_SAMPLE
                
                print(
                    f"[INFO] Using {total_envs_wrong} dynamic evaluation lanes "
                    f"({total_envs_wrong // NUM_ENVS_PER_SAMPLE} lanes per condition)"
                )
                
                # Reinitialize taichi
                import taichi as ti
                ti.reset()
                init_taichi(num_envs=total_envs_wrong)
                
                cfg_wrong = PouringEnvCfg()
                apply_training_options(cfg_wrong, args)
                
                env_wrong = gym.make(
                    "Pouring-v0",
                    num_envs=total_envs_wrong,
                    seed=args.seed,
                    device="cuda",
                    material="WATER",
                    render_mode=render_mode,
                    cfg=cfg_wrong,
                )
                
                env_wrong = RslRlVecEnvWrapper(env_wrong)
                enable_done_collection_rate_cache(env_wrong)
                env_cfg_wrong = env_wrong.unwrapped.cfg
                
                decimation_wrong = getattr(env_cfg_wrong, 'decimation', 1)
                max_steps_wrong = env_cfg_wrong.max_episode_length // decimation_wrong
                
                agent_cfg_wrong = PouringPPORunnerCfg(seed=args.seed, device=str(device), num_steps_per_env=max_steps_wrong)
                apply_policy_options(agent_cfg_wrong, args)
                train_cfg_wrong = agent_cfg_wrong.to_dict()
                train_cfg_wrong["policy"]["class_name"] = VisualActorCritic
                
                runner_wrong = OnPolicyRunner(env=env_wrong, train_cfg=train_cfg_wrong, log_dir=None, device=str(device))
                runner_wrong.load(args.oracle)
                policy_wrong = select_eval_policy(runner_wrong, stochastic_eval=args.stochastic_eval, device=device)
                
                results_wrong = []
                with torch.inference_mode():
                    final_ratios, final_steps, episode_curves_wrong, invalid_episodes, reward_debug = (
                        run_dynamic_episodes_oracle(
                            env_wrong,
                            policy_wrong,
                            max_steps_wrong,
                            sobol_samples,
                            blind_values_norm,
                            description=f"Oracle Wrong p{percentile}",
                            record_reward_debug=args.record_reward_debug,
                            position_plan=position_plan,
                        )
                    )

                for i, sample in enumerate(sobol_samples):
                    result = {
                        'params': {
                            'mu': float(sample[0]),
                            'rho': float(sample[1]),
                            'yield_stress': float(sample[2]),
                            'flow_index': float(sample[3]),
                            WALL_PARAMETER: float(sample[4]),
                        },
                        'real_ratio': float(final_ratios[i, ENV_REAL]),
                        'real_step': int(final_steps[i, ENV_REAL]),
                        'real_invalid_episode': bool(invalid_episodes[i, ENV_REAL]),
                        'blind_mu_ratio': float(final_ratios[i, ENV_BLIND_MU]),
                        'blind_rho_ratio': float(final_ratios[i, ENV_BLIND_RHO]),
                        'blind_yield_stress_ratio': float(final_ratios[i, ENV_BLIND_YIELD_STRESS]),
                        'blind_flow_index_ratio': float(final_ratios[i, ENV_BLIND_FLOW_INDEX]),
                        'blind_slip_length_ratio': float(final_ratios[i, ENV_BLIND_SLIP_LENGTH]),
                        'blind_mu_step': int(final_steps[i, ENV_BLIND_MU]),
                        'blind_rho_step': int(final_steps[i, ENV_BLIND_RHO]),
                        'blind_yield_stress_step': int(final_steps[i, ENV_BLIND_YIELD_STRESS]),
                        'blind_flow_index_step': int(final_steps[i, ENV_BLIND_FLOW_INDEX]),
                        'blind_slip_length_step': int(final_steps[i, ENV_BLIND_SLIP_LENGTH]),
                    }
                    result['real_efficiency'] = (
                        result['real_ratio'] * 100.0 / max(result['real_step'], 1)
                    )
                    if args.record_reward_debug:
                        _add_reward_debug_fields(
                            result,
                            {key: values[:, ENV_REAL] for key, values in reward_debug.items()},
                            i,
                            prefix="real_",
                        )
                    for name in PARAM_NAMES:
                        condition = BLIND_ENV_MAP[name]
                        ratio_key = f'blind_{name}_ratio'
                        step_key = f'blind_{name}_step'
                        result[f'blind_{name}_efficiency'] = (
                            result[ratio_key] * 100.0 / max(result[step_key], 1)
                        )
                        result[f'blind_{name}_invalid_episode'] = bool(
                            invalid_episodes[i, condition]
                        )
                        if args.record_reward_debug:
                            _add_reward_debug_fields(
                                result,
                                {key: values[:, condition] for key, values in reward_debug.items()},
                                i,
                                prefix=f"blind_{name}_",
                            )
                    results_wrong.append(result)
                
                env_wrong.close()
                
                # Save all wrong-observation conditions in one expanded NPZ.
                rows_wrong = []
                for r in results_wrong:
                    row = {**r['params']}
                    row['real_ratio'] = r['real_ratio']
                    row['real_step'] = r['real_step']
                    row['real_invalid_episode'] = r['real_invalid_episode']
                    row['real_efficiency'] = r['real_efficiency']
                    for name in PARAM_NAMES:
                        row[f'blind_{name}_ratio'] = r[f'blind_{name}_ratio']
                        row[f'blind_{name}_step'] = r[f'blind_{name}_step']
                        row[f'blind_{name}_invalid_episode'] = r[f'blind_{name}_invalid_episode']
                        row[f'blind_{name}_efficiency'] = r[f'blind_{name}_efficiency']
                        for key in (
                            "episode_reward_sum",
                            "first_reward_baseline_ratio",
                            "final_minus_baseline_ratio",
                            "reward_proxy_50x_delta",
                        ):
                            debug_key = f"blind_{name}_{key}"
                            if debug_key in r:
                                row[debug_key] = r[debug_key]
                    for key in (
                        "episode_reward_sum",
                        "first_reward_baseline_ratio",
                        "final_minus_baseline_ratio",
                        "reward_proxy_50x_delta",
                    ):
                        debug_key = f"real_{key}"
                        if debug_key in r:
                            row[debug_key] = r[debug_key]
                    rows_wrong.append(row)
                
                df_wrong = pd.DataFrame(rows_wrong)
                condition_names = ["real"] + [f"blind_{name}" for name in PARAM_NAMES]
                result_path_wrong = output_dir / f"wrong_p{int(percentile)}_results.npz"
                save_condition_result(
                    result_path_wrong,
                    model_name=f"oracle_wrong_p{int(percentile)}",
                    condition_names=condition_names,
                    parameters=df_wrong[PARAM_NAMES].to_numpy(dtype=np.float32),
                    episode_traces=episode_curves_wrong,
                    terminal_ratios=np.column_stack(
                        [df_wrong[f"{name}_ratio"].to_numpy(dtype=np.float32) for name in condition_names]
                    ),
                    episode_steps=np.column_stack(
                        [df_wrong[f"{name}_step"].to_numpy(dtype=np.int32) for name in condition_names]
                    ),
                    invalid_episodes=np.column_stack(
                        [
                            df_wrong[f"{name}_invalid_episode"].to_numpy(dtype=bool)
                            for name in condition_names
                        ]
                    ),
                    extra_fields={
                        key: df_wrong[key].to_numpy()
                        for key in df_wrong.columns
                        if any(
                            key.endswith(debug_name)
                            for debug_name in (
                                "episode_reward_sum",
                                "first_reward_baseline_ratio",
                                "final_minus_baseline_ratio",
                                "reward_proxy_50x_delta",
                            )
                        )
                    },
                )
                for condition in condition_names:
                    _print_invalid_episode_summary(
                        f"wrong_p{int(percentile)} [{condition}]",
                        df_wrong[f"{condition}_invalid_episode"].to_numpy(dtype=bool),
                    )
                print(f"📁 Saved wrong p{percentile} results to: {result_path_wrong}")
    
    # ==================== Phase 2: Blind All Model ====================
    df_blind_all = None
    if args.blind_all:
        print(f"\n{'='*70}")
        print("Phase 2: Running Blind All Model (No Physics Input)")
        print(f"{'='*70}\n")
        
        num_envs_blind_all = args.num_envs
        print(f"[INFO] Using {num_envs_blind_all} dynamic evaluation lanes")
        
        # Reinitialize taichi if needed
        import taichi as ti
        if taichi_initialized:
            ti.reset()
        init_taichi(num_envs=num_envs_blind_all)
        taichi_initialized = True
        
        cfg_blind_all = PouringEnvCfg()
        apply_training_options(cfg_blind_all, args)
        cfg_blind_all.observations.policy.include_physics_params = False
        
        env_blind_all = gym.make(
            "Pouring-v0",
            num_envs=num_envs_blind_all,
            seed=args.seed,
            device="cuda",
            material="WATER",
            render_mode=render_mode,
            cfg=cfg_blind_all,
        )
        
        env_blind_all = RslRlVecEnvWrapper(env_blind_all)
        enable_done_collection_rate_cache(env_blind_all)
        env_cfg_blind_all = env_blind_all.unwrapped.cfg
        
        decimation_blind_all = getattr(env_cfg_blind_all, 'decimation', 1)
        max_steps_blind_all = env_cfg_blind_all.max_episode_length // decimation_blind_all
        
        # Load blind_all policy (physics tail 恒为 5 维；env 已将物理列全置 0)
        agent_cfg_blind_all = PouringPPORunnerCfg(seed=args.seed, device=str(device), num_steps_per_env=max_steps_blind_all)
        agent_cfg_blind_all.policy = RslRlPpoActorCriticCfg(
            physics_dim=5, physics_feature_dim=64, use_film=args.film
        )
        
        train_cfg_blind_all = agent_cfg_blind_all.to_dict()
        train_cfg_blind_all["policy"]["class_name"] = VisualActorCritic
        
        runner_blind_all = OnPolicyRunner(env=env_blind_all, train_cfg=train_cfg_blind_all, log_dir=None, device=str(device))
        runner_blind_all.load(args.blind_all)
        policy_blind_all = select_eval_policy(runner_blind_all, stochastic_eval=args.stochastic_eval, device=device)
        
        print(f"[INFO] Loaded blind_all checkpoint, max_steps={max_steps_blind_all}")
        
        # Run blind_all model experiments
        results_blind_all = []
        with torch.inference_mode():
            final_ratios, final_steps, episode_curves_blind_all, invalid_episodes, reward_debug = (
                run_dynamic_episodes_simple(
                    env_blind_all,
                    policy_blind_all,
                    max_steps_blind_all,
                    sobol_samples,
                    description="Blind All Model",
                    record_reward_debug=args.record_reward_debug,
                    position_plan=position_plan,
                )
            )

        for i, sample in enumerate(sobol_samples):
            result = {
                'params': {
                    'mu': float(sample[0]),
                    'rho': float(sample[1]),
                    'yield_stress': float(sample[2]),
                    'flow_index': float(sample[3]),
                    WALL_PARAMETER: float(sample[4]),
                },
                'ratio': float(final_ratios[i]),
                'step': int(final_steps[i]),
                'invalid_episode': bool(invalid_episodes[i]),
                'efficiency': float((final_ratios[i] * 100.0) / max(int(final_steps[i]), 1)),
            }
            if args.record_reward_debug:
                _add_reward_debug_fields(result, reward_debug, i)
            results_blind_all.append(result)
        
        env_blind_all.close()
        
        # Save blind_all results
        rows_blind_all = []
        for r in results_blind_all:
            row = {**r['params']}
            row['ratio'] = r['ratio']
            row['step'] = r['step']
            row['invalid_episode'] = r['invalid_episode']
            row['efficiency'] = r['efficiency']
            for key in (
                "episode_reward_sum",
                "first_reward_baseline_ratio",
                "final_minus_baseline_ratio",
                "reward_proxy_50x_delta",
            ):
                if key in r:
                    row[key] = r[key]
            rows_blind_all.append(row)

        df_blind_all = pd.DataFrame(rows_blind_all)
        result_path_blind_all = output_dir / "blind_all_results.npz"
        save_single_result(
            result_path_blind_all,
            model_name="blind_all",
            parameters=df_blind_all[PARAM_NAMES].to_numpy(dtype=np.float32),
            episode_traces=episode_curves_blind_all,
            terminal_ratios=df_blind_all["ratio"].to_numpy(dtype=np.float32),
            episode_steps=df_blind_all["step"].to_numpy(dtype=np.int32),
            invalid_episodes=df_blind_all["invalid_episode"].to_numpy(dtype=bool),
            extra_fields={
                key: df_blind_all[key].to_numpy()
                for key in (
                    "episode_reward_sum",
                    "first_reward_baseline_ratio",
                    "final_minus_baseline_ratio",
                    "reward_proxy_50x_delta",
                )
                if key in df_blind_all
            },
        )
        _print_invalid_episode_summary(
            "blind_all", df_blind_all["invalid_episode"].to_numpy(dtype=bool)
        )
        print(f"📁 Saved blind_all results to: {result_path_blind_all}")
    
    # ==================== Phase 3: Blind X Models ====================
    df_blind_x_dict = {}
    
    for param_name, checkpoint_path in available_blind_x.items():
        print(f"\n{'='*70}")
        print(f"Phase 3: Running Blind {param_name} Model (4 inputs)")
        print(f"{'='*70}\n")
        
        num_envs_blind_x = args.num_envs
        print(f"[INFO] Using {num_envs_blind_x} dynamic evaluation lanes")
        
        # Reinitialize taichi if needed
        import taichi as ti
        if taichi_initialized:
            ti.reset()
        init_taichi(num_envs=num_envs_blind_x)
        taichi_initialized = True
        
        cfg_blind_x = PouringEnvCfg()
        apply_training_options(cfg_blind_x, args)
        cfg_blind_x.observations.policy.include_physics_params = True
        cfg_blind_x.observations.policy.exclude_physics_params = [param_name]
        
        env_blind_x = gym.make(
            "Pouring-v0",
            num_envs=num_envs_blind_x,
            seed=args.seed,
            device="cuda",
            material="WATER",
            render_mode=render_mode,
            cfg=cfg_blind_x,
        )
        
        env_blind_x = RslRlVecEnvWrapper(env_blind_x)
        enable_done_collection_rate_cache(env_blind_x)
        env_cfg_blind_x = env_blind_x.unwrapped.cfg
        
        decimation_blind_x = getattr(env_cfg_blind_x, 'decimation', 1)
        max_steps_blind_x = env_cfg_blind_x.max_episode_length // decimation_blind_x
        
        # Load blind_x policy (physics tail 恒为 5 维；env 已将被排除的列置 0)
        agent_cfg_blind_x = PouringPPORunnerCfg(seed=args.seed, device=str(device), num_steps_per_env=max_steps_blind_x)
        agent_cfg_blind_x.policy = RslRlPpoActorCriticCfg(
            physics_dim=5, physics_feature_dim=64, use_film=args.film
        )
        
        train_cfg_blind_x = agent_cfg_blind_x.to_dict()
        train_cfg_blind_x["policy"]["class_name"] = VisualActorCritic
        
        runner_blind_x = OnPolicyRunner(env=env_blind_x, train_cfg=train_cfg_blind_x, log_dir=None, device=str(device))
        runner_blind_x.load(checkpoint_path)
        policy_blind_x = select_eval_policy(runner_blind_x, stochastic_eval=args.stochastic_eval, device=device)
        
        print(f"[INFO] Loaded blind_{param_name} checkpoint, max_steps={max_steps_blind_x}")
        
        # Run blind_x model experiments
        results_blind_x = []
        with torch.inference_mode():
            final_ratios, final_steps, episode_curves_blind_x, invalid_episodes, reward_debug = (
                run_dynamic_episodes_simple(
                    env_blind_x,
                    policy_blind_x,
                    max_steps_blind_x,
                    sobol_samples,
                    description=f"Blind {param_name} Model",
                    record_reward_debug=args.record_reward_debug,
                    position_plan=position_plan,
                )
            )

        for i, sample in enumerate(sobol_samples):
            result = {
                'params': {
                    'mu': float(sample[0]),
                    'rho': float(sample[1]),
                    'yield_stress': float(sample[2]),
                    'flow_index': float(sample[3]),
                    WALL_PARAMETER: float(sample[4]),
                },
                'ratio': float(final_ratios[i]),
                'step': int(final_steps[i]),
                'invalid_episode': bool(invalid_episodes[i]),
                'efficiency': float((final_ratios[i] * 100.0) / max(int(final_steps[i]), 1)),
            }
            if args.record_reward_debug:
                _add_reward_debug_fields(result, reward_debug, i)
            results_blind_x.append(result)
        
        env_blind_x.close()
        
        # Save blind_x results
        rows_blind_x = []
        for r in results_blind_x:
            row = {**r['params']}
            row['ratio'] = r['ratio']
            row['step'] = r['step']
            row['invalid_episode'] = r['invalid_episode']
            row['efficiency'] = r['efficiency']
            for key in (
                "episode_reward_sum",
                "first_reward_baseline_ratio",
                "final_minus_baseline_ratio",
                "reward_proxy_50x_delta",
            ):
                if key in r:
                    row[key] = r[key]
            rows_blind_x.append(row)

        df_blind_x = pd.DataFrame(rows_blind_x)
        result_path_blind_x = output_dir / f"blind_{param_name}_results.npz"
        save_single_result(
            result_path_blind_x,
            model_name=f"blind_{param_name}",
            parameters=df_blind_x[PARAM_NAMES].to_numpy(dtype=np.float32),
            episode_traces=episode_curves_blind_x,
            terminal_ratios=df_blind_x["ratio"].to_numpy(dtype=np.float32),
            episode_steps=df_blind_x["step"].to_numpy(dtype=np.int32),
            invalid_episodes=df_blind_x["invalid_episode"].to_numpy(dtype=bool),
            extra_fields={
                key: df_blind_x[key].to_numpy()
                for key in (
                    "episode_reward_sum",
                    "first_reward_baseline_ratio",
                    "final_minus_baseline_ratio",
                    "reward_proxy_50x_delta",
                )
                if key in df_blind_x
            },
        )
        _print_invalid_episode_summary(
            f"blind_{param_name}", df_blind_x["invalid_episode"].to_numpy(dtype=bool)
        )
        print(f"📁 Saved blind_{param_name} results to: {result_path_blind_x}")
        
        df_blind_x_dict[param_name] = df_blind_x
    
    # ==================== Phase 4: Only-X Models (1 physics dim) ====================
    df_only_x_dict: Dict[str, pd.DataFrame] = {}

    for kept_name, checkpoint_path in available_only_x.items():
        exclude_list = [p for p in PARAM_NAMES if p != kept_name]

        print(f"\n{'='*70}")
        print(f"Phase 4: Running Only-{kept_name} Model (1 input; exclude {exclude_list})")
        print(f"{'='*70}\n")

        num_envs_only = args.num_envs
        print(f"[INFO] Using {num_envs_only} dynamic evaluation lanes")

        import taichi as ti
        if taichi_initialized:
            ti.reset()
        init_taichi(num_envs=num_envs_only)
        taichi_initialized = True

        cfg_only = PouringEnvCfg()
        apply_training_options(cfg_only, args)
        cfg_only.observations.policy.include_physics_params = True
        cfg_only.observations.policy.exclude_physics_params = list(exclude_list)

        env_only = gym.make(
            "Pouring-v0",
            num_envs=num_envs_only,
            seed=args.seed,
            device="cuda",
            material="WATER",
            render_mode=render_mode,
            cfg=cfg_only,
        )

        env_only = RslRlVecEnvWrapper(env_only)
        enable_done_collection_rate_cache(env_only)
        env_cfg_only = env_only.unwrapped.cfg

        decimation_only = getattr(env_cfg_only, "decimation", 1)
        max_steps_only = env_cfg_only.max_episode_length // decimation_only

        agent_cfg_only = PouringPPORunnerCfg(
            seed=args.seed, device=str(device), num_steps_per_env=max_steps_only
        )
        agent_cfg_only.policy = RslRlPpoActorCriticCfg(
            physics_dim=5, physics_feature_dim=64, use_film=args.film
        )

        train_cfg_only = agent_cfg_only.to_dict()
        train_cfg_only["policy"]["class_name"] = VisualActorCritic

        runner_only = OnPolicyRunner(
            env=env_only, train_cfg=train_cfg_only, log_dir=None, device=str(device)
        )
        runner_only.load(checkpoint_path)
        policy_only = select_eval_policy(runner_only, stochastic_eval=args.stochastic_eval, device=device)

        print(f"[INFO] Loaded only_{kept_name} checkpoint, max_steps={max_steps_only}")

        results_only: List[dict] = []
        with torch.inference_mode():
            final_ratios, final_steps, episode_curves_only, invalid_episodes, reward_debug = (
                run_dynamic_episodes_simple(
                    env_only,
                    policy_only,
                    max_steps_only,
                    sobol_samples,
                    description=f"Only {kept_name} Model",
                    record_reward_debug=args.record_reward_debug,
                    position_plan=position_plan,
                )
            )

        for i, sample in enumerate(sobol_samples):
            result = {
                "params": {
                    "mu": float(sample[0]),
                    "rho": float(sample[1]),
                    "yield_stress": float(sample[2]),
                    "flow_index": float(sample[3]),
                    WALL_PARAMETER: float(sample[4]),
                },
                "ratio": float(final_ratios[i]),
                "step": int(final_steps[i]),
                "invalid_episode": bool(invalid_episodes[i]),
                "efficiency": float((final_ratios[i] * 100.0) / max(int(final_steps[i]), 1)),
            }
            if args.record_reward_debug:
                _add_reward_debug_fields(result, reward_debug, i)
            results_only.append(result)

        env_only.close()

        rows_only = []
        for r in results_only:
            row = {**r["params"]}
            row["ratio"] = r["ratio"]
            row["step"] = r["step"]
            row["invalid_episode"] = r["invalid_episode"]
            row["efficiency"] = r["efficiency"]
            for key in (
                "episode_reward_sum",
                "first_reward_baseline_ratio",
                "final_minus_baseline_ratio",
                "reward_proxy_50x_delta",
            ):
                if key in r:
                    row[key] = r[key]
            rows_only.append(row)

        df_only = pd.DataFrame(rows_only)
        result_path_only = output_dir / f"only_{kept_name}_results.npz"
        save_single_result(
            result_path_only,
            model_name=f"only_{kept_name}",
            parameters=df_only[PARAM_NAMES].to_numpy(dtype=np.float32),
            episode_traces=episode_curves_only,
            terminal_ratios=df_only["ratio"].to_numpy(dtype=np.float32),
            episode_steps=df_only["step"].to_numpy(dtype=np.int32),
            invalid_episodes=df_only["invalid_episode"].to_numpy(dtype=bool),
            extra_fields={
                key: df_only[key].to_numpy()
                for key in (
                    "episode_reward_sum",
                    "first_reward_baseline_ratio",
                    "final_minus_baseline_ratio",
                    "reward_proxy_50x_delta",
                )
                if key in df_only
            },
        )
        _print_invalid_episode_summary(
            f"only_{kept_name}", df_only["invalid_episode"].to_numpy(dtype=bool)
        )
        print(f"📁 Saved only_{kept_name} results to: {result_path_only}")

        df_only_x_dict[kept_name] = df_only
    
    # ==================== Summary ====================
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    
    if results_oracle:
        print(f"Total samples: {len(results_oracle)}")
        real_ratios = np.array([r['real_ratio'] for r in results_oracle])
        print(f"\nOracle Model (Real): {real_ratios.mean():.4f} ± {real_ratios.std():.4f}")
        real_eff = np.array([r['efficiency'] for r in results_oracle])
        print(f"Oracle Efficiency (%/step): {real_eff.mean():.4f} ± {real_eff.std():.4f}")
        
        if args.wrong:
            print(f"\nOracle Wrong tested with percentiles: {blind_percentiles}")
    
    if df_blind_all is not None:
        blind_all_ratios = df_blind_all['ratio'].values
        print(f"\nBlind All Model: {blind_all_ratios.mean():.4f} ± {blind_all_ratios.std():.4f}")
        blind_all_eff = df_blind_all['efficiency'].values
        print(f"Blind All Efficiency (%/step): {blind_all_eff.mean():.4f} ± {blind_all_eff.std():.4f}")
    
    for param_name in PARAM_NAMES:
        if param_name in df_blind_x_dict:
            blind_x_ratios = df_blind_x_dict[param_name]['ratio'].values
            print(f"\nBlind {param_name} Model (4 inputs):")
            print(f"  Performance: {blind_x_ratios.mean():.4f} ± {blind_x_ratios.std():.4f}")
            blind_x_eff = df_blind_x_dict[param_name]['efficiency'].values
            print(f"  Efficiency (%/step): {blind_x_eff.mean():.4f} ± {blind_x_eff.std():.4f}")

    for param_name in PARAM_NAMES:
        if param_name in df_only_x_dict:
            only_x_ratios = df_only_x_dict[param_name]["ratio"].values
            print(f"\nOnly {param_name} Model (1 input):")
            print(f"  Performance: {only_x_ratios.mean():.4f} ± {only_x_ratios.std():.4f}")
            only_x_eff = df_only_x_dict[param_name]["efficiency"].values
            print(f"  Efficiency (%/step): {only_x_eff.mean():.4f} ± {only_x_eff.std():.4f}")
    
    print(f"{'='*70}\n")
    
    # ==================== Generate Combined Plots ====================
    # Note: Combined plots require oracle data with blind param data
    # Since we now separate oracle real and wrong, skip combined plots for now
    # TODO: Update plot_combined to work with new directory structure
    
    # Save configuration
    config_path = output_dir / "config.txt"
    with open(config_path, 'w') as f:
        f.write(f"Oracle Checkpoint: {args.oracle or '(not provided)'}\n")
        f.write(f"Oracle Blind Param (--wrong): {'Enabled' if args.wrong else 'Disabled'}\n")
        if args.wrong:
            f.write(f"  Blind percentiles: {blind_percentiles}\n")
        f.write(f"Blind All Checkpoint: {args.blind_all or '(not provided)'}\n")
        for name in PARAM_NAMES:
            ckpt = blind_x_checkpoints[name]
            f.write(f"Blind {name} Checkpoint: {ckpt or '(not provided)'}\n")
        for name in PARAM_NAMES:
            ckpt = only_x_checkpoints[name]
            f.write(f"Only {name} Checkpoint: {ckpt or '(not provided)'}\n")
        f.write(f"\nNum envs: {args.num_envs}\n")
        f.write(f"{'Initial-state panel rows' if args.material_panel else 'Sobol samples'}: {actual_samples}\n")
        if args.material_panel:
            f.write("Sampling design: initial_state_protocol.json; not Saltelli rows\n")
            f.write(f"Material panel: {args.material_panel}\n")
            f.write(f"Initial-state seed: {args.initial_state_seed}\n")
            f.write("Cup positions: crossed paired random positions, initial_state_plan.npz\n")
        f.write(f"Seed: {args.seed}\n")
        f.write(f"Cup positions: {position_mode}\n")
        if args.paired_random_positions:
            f.write("Position mapping: evaluation_positions.npz\n")
        f.write("Ratio metric: final collection ratio (not peak)\n")
        f.write("Efficiency metric: collection_rate * 100 / episode_step\n")
        f.write(f"Reward debug columns: {'Enabled' if args.record_reward_debug else 'Disabled'}\n")
        f.write(f"Action mode: {'stochastic policy.act()' if args.stochastic_eval else 'deterministic act_inference()'}\n")
        f.write(f"Speed scale: {args.speed_scale}x\n")
        f.write(f"Physics fusion: {'FiLM' if args.film else 'Concat'}\n")
        f.write("Physics ranges and sampling:\n")
        for name in PARAM_NAMES:
            config = PARAM_CONFIG[name]
            f.write(
                f"  {name}: range={config['range']}, "
                f"log_scale={config['log_scale']}, unit={config['unit'] or '(none)'}\n"
            )
    
    print(f"\n✅ Done! All results saved to: {output_dir}")


if __name__ == "__main__":
    main()
