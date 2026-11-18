#!/usr/bin/env python3
"""Collect batched pouring trajectories over a Sobol physics design."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[4]
if str(PROJECT_ROOT / "source") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "source"))
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))

from trajectory_utils import PARAM_NAMES, generate_sobol_samples
from pour_parameter_utils import analysis_parameter_config, WALL_PARAMETER


_PARAM_CONFIG = analysis_parameter_config()
_TRAINING_RANGES = {
    name: tuple(config["range"])
    for name, config in _PARAM_CONFIG.items()
}
DEFAULT_RANGES = dict(_TRAINING_RANGES)
LOG_SCALE_PARAMETERS = tuple(
    name for name, config in _PARAM_CONFIG.items() if config["log_scale"]
)
REFERENCE_MATERIAL_NAMES = (
    "WATER_NEWTON",
    "HONEY",
    "YOGURT",
    "BLOOD",
    "TOOTHPASTE",
    "CORNSTARCH",
)

# 杯壁滑移长度 b（m）的每材料代表值。可用 --slip_length_map 覆盖。
REFERENCE_MATERIAL_SLIP_LENGTH = {
    "WATER_NEWTON": 0.001,
    "BLOOD": 0.003,
    "YOGURT": 0.010,
    "CORNSTARCH": 0.020,
    "HONEY": 0.040,
    "TOOTHPASTE": 0.080,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect pouring trajectories for embedding analysis")
    parser.add_argument("--checkpoint", required=True, help="PPO checkpoint path")
    parser.add_argument("--design", choices=("sobol", "classes", "oat"), default="sobol",
                        help="sobol=连续采样; classes=离散材料类(CRN配对); oat=单参数扫描")
    parser.add_argument("--material_classes", nargs="*", default=list(REFERENCE_MATERIAL_NAMES),
                        help="design=classes 时使用的参考材料名列表")
    parser.add_argument("--replicates", type=int, default=None,
                        help="design=classes 时每个材料的副本数(默认=num_envs, 需等于 num_envs)")
    parser.add_argument("--slip_length_map", "--friction_map", dest="slip_length_map", type=str, default=None,
                        help="design=classes/oat: JSON 覆盖每材料 wall slip length b (m). "
                             "--friction_map is a legacy alias.")
    parser.add_argument("--oat_param", choices=list(PARAM_NAMES), default="mu",
                        help="design=oat 时扫描的参数")
    parser.add_argument("--oat_steps", type=int, default=None,
                        help="design=oat 时扫描点数(默认=num_envs, 需<=num_envs)")
    parser.add_argument("--oat_nominal", default="WATER_NEWTON",
                        help="design=oat 时其余 4 个参数固定到该参考材料")
    parser.add_argument("--num_samples", type=int, default=256, help="Number of Sobol physics samples")
    parser.add_argument("--num_envs", type=int, default=32, help="Parallel environments per batch")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--material", default="WATER", help="Initial particle material before physics override")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--stochastic_eval", action="store_true")
    parser.add_argument("--film", action="store_true", help="Checkpoint uses FiLM physics fusion")
    parser.add_argument("--speed_scale", type=float, default=1.0,
                        help="Action scale multiplier used during training (default: 1.0).")
    parser.add_argument("--no_physics_obs", nargs="*", default=None,
                        choices=[*PARAM_NAMES, "all"],
                        help="Physics columns excluded during training; 'all' hides the full 5-column block")
    parser.add_argument("--record_latent", action="store_true",
                        help="Store policy fused features from VisualActorCritic._encode_obs")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--mu_range", type=float, nargs=2, default=DEFAULT_RANGES["mu"])
    parser.add_argument("--rho_range", type=float, nargs=2, default=DEFAULT_RANGES["rho"])
    parser.add_argument("--yield_stress_range", type=float, nargs=2,
                        default=DEFAULT_RANGES["yield_stress"])
    parser.add_argument("--flow_index_range", type=float, nargs=2,
                        default=DEFAULT_RANGES["flow_index"])
    parser.add_argument("--slip_length_range", "--friction_range", dest="slip_length_range",
                        type=float, nargs=2, default=DEFAULT_RANGES[WALL_PARAMETER],
                        help="Wall slip length b range in meters; --friction_range is a legacy alias.")
    return parser.parse_args()


def resolve_slip_length_map(override_json: str | None) -> Dict[str, float]:
    slip_length_map = dict(REFERENCE_MATERIAL_SLIP_LENGTH)
    if override_json:
        slip_length_map.update({k: float(v) for k, v in json.loads(override_json).items()})
    return slip_length_map


def material_point(macros, name: str, slip_length_map: Dict[str, float]) -> Dict[str, float]:
    mid = getattr(macros, name)
    return {
        "mu": float(macros.MU[mid]),
        "rho": float(macros.RHO[mid]),
        "yield_stress": float(macros.YIELD_STRESS[mid]),
        "flow_index": float(macros.FLOW_INDEX[mid]),
        WALL_PARAMETER: float(slip_length_map[name]),
    }


def build_class_design(macros, materials, replicates, slip_length_map):
    """离散材料设计：材料-major 排列，每材料 replicates 个副本。

    配合"每个 batch 前用同一 seed 重置"(CRN)，副本 i 在所有材料间共享同一初始条件，
    材料是唯一未配对的差异 → 方差缩减，分类信号更干净。
    """
    rows, extras = [], []
    for name in materials:
        point = material_point(macros, name, slip_length_map)
        for replicate in range(replicates):
            rows.append([point[n] for n in PARAM_NAMES])
            extras.append({"material_class": name, "replicate": replicate})
    return np.asarray(rows, dtype=np.float32), extras


def build_oat_design(macros, param, steps, nominal, ranges, slip_length_map):
    """单参数扫描：固定其余 4 参数在 nominal 材料，param 在其 DR 范围内均匀取值。

    初始条件确定(不随机化) → 各 env 仅 param 不同，轨迹差异因果归因到该参数。
    """
    base = material_point(macros, nominal, slip_length_map)
    low, high = ranges[param]
    if param in LOG_SCALE_PARAMETERS:
        if low <= 0.0:
            raise ValueError(f"Log-scale range for {param} must be positive: {(low, high)}")
        grid = np.exp(np.linspace(np.log(low), np.log(high), steps))
    else:
        grid = np.linspace(low, high, steps)
    rows, extras = [], []
    for value in grid:
        point = dict(base)
        point[param] = float(value)
        rows.append([point[n] for n in PARAM_NAMES])
        extras.append({"oat_param": param, "oat_value": float(value)})
    return np.asarray(rows, dtype=np.float32), extras


def set_physics_params_batch(env, params: Dict[str, np.ndarray]) -> None:
    unwrapped = env.unwrapped
    env_ids = np.arange(unwrapped.num_envs, dtype=np.int32)
    contiguous_params = {
        name: np.ascontiguousarray(values, dtype=np.float32)
        for name, values in params.items()
    }
    unwrapped.taichi_env.simulator.set_physical_props(
        env_ids=env_ids,
        rho=contiguous_params["rho"],
        mu=contiguous_params["mu"],
        yield_stress=contiguous_params["yield_stress"],
        flow_index=contiguous_params["flow_index"],
    )
    model = getattr(
        getattr(unwrapped.cfg, "actions", None),
        "kinematic_boundary_friction_model",
        "coulomb",
    )
    if model == "hb_wall_traction":
        unwrapped.taichi_env.simulator.set_slip_length(
            env_ids=env_ids, slip_length=contiguous_params[WALL_PARAMETER]
        )
    else:
        raise RuntimeError(
            "Pouring trajectory analysis requires "
            "kinematic_boundary_friction_model='hb_wall_traction'; "
            "the fifth parameter is wall slip length."
        )


def compute_collection_rates(env) -> np.ndarray:
    unwrapped = env.unwrapped
    state = unwrapped.taichi_env.simulator.get_rl_state(device=unwrapped.device)
    positions = state["x"]
    used = state["used"]
    counts = unwrapped.region_manager.count_particles_inside_batch(positions, used)
    totals = (used > 0).sum(dim=1).float()
    rates = torch.where(totals > 0, counts.float() / totals, torch.zeros_like(totals))
    return rates.detach().cpu().numpy().astype(np.float32)


def capture_agent_state(env) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    effector = env.unwrapped.agent.effectors[0]
    checkpoint = effector.get_ckpt(env_ids=None, device="cpu")
    return tuple(
        checkpoint[key].detach().cpu().numpy().astype(np.float32)
        for key in ("pos", "quat", "v", "w")
    )


def select_policy(runner, stochastic_eval: bool, device: torch.device):
    if stochastic_eval:
        runner.train_mode()
        runner.alg.policy.to(device)
        return runner.alg.policy.act
    return runner.get_inference_policy(device=device)


def append_episode(
    storage: Dict[str, List[np.ndarray]],
    episode_buffers: Dict[str, List[List[np.ndarray | float]]],
    env_id: int,
) -> int:
    length = len(episode_buffers["positions"][env_id])
    for name in ("positions", "quaternions", "linear_velocities", "angular_velocities", "actions"):
        storage[name].append(np.stack(episode_buffers[name][env_id]).astype(np.float32))
    storage["collection_rates"].append(
        np.asarray(episode_buffers["collection_rates"][env_id], dtype=np.float32)
    )
    if "latent" in storage:
        storage["latent"].append(np.stack(episode_buffers["latent"][env_id]).astype(np.float32))
    return length


def main() -> None:
    args = parse_args()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    ranges = {
        "mu": tuple(args.mu_range),
        "rho": tuple(args.rho_range),
        "yield_stress": tuple(args.yield_stress_range),
        "flow_index": tuple(args.flow_index_range),
        WALL_PARAMETER: tuple(args.slip_length_range),
    }
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir or f"outputs/pour_trajectory_analysis_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    import gymnasium as gym
    from rsl_rl.runners import OnPolicyRunner
    from rheo import init_taichi
    from rheo import macros
    from rheo.utils.misc import set_headless_mode
    import rheo_env  # noqa: F401
    from rheo_env.rsl_rl_wrapper import RslRlVecEnvWrapper
    from rheo_env.pouring.agents.rsl_rl_ppo_cfg import PouringPPORunnerCfg, RslRlPpoActorCriticCfg
    from rheo_env.pouring.models import VisualActorCritic
    from rheo_env.pouring.pouring_env_cfg import PouringEnvCfg

    # ---- 采样设计：sobol / classes / oat --------------------------------
    slip_length_map = resolve_slip_length_map(args.slip_length_map)
    crn_reset = False
    randomize_ic = False
    if args.design == "sobol":
        samples = generate_sobol_samples(
            args.num_samples, args.seed, ranges, LOG_SCALE_PARAMETERS
        )
        row_extras = [{} for _ in range(len(samples))]
    elif args.design == "classes":
        replicates = args.replicates or args.num_envs
        if replicates != args.num_envs:
            raise ValueError("design=classes 要求 --replicates == --num_envs(每 batch 恰好一个材料)")
        samples, row_extras = build_class_design(macros, args.material_classes, replicates, slip_length_map)
        crn_reset = True       # 每 batch 前用同一 seed 重置 → 副本在材料间初始条件配对
        randomize_ic = True    # 注入姿态噪声制造类内方差，否则确定性 IC 下每材料仅一条轨迹
    else:  # oat
        steps = args.oat_steps or args.num_envs
        if steps > args.num_envs:
            raise ValueError("design=oat 要求 --oat_steps <= --num_envs(单 batch 完成扫描)")
        samples, row_extras = build_oat_design(
            macros, args.oat_param, steps, args.oat_nominal, ranges, slip_length_map
        )
        # oat 保持确定性初始条件(randomize_agent_pos=False),各 env 仅扫描参数不同。

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    set_headless_mode(args.headless)
    init_taichi(num_envs=args.num_envs)
    cfg = PouringEnvCfg()
    cfg.domain_randomization.sampling_method = "fixed"
    if args.no_physics_obs is None:
        include_physics, no_physics = True, []
    elif not args.no_physics_obs or "all" in args.no_physics_obs:
        include_physics, no_physics = False, []
    else:
        include_physics, no_physics = True, list(args.no_physics_obs)
    cfg.observations.policy.include_physics_params = include_physics
    cfg.observations.policy.exclude_physics_params = no_physics
    cfg.domain_randomization.rho_range = ranges["rho"]
    cfg.domain_randomization.mu_range = ranges["mu"]
    cfg.domain_randomization.yield_stress_range = ranges["yield_stress"]
    cfg.domain_randomization.flow_index_range = ranges["flow_index"]
    # Pouring's fifth channel is the dimensional slip length used by both the
    # simulator boundary and observation normalization.
    cfg.domain_randomization.slip_length_range = ranges[WALL_PARAMETER]
    if args.speed_scale != 1.0:
        cfg.actions.action_scale_v = tuple(
            value * args.speed_scale for value in cfg.actions.action_scale_v
        )
    if randomize_ic:
        cfg.actions.randomize_agent_pos = True  # 类内姿态噪声(CRN 在材料间配对)

    env = gym.make(
        "Pouring-v0",
        num_envs=args.num_envs,
        seed=args.seed,
        device=str(device),
        material=args.material,
        render_mode=None if args.headless else "human",
        cfg=cfg,
    )
    env = RslRlVecEnvWrapper(env)
    setattr(env.unwrapped, "_cache_done_collection_rates_enabled", True)
    env_cfg = env.unwrapped.cfg
    max_steps = env_cfg.max_episode_length // max(int(getattr(env_cfg, "decimation", 1)), 1)

    physics_dim = 5
    agent_cfg = PouringPPORunnerCfg(seed=args.seed, device=str(device), num_steps_per_env=max_steps)
    agent_cfg.policy = RslRlPpoActorCriticCfg(
        physics_dim=physics_dim,
        physics_feature_dim=64,
        use_film=args.film,
    )
    train_cfg = agent_cfg.to_dict()
    train_cfg["policy"]["class_name"] = VisualActorCritic
    runner = OnPolicyRunner(env=env, train_cfg=train_cfg, log_dir=None, device=str(device))
    runner.load(str(checkpoint))
    policy = select_policy(runner, args.stochastic_eval, device)
    model = runner.alg.policy

    storage: Dict[str, List[np.ndarray]] = {
        "positions": [],
        "quaternions": [],
        "linear_velocities": [],
        "angular_velocities": [],
        "actions": [],
        "collection_rates": [],
    }
    if args.record_latent:
        storage["latent"] = []
    episode_rows: List[dict] = []

    for batch_start in range(0, len(samples), args.num_envs):
        batch_samples = samples[batch_start:batch_start + args.num_envs]
        actual_batch = len(batch_samples)
        padded = np.repeat(batch_samples[:1], args.num_envs, axis=0)
        padded[:actual_batch] = batch_samples
        params = {name: padded[:, column] for column, name in enumerate(PARAM_NAMES)}

        if crn_reset:
            # 每 batch(= 一个材料)复位前用同一 seed，使 reset 抽到相同的初始条件序列，
            # 副本 i 因而在所有材料间共享 IC（Common Random Numbers 配对）。
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
        env.reset()
        set_physics_params_batch(env, params)
        obs = env.get_observations()
        done = np.zeros(args.num_envs, dtype=bool)
        episode_buffers: Dict[str, List[List[np.ndarray | float]]] = {
            name: [[] for _ in range(args.num_envs)] for name in storage
        }
        final_rates = np.zeros(args.num_envs, dtype=np.float32)
        reward_sums = np.zeros(args.num_envs, dtype=np.float32)

        # The environment mutates persistent tensors during step/reset. Using
        # inference_mode would turn reassigned termination counters into
        # inference tensors, which cannot be zeroed by the next batch reset.
        with torch.no_grad():
            for _ in range(max_steps):
                rates = compute_collection_rates(env)
                positions, quaternions, linear_velocities, angular_velocities = capture_agent_state(env)
                latent = model._encode_obs(obs) if args.record_latent else None
                actions = policy(obs)
                actions_np = actions.detach().cpu().numpy().astype(np.float32)

                for env_id in range(actual_batch):
                    if done[env_id]:
                        continue
                    episode_buffers["positions"][env_id].append(positions[env_id])
                    episode_buffers["quaternions"][env_id].append(quaternions[env_id])
                    episode_buffers["linear_velocities"][env_id].append(linear_velocities[env_id])
                    episode_buffers["angular_velocities"][env_id].append(angular_velocities[env_id])
                    episode_buffers["actions"][env_id].append(actions_np[env_id])
                    episode_buffers["collection_rates"][env_id].append(float(rates[env_id]))
                    if latent is not None:
                        episode_buffers["latent"][env_id].append(
                            latent[env_id].detach().cpu().numpy().astype(np.float32)
                        )
                    final_rates[env_id] = rates[env_id]

                obs, reward, dones, extras = env.step(actions)
                reward_np = reward.detach().cpu().numpy().reshape(args.num_envs, -1)[:, 0]
                reward_sums[~done] += reward_np[~done]
                dones_np = dones.detach().cpu().numpy().astype(bool).reshape(-1)
                newly_done = dones_np & ~done
                cached_rates = getattr(env.unwrapped, "_last_done_collection_rates", {}) or {}
                for env_id in np.flatnonzero(newly_done):
                    final_rates[env_id] = float(cached_rates.get(int(env_id), final_rates[env_id]))
                done |= dones_np
                if done[:actual_batch].all():
                    break

        for local_index in range(actual_batch):
            global_index = batch_start + local_index
            length = append_episode(storage, episode_buffers, local_index)
            sample = batch_samples[local_index]
            episode_rows.append({
                "episode_id": global_index,
                **{name: float(sample[column]) for column, name in enumerate(PARAM_NAMES)},
                "length": length,
                "final_collection_rate": float(final_rates[local_index]),
                "episode_reward": float(reward_sums[local_index]),
                **row_extras[global_index],
            })
        print(f"Collected {min(batch_start + actual_batch, len(samples))}/{len(samples)} episodes")

    lengths = np.asarray([len(array) for array in storage["positions"]], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    arrays = {name: np.concatenate(chunks, axis=0) for name, chunks in storage.items()}
    np.savez_compressed(output_dir / "trajectories.npz", episode_offsets=offsets, **arrays)
    with (output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(episode_rows[0]))
        writer.writeheader()
        writer.writerows(episode_rows)
    metadata = {
        "checkpoint": str(checkpoint),
        "design": args.design,
        "num_samples": len(samples),
        "num_envs": args.num_envs,
        "seed": args.seed,
        "ranges": ranges,
        "record_latent": args.record_latent,
        "film": args.film,
        "speed_scale": args.speed_scale,
        "no_physics_obs": (["all"] if not include_physics else no_physics),
        "max_steps": max_steps,
        "action_scale_v": list(cfg.actions.action_scale_v),
        "material_classes": list(args.material_classes) if args.design == "classes" else None,
        "slip_length_map": slip_length_map if args.design in ("classes", "oat") else None,
        "crn_paired": crn_reset,
        "randomize_agent_pos": randomize_ic,
        "oat_param": args.oat_param if args.design == "oat" else None,
        "oat_nominal": args.oat_nominal if args.design == "oat" else None,
        "reference_materials": {
            name: {
                "rho": float(macros.RHO[getattr(macros, name)]),
                "mu": float(macros.MU[getattr(macros, name)]),
                "yield_stress": float(macros.YIELD_STRESS[getattr(macros, name)]),
                "flow_index": float(macros.FLOW_INDEX[getattr(macros, name)]),
            }
            for name in REFERENCE_MATERIAL_NAMES
        },
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved trajectory dataset to {output_dir}")


if __name__ == "__main__":
    main()
