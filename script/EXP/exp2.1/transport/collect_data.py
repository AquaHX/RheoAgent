#!/usr/bin/env python3
"""Collect paired Sobol sensitivity data for a Transport policy.

The five sampled variables are ``mu``, ``rho``, ``yield_stress``,
``flow_index``, and ``slip_length``. Their ranges and linear/log sampling modes
come from ``TransportEnvCfg``. With five variables and no second-order terms,
SALib generates ``7 * --num_samples`` Saltelli rows.

Rows are evaluated through a dynamic lane queue, so ``--num_envs`` controls GPU
parallelism and completed lanes are immediately refilled with waiting rows.
Evaluation completion is independent of Transport's training success threshold:
the first time the bowl enters ``--arrival_radius``, a fixed
``--observation_seconds`` collection window starts. The lane completes after
that full window even when collection is below 95%. Saved traces share one
fixed shape; samples after evaluation completion remain ``NaN`` while that
lane starts the next row.
By default, all rows use Transport's configured fixed initial route. Pass
``--paired_random_positions`` to generate one seeded random route per Saltelli
group instead; the seven rows in that group reuse the same route. Add
``--fixed_route_distance`` to keep those random routes at one exact XZ distance.

Provide one or more model inputs (``--oracle``, ``--blind_all``,
``--blind_<parameter>``, or ``--only_<parameter>``). All requested checkpoints
share the generated Sobol rows and route plan, and each model receives the same
zero-masked physical observation columns used by its training ablation.

Example:
    python script/EXP/exp2.1/transport/collect_data.py \
        --oracle logs/rsl_rl/transport_run/<run>/model_1000.pt \
        --blind_all logs/rsl_rl/transport_run/<blind-all-run>/model_1000.pt \
        --num_samples 256 --num_envs 60 \
        --horizon_seconds 5 --hold_seconds 2 \
        --speed_scale 2.0 --headless
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
TRANSPORT_SCRIPT_DIR = SCRIPT_DIR
PROJECT_ROOT = SCRIPT_DIR.parents[3]
SOURCE_DIR = PROJECT_ROOT / "source"
for path in (SOURCE_DIR, TRANSPORT_SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from eval_fair_transport import (  # noqa: E402
    FixedHorizonTerminationsCfg,
    _checkpoint_sha256,
    compute_motion_metrics,
    compute_target_progress_speed,
    resolve_checkpoint,
    restricted_mean_time_to_event,
)


PARAMETER_NAMES = ("mu", "rho", "yield_stress", "flow_index", "slip_length")
PHYSICS_OBS_INDICES = {
    "rho": -5,
    "mu": -4,
    "yield_stress": -3,
    "flow_index": -2,
    "slip_length": -1,
}
ROWS_PER_SALTELLI_GROUP = len(PARAMETER_NAMES) + 2
FIRST_COLLECTION_THRESHOLD = 0.90
SCHEMA_VERSION = 4


def compute_collection_metrics(
    collection_trace: np.ndarray,
    *,
    control_dt: float,
    threshold: float,
    hysteresis_threshold: float,
    hold_seconds: float,
) -> dict[str, np.ndarray]:
    """Compute collection metrics with Transport training step semantics.

    ``eval_fair_transport`` has a legacy retention-window convention that
    samples both endpoints. Sensitivity collection must match
    ``update_transport_state`` exactly, where the first post-step threshold
    sample counts as hold step one. Keep this evaluator-specific definition
    local so fair evaluation remains unchanged.
    """
    trace = np.asarray(collection_trace, dtype=np.float64)
    if trace.ndim != 2:
        raise ValueError("collection_trace must have shape (steps, episodes)")
    if control_dt <= 0.0:
        raise ValueError("control_dt must be greater than zero")
    if hold_seconds <= 0.0:
        raise ValueError("hold_seconds must be greater than zero")
    if not 0.0 <= hysteresis_threshold <= threshold <= 1.0:
        raise ValueError(
            "thresholds must satisfy 0 <= hysteresis_threshold <= threshold <= 1"
        )

    hold_samples = max(1, int(math.ceil(hold_seconds / control_dt - 1e-9)))
    num_steps, num_episodes = trace.shape
    first_step = np.full(num_episodes, -1, dtype=np.int64)
    strict_completion = np.full(num_episodes, -1, dtype=np.int64)
    hysteresis_completion = np.full(num_episodes, -1, dtype=np.int64)
    strict_count = np.zeros(num_episodes, dtype=np.int64)
    hysteresis_count = np.zeros(num_episodes, dtype=np.int64)
    hysteresis_active = np.zeros(num_episodes, dtype=bool)
    comparison_epsilon = 1e-7

    for step_index in range(num_steps):
        step = step_index + 1
        values = trace[step_index]
        enters = np.isfinite(values) & (
            values >= threshold - comparison_epsilon
        )
        first_step[(first_step < 0) & enters] = step

        strict_count = np.where(enters, strict_count + 1, 0)
        newly_strict = (strict_completion < 0) & (strict_count >= hold_samples)
        strict_completion[newly_strict] = step

        hysteresis_active |= enters
        remains = hysteresis_active & (
            values >= hysteresis_threshold - comparison_epsilon
        )
        hysteresis_count = np.where(remains, hysteresis_count + 1, 0)
        hysteresis_active &= values >= hysteresis_threshold - comparison_epsilon
        newly_hysteresis = (
            (hysteresis_completion < 0) & (hysteresis_count >= hold_samples)
        )
        hysteresis_completion[newly_hysteresis] = step

    first_time = np.where(first_step >= 0, first_step * control_dt, np.nan)
    threshold_observed = first_step >= 0
    observation_end_step = np.zeros(num_episodes, dtype=np.int64)
    for episode in range(num_episodes):
        finite_indices = np.flatnonzero(np.isfinite(trace[:, episode]))
        if finite_indices.size:
            observation_end_step[episode] = int(finite_indices[-1]) + 1
    observed_time = np.where(
        threshold_observed,
        first_time,
        observation_end_step * control_dt,
    )
    retention_complete = np.zeros(num_episodes, dtype=bool)
    retention_observed_steps = np.zeros(num_episodes, dtype=np.int64)
    retention_mean = np.full(num_episodes, np.nan, dtype=np.float64)
    retention_min = np.full(num_episodes, np.nan, dtype=np.float64)
    retention_coverage = np.full(num_episodes, np.nan, dtype=np.float64)
    for episode in np.flatnonzero(threshold_observed):
        start = first_step[episode] - 1
        requested_stop = start + hold_samples
        stop = min(requested_stop, num_steps)
        window = trace[start:stop, episode]
        finite = np.isfinite(window)
        retention_complete[episode] = (
            requested_stop <= num_steps and bool(np.all(finite))
        )
        retention_observed_steps[episode] = int(np.count_nonzero(finite))
        if finite.any():
            observed = window[finite]
            retention_mean[episode] = float(np.mean(observed))
            retention_min[episode] = float(np.min(observed))
            retention_coverage[episode] = float(
                np.mean(observed >= threshold - comparison_epsilon)
            )
    final_collection = np.full(num_episodes, np.nan, dtype=np.float64)
    peak_collection = np.full(num_episodes, np.nan, dtype=np.float64)
    for episode in range(num_episodes):
        finite_indices = np.flatnonzero(np.isfinite(trace[:, episode]))
        if finite_indices.size:
            values = trace[finite_indices, episode]
            final_collection[episode] = float(values[-1])
            peak_collection[episode] = float(np.max(values))
    return {
        "first_threshold_step": first_step,
        "first_threshold_time": first_time,
        "threshold_observed": threshold_observed,
        "observed_time": observed_time,
        "strict_stable_success": strict_completion >= 0,
        "strict_completion_step": strict_completion,
        "hysteresis_stable_success": hysteresis_completion >= 0,
        "hysteresis_completion_step": hysteresis_completion,
        "retention_window_complete": retention_complete,
        "retention_observed_steps": retention_observed_steps,
        "retention_mean": retention_mean,
        "retention_min": retention_min,
        "retention_coverage": retention_coverage,
        "fixed_horizon_collection": final_collection,
        "peak_collection": peak_collection,
    }


def compute_arrival_window_collection_metrics(
    collection_trace: np.ndarray,
    *,
    arrival_steps: np.ndarray,
    control_dt: float,
    window_seconds: float,
    averaging_seconds: float | None = None,
) -> dict[str, np.ndarray]:
    """Average collection over one fixed window starting at first bowl arrival."""
    trace = np.asarray(collection_trace, dtype=np.float64)
    arrivals = np.asarray(arrival_steps, dtype=np.int64)
    if trace.ndim != 2:
        raise ValueError("collection_trace must have shape (steps, episodes)")
    if arrivals.shape != (trace.shape[1],):
        raise ValueError("arrival_steps must match the collection episode count")
    if control_dt <= 0.0 or window_seconds <= 0.0:
        raise ValueError("control_dt and window_seconds must be positive")
    if averaging_seconds is not None and not 0.0 < averaging_seconds <= window_seconds:
        raise ValueError("averaging_seconds must be positive and no greater than window_seconds")

    window_samples = max(
        1, int(math.ceil(window_seconds / control_dt - 1e-9))
    )
    averaging_samples = (
        window_samples
        if averaging_seconds is None
        else max(1, int(math.ceil(averaging_seconds / control_dt - 1e-9)))
    )
    num_steps, num_episodes = trace.shape
    complete = np.zeros(num_episodes, dtype=bool)
    observed_steps = np.zeros(num_episodes, dtype=np.int64)
    collection_mean = np.full(num_episodes, np.nan, dtype=np.float64)
    collection_min = np.full(num_episodes, np.nan, dtype=np.float64)

    for episode in np.flatnonzero(arrivals >= 1):
        start = int(arrivals[episode]) - 1
        stop = min(start + window_samples, num_steps)
        window = trace[start:stop, episode]
        finite = np.isfinite(window)
        observed_steps[episode] = int(np.count_nonzero(finite))
        complete[episode] = (
            len(window) == window_samples and bool(np.all(finite))
        )
        if complete[episode]:
            averaging_window = window[-averaging_samples:]
            collection_mean[episode] = float(np.mean(averaging_window))
            collection_min[episode] = float(np.min(averaging_window))

    completion_step = np.where(
        complete, arrivals + window_samples - 1, -1
    ).astype(np.int64)

    return {
        "arrival_window_complete": complete,
        "arrival_window_completion_step": completion_step,
        "arrival_window_observed_steps": observed_steps,
        "arrival_window_collection_mean": collection_mean,
        "arrival_window_collection_min": collection_min,
    }


def compute_average_collection_rate_per_second(
    collection_rate: np.ndarray,
    arrival_time_s: np.ndarray,
) -> np.ndarray:
    """Return collection rate divided by positive first-arrival time."""
    collection = np.asarray(collection_rate, dtype=np.float32)
    arrival_time = np.asarray(arrival_time_s, dtype=np.float32)
    if collection.shape != arrival_time.shape:
        raise ValueError("collection_rate and arrival_time_s must have matching shapes")
    result = np.full(collection.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(collection) & np.isfinite(arrival_time) & (arrival_time > 0.0)
    result[valid] = collection[valid] / arrival_time[valid]
    return result


def arrival_window_complete_mask(
    lane_steps: np.ndarray,
    first_arrival_steps: np.ndarray,
    *,
    observation_steps: int,
) -> np.ndarray:
    """Return lanes whose first-arrival observation window is complete."""
    steps = np.asarray(lane_steps, dtype=np.int64)
    arrivals = np.asarray(first_arrival_steps, dtype=np.int64)
    if steps.shape != arrivals.shape:
        raise ValueError("lane_steps and first_arrival_steps must share a shape")
    if observation_steps <= 0:
        raise ValueError("observation_steps must be positive")
    return (arrivals >= 1) & (steps - arrivals + 1 >= observation_steps)


def get_parameter_config(cfg) -> dict[str, dict[str, Any]]:
    """Read sensitivity ranges and scale modes from a Transport config."""
    from rheo.utils.physics_normalization import (
        get_friction_log_scale,
        get_mu_log_scale,
        get_physics_parameter_ranges,
    )

    ranges = get_physics_parameter_ranges(cfg)
    return {
        "mu": {"range": ranges["mu"], "log_scale": get_mu_log_scale(cfg)},
        "rho": {"range": ranges["rho"], "log_scale": False},
        "yield_stress": {
            "range": ranges["yield_stress"],
            "log_scale": False,
        },
        "flow_index": {"range": ranges["flow_index"], "log_scale": False},
        "slip_length": {
            "range": ranges["friction"],
            "log_scale": get_friction_log_scale(cfg),
        },
    }


def generate_sobol_samples(
    *,
    base_sample_count: int,
    seed: int,
    parameter_config: Mapping[str, Mapping[str, Any]],
) -> np.ndarray:
    """Generate a Saltelli matrix in physical units using Transport ranges."""
    if base_sample_count <= 0:
        raise ValueError("base_sample_count must be greater than zero")
    try:
        from SALib.sample import sobol as sobol_sampler
    except ImportError as exc:
        raise RuntimeError("SALib is required for Transport sensitivity sampling") from exc

    bounds = []
    for name in PARAMETER_NAMES:
        low, high = map(float, parameter_config[name]["range"])
        if not np.isfinite(low) or not np.isfinite(high) or low >= high:
            raise ValueError(f"invalid range for {name}: {(low, high)}")
        if parameter_config[name]["log_scale"]:
            if low <= 0.0:
                raise ValueError(f"log-scale range for {name} must be positive")
            bounds.append([math.log10(low), math.log10(high)])
        else:
            bounds.append([low, high])

    problem = {
        "num_vars": len(PARAMETER_NAMES),
        "names": list(PARAMETER_NAMES),
        "bounds": bounds,
    }
    samples = sobol_sampler.sample(
        problem,
        base_sample_count,
        calc_second_order=False,
        seed=seed,
    )
    for column, name in enumerate(PARAMETER_NAMES):
        if parameter_config[name]["log_scale"]:
            samples[:, column] = 10.0 ** samples[:, column]
    return np.asarray(samples, dtype=np.float32)


def generate_group_paired_routes(
    *,
    base_sample_count: int,
    rows_per_group: int,
    position_range_x: tuple[float, float],
    position_range_z: tuple[float, float],
    min_distance: float,
    height: float,
    seed: int,
    fixed_distance: float | None = None,
) -> dict[str, np.ndarray]:
    """Generate one random route per Saltelli group and repeat it by row."""
    if base_sample_count <= 0 or rows_per_group <= 0:
        raise ValueError("base_sample_count and rows_per_group must be positive")
    rng = np.random.default_rng(seed)
    if fixed_distance is None:
        from rheo_env.transport.transport_env import sample_route_pairs

        starts, targets = sample_route_pairs(
            num_routes=base_sample_count,
            position_range_x=position_range_x,
            position_range_z=position_range_z,
            min_distance=min_distance,
            height=height,
            rng=rng,
        )
    else:
        starts, targets = sample_fixed_distance_route_pairs(
            num_routes=base_sample_count,
            position_range_x=position_range_x,
            position_range_z=position_range_z,
            min_distance=min_distance,
            route_distance=fixed_distance,
            height=height,
            rng=rng,
        )
    distances = np.linalg.norm(targets[:, [0, 2]] - starts[:, [0, 2]], axis=1)
    return {
        "starts": np.repeat(starts, rows_per_group, axis=0),
        "targets": np.repeat(targets, rows_per_group, axis=0),
        "route_distance": np.repeat(distances, rows_per_group),
        "group_id": np.repeat(
            np.arange(base_sample_count, dtype=np.int32), rows_per_group
        ),
        "row_in_group": np.tile(
            np.arange(rows_per_group, dtype=np.int32), base_sample_count
        ),
    }


def sample_fixed_distance_route_pairs(
    *,
    num_routes: int,
    position_range_x: tuple[float, float],
    position_range_z: tuple[float, float],
    min_distance: float,
    route_distance: float,
    height: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample random XZ routes with one exact start-to-target distance."""
    if num_routes < 0:
        raise ValueError("num_routes must be non-negative")
    x_low, x_high = map(float, position_range_x)
    z_low, z_high = map(float, position_range_z)
    width = x_high - x_low
    depth = z_high - z_low
    if width < 0.0 or depth < 0.0:
        raise ValueError("route position range lower bounds must not exceed upper bounds")
    if width == 0.0 and depth == 0.0:
        raise ValueError("at least one route position range must have positive width")
    distance = float(route_distance)
    max_distance = float(math.hypot(width, depth))
    if not math.isfinite(distance) or distance < float(min_distance):
        raise ValueError(
            f"fixed route distance must be finite and at least {min_distance:g} m"
        )
    if distance > max_distance:
        raise ValueError(
            f"fixed route distance {distance:g} m exceeds the feasible maximum "
            f"{max_distance:g} m"
        )

    # In one quadrant, feasible directions satisfy both
    # distance*cos(angle) <= width and distance*sin(angle) <= depth.
    min_angle = math.acos(min(1.0, width / distance))
    max_angle = math.asin(min(1.0, depth / distance))
    if min_angle > max_angle + 1e-12:
        raise ValueError("fixed route distance is not geometrically feasible")
    angles = rng.uniform(min_angle, max_angle, size=num_routes)
    signs = rng.choice(np.asarray((-1.0, 1.0)), size=(num_routes, 2))
    offsets = distance * signs * np.column_stack((np.cos(angles), np.sin(angles)))
    if width == 0.0:
        offsets[:, 0] = 0.0
    if depth == 0.0:
        offsets[:, 1] = 0.0

    lower = np.asarray((x_low, z_low), dtype=np.float64)
    upper = np.asarray((x_high, z_high), dtype=np.float64)
    start_lower = np.maximum(lower, lower - offsets)
    start_upper = np.minimum(upper, upper - offsets)
    start_xz = rng.uniform(start_lower, start_upper)
    target_xz = start_xz + offsets
    starts = np.column_stack(
        (start_xz[:, 0], np.full(num_routes, height), start_xz[:, 1])
    )
    targets = np.column_stack(
        (target_xz[:, 0], np.full(num_routes, height), target_xz[:, 1])
    )
    return starts.astype(np.float32), targets.astype(np.float32)


def generate_fixed_route_plan(
    *,
    base_sample_count: int,
    rows_per_group: int,
    start: Sequence[float],
    target: Sequence[float],
) -> dict[str, np.ndarray]:
    """Repeat one configured start/target route for every sensitivity row."""
    if base_sample_count <= 0 or rows_per_group <= 0:
        raise ValueError("base_sample_count and rows_per_group must be positive")
    start_array = np.asarray(start, dtype=np.float32)
    target_array = np.asarray(target, dtype=np.float32)
    if start_array.shape != (3,) or target_array.shape != (3,):
        raise ValueError("start and target must each have shape (3,)")

    total_rows = base_sample_count * rows_per_group
    starts = np.repeat(start_array[None, :], total_rows, axis=0)
    targets = np.repeat(target_array[None, :], total_rows, axis=0)
    distance = float(np.linalg.norm(target_array[[0, 2]] - start_array[[0, 2]]))
    return {
        "starts": starts,
        "targets": targets,
        "route_distance": np.full(total_rows, distance, dtype=np.float32),
        "group_id": np.repeat(
            np.arange(base_sample_count, dtype=np.int32), rows_per_group
        ),
        "row_in_group": np.tile(
            np.arange(rows_per_group, dtype=np.int32), base_sample_count
        ),
    }


def configured_route(cfg) -> tuple[np.ndarray, np.ndarray]:
    """Return Transport's deterministic configured start and target route."""
    start = np.asarray(cfg.actions.init_pos, dtype=np.float32)
    target = np.asarray(
        (
            float(cfg.task.route_position_range_x[1]),
            float(cfg.task.target_height),
            float(sum(cfg.task.route_position_range_z) / 2.0),
        ),
        dtype=np.float32,
    )
    return start, target


def iter_batch_slices(*, total_rows: int, num_lanes: int) -> Iterator[slice]:
    """Yield contiguous row slices sized for the available vector lanes."""
    if total_rows <= 0 or num_lanes <= 0:
        raise ValueError("total_rows and num_lanes must be positive")
    for start in range(0, total_rows, num_lanes):
        yield slice(start, min(start + num_lanes, total_rows))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transport sensitivity collection across Oracle and ablation models"
    )
    parser.add_argument(
        "--oracle",
        default=None,
        help="Oracle checkpoint with all five physical observations",
    )
    parser.add_argument(
        "--blind_all",
        dest="blind_all",
        default=None,
        help="Blind-All checkpoint; all five physical observation columns are masked",
    )
    for name in PARAMETER_NAMES:
        parser.add_argument(
            f"--blind_{name}",
            dest=f"blind_{name}",
            default=None,
            help=f"Blind-{name} checkpoint; only {name} is excluded from observations",
        )
    parser.add_argument(
        "--blind_friction",
        dest="blind_slip_length",
        default=None,
        help="Alias for --blind_slip_length",
    )
    for name in PARAMETER_NAMES:
        parser.add_argument(
            f"--only_{name}",
            dest=f"only_{name}",
            default=None,
            help=f"Only-{name} checkpoint; all other physical observations are masked",
        )
    parser.add_argument(
        "--only_friction",
        dest="only_slip_length",
        default=None,
        help="Alias for --only_slip_length",
    )
    parser.add_argument(
        "--num_samples",
        dest="num_samples",
        type=int,
        default=32,
        help="SALib base size N; evaluation contains 7N parameter rows",
    )
    parser.add_argument(
        "--num_envs",
        dest="num_envs",
        type=int,
        default=60,
        help="Maximum parallel GPU lanes used for batched evaluation",
    )
    parser.add_argument(
        "--horizon_seconds",
        type=float,
        default=None,
        help="Evaluation horizon; defaults to Transport's configured episode length",
    )
    parser.add_argument(
        "--hold_seconds",
        type=float,
        default=None,
        help="95% stability diagnostic duration; defaults to Transport task config",
    )
    parser.add_argument(
        "--observation_seconds",
        type=float,
        default=2.0,
        help="Collection averaging duration after first bowl arrival (default: 2.0)",
    )
    parser.add_argument(
        "--collection_threshold",
        type=float,
        default=None,
        help="Collection threshold; defaults to Transport task config",
    )
    parser.add_argument(
        "--hysteresis_threshold",
        type=float,
        default=None,
        help="Hysteresis threshold; defaults to collection threshold minus 0.02",
    )
    parser.add_argument("--arrival_radius", type=float, default=0.03)
    parser.add_argument(
        "--speed_scale",
        dest="speed_scale",
        type=float,
        default=1.0,
        help="External multiplier for configured action limits (default: 1.0)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--paired_random_positions",
        dest="paired_random_positions",
        action="store_true",
        help=(
            "Generate one seeded random start/target route per Saltelli group "
            "and reuse it for that group's seven parameter rows. By default, "
            "all rows use the configured fixed Transport route."
        ),
    )
    parser.add_argument(
        "--fixed_route_distance",
        dest="fixed_route_distance",
        type=float,
        default=None,
        help=(
            "Exact XZ distance in metres for random paired routes; requires "
            "--paired_random_positions"
        ),
    )
    parser.add_argument("--film", action="store_true")
    parser.add_argument(
        "--stochastic_eval",
        action="store_true",
        help="Use stochastic policy actions instead of deterministic inference",
    )
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--headless", dest="headless", action="store_true")
    parser.add_argument("--render", dest="headless", action="store_false")
    parser.set_defaults(headless=True)
    return parser.parse_args(argv)


def _default_output_dir() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return PROJECT_ROOT / "outputs" / f"transport_sensitivity_{timestamp}"


def _safe_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    return float(np.mean(values[finite])) if finite.any() else float("nan")


def _step_times(steps: np.ndarray, control_dt: float) -> np.ndarray:
    steps = np.asarray(steps, dtype=np.int64)
    return np.where(steps >= 0, steps * control_dt, np.nan)


def require_target_distance_reward(rewards_cfg: Any) -> None:
    """Require Transport's distance-progress reward for evaluation."""
    distance_reward = getattr(rewards_cfg, "target_distance_reward", None)
    if distance_reward is None or distance_reward.func is None:
        raise ValueError(
            "Transport sensitivity evaluation requires target_distance_reward"
        )


def _reset_batch_runtime_state(env, env_ids: np.ndarray | None = None) -> None:
    """Reset runtime state for a full batch or selected dynamic lanes."""
    import torch

    unwrapped = env.unwrapped
    full_reset = env_ids is None
    if full_reset:
        if hasattr(unwrapped, "_reset_runtime_state"):
            unwrapped._reset_runtime_state()
        if hasattr(unwrapped, "_on_full_reset_clear_caches"):
            unwrapped._on_full_reset_clear_caches()
        unwrapped._rollout_step_counter = 0
        unwrapped._rollouts_since_pool_refresh = 0
        unwrapped._physics_pool_calls_since_refresh = 0
        selected = None
    else:
        selected = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        if selected.size == 0:
            return
        selected_list = selected.tolist()
        selected_t = torch.as_tensor(
            selected, dtype=torch.long, device=unwrapped.device
        )
        if hasattr(unwrapped, "_reset_runtime_state"):
            unwrapped._reset_runtime_state(selected_list)
        if hasattr(unwrapped, "_on_partial_reset_clear_caches"):
            unwrapped._on_partial_reset_clear_caches(selected_list, selected_t)

    # These dictionaries are not per-env tensors, so the standard partial
    # reset hook cannot remove their selected keys for us.
    for name in (
        "_target_region_last_count_per_env",
        "_pour_over_counters",
    ):
        cache = getattr(unwrapped, name, None)
        if isinstance(cache, dict):
            if selected is None:
                cache.clear()
            else:
                for env_id in selected.tolist():
                    cache.pop(int(env_id), None)

    unwrapped._cached_rl_state = None
    unwrapped._last_done_collection_rates = {}
    unwrapped._last_done_collection_rates_error = None
    tensor_names = (
        "_env_step_counters",
        "_env_done_flags",
        "_terminated_buffer",
        "_truncated_buffer",
        "_reward_buffer",
    )
    for name in tensor_names:
        value = getattr(unwrapped, name, None)
        if value is not None:
            if selected is None:
                value.zero_()
            else:
                value[selected_t] = 0
    if unwrapped._last_actions_tensor is not None:
        # Policy inference can leave an inference tensor here; mutate it in
        # inference mode so reset remains valid for both tensor kinds.
        with torch.inference_mode():
            if selected is None:
                unwrapped._last_actions_tensor.zero_()
            else:
                unwrapped._last_actions_tensor[selected_t] = 0.0

    reward_sums = getattr(env, "_cur_reward_sums", None)
    if reward_sums is not None:
        if selected is None:
            reward_sums.zero_()
        else:
            reward_sums[selected_t] = 0.0
    for term_sum in getattr(env, "_cur_term_sums", {}).values():
        if selected is None:
            term_sum.zero_()
        else:
            term_sum[selected_t] = 0.0
    if selected is None:
        env.episode_length_buf.zero_()
    else:
        env.episode_length_buf[selected_t] = 0


def _set_batch_state(
    env,
    *,
    row_indices: np.ndarray,
    samples: np.ndarray,
    routes: Mapping[str, np.ndarray],
    lane_ids: np.ndarray | None = None,
) -> None:
    """Assign rows to all lanes or to selected lanes in the dynamic queue."""
    unwrapped = env.unwrapped
    row_indices = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    if lane_ids is None:
        env_ids = np.arange(len(row_indices), dtype=np.int32)
        _reset_batch_runtime_state(env)
    else:
        env_ids = np.asarray(lane_ids, dtype=np.int32).reshape(-1)
        if len(env_ids) != len(row_indices):
            raise ValueError("lane_ids and row_indices must have equal length")
        _reset_batch_runtime_state(env, env_ids)
    if len(row_indices) == 0:
        return
    unwrapped.set_episode_initial_positions(
        env_ids,
        routes["starts"][row_indices],
        routes["targets"][row_indices],
    )
    values = samples[row_indices]
    unwrapped.set_physical_props(
        env_ids=env_ids,
        mu=values[:, 0],
        rho=values[:, 1],
        yield_stress=values[:, 2],
        flow_index=values[:, 3],
    )
    unwrapped.taichi_env.simulator.set_slip_length(
        env_ids=env_ids,
        slip_length=values[:, 4],
    )


def _refresh_observations_for_lanes(env, observations, lane_ids: np.ndarray) -> None:
    """Replace only selected lanes after dynamic task assignment."""
    import torch

    lane_ids = np.asarray(lane_ids, dtype=np.int64).reshape(-1)
    if lane_ids.size == 0:
        return
    refreshed = env.get_observations()
    lane_ids_t = torch.as_tensor(
        lane_ids, dtype=torch.long, device=observations["policy"].device
    )
    for key in refreshed.keys():
        if key not in observations:
            raise RuntimeError(f"refreshed observation contains unknown key: {key}")
        observations[key][lane_ids_t] = refreshed[key][lane_ids_t]


def evaluate_parameter_rows(
    *,
    env,
    policy,
    samples: np.ndarray,
    routes: Mapping[str, np.ndarray],
    horizon_steps: int,
    control_dt: float,
    arrival_radius: float,
    observation_seconds: float,
    device,
    description: str,
) -> dict[str, np.ndarray]:
    """Evaluate rows with a lane queue that refills as episodes finish.

    A row finishes after the bowl first enters the arrival radius and its fixed
    post-arrival observation window is complete. Transport's collection-based
    training success does not participate in evaluation termination.
    """
    import torch
    from tqdm import tqdm

    total_rows = len(samples)
    num_lanes = env.unwrapped.num_envs
    if total_rows <= 0:
        raise ValueError("samples must contain at least one parameter row")
    if horizon_steps <= 0 or control_dt <= 0.0 or observation_seconds <= 0.0:
        raise ValueError(
            "horizon_steps, control_dt, and observation_seconds must be positive"
        )
    if arrival_radius < 0.0:
        raise ValueError("arrival_radius must be non-negative")
    if total_rows < num_lanes:
        raise ValueError(
            f"samples has {total_rows} rows but the environment has {num_lanes} lanes"
        )
    collection = np.full((horizon_steps, total_rows), np.nan, dtype=np.float32)
    distance = np.full_like(collection, np.nan)
    horizontal_speed = np.full_like(collection, np.nan)
    horizontal_velocity_trace = np.full(
        (horizon_steps, total_rows, 2), np.nan, dtype=np.float32
    )
    effective_speed = np.full_like(collection, np.nan)
    horizontal_acceleration = np.full_like(collection, np.nan)
    invalid = np.zeros(total_rows, dtype=bool)
    effector = env.unwrapped.agent.effectors[0]
    lane_rows = np.full(num_lanes, -1, dtype=np.int64)
    lane_steps = np.zeros(num_lanes, dtype=np.int32)
    lane_arrival_steps = np.full(num_lanes, -1, dtype=np.int32)
    observation_steps = max(
        1, int(math.ceil(observation_seconds / control_dt - 1e-9))
    )
    next_row = num_lanes
    initial_rows = np.arange(num_lanes, dtype=np.int64)
    lane_rows[:] = initial_rows

    # The wrapper normally resets once during construction, but make the
    # evaluator boundary explicit so a reused environment cannot carry over
    # simulator time, episode counters, or task state from a previous model.
    env.reset()
    _set_batch_state(
        env,
        row_indices=initial_rows,
        samples=samples,
        routes=routes,
    )
    observations = env.get_observations()
    completed_rows = 0

    with torch.inference_mode(), tqdm(
        total=total_rows,
        desc=description,
        ncols=80,
        unit="episode",
    ) as progress:
        while np.any(lane_rows >= 0):
            active = lane_rows >= 0
            active_rows = lane_rows.copy()
            actions = policy(observations)
            inactive = np.flatnonzero(~active)
            if inactive.size:
                inactive_t = torch.as_tensor(
                    inactive, dtype=torch.long, device=actions.device
                )
                actions[inactive_t] = 0.0

            observations, _reward, dones, extras = env.step(actions)
            lane_steps[active] += 1
            done = dones.detach().cpu().numpy().reshape(-1).astype(bool)
            invalid_step = np.zeros(num_lanes, dtype=bool)
            if isinstance(extras, dict):
                invalid_ids = np.asarray(
                    extras.get("invalid_envs", ()), dtype=np.int64
                )
                invalid_ids = invalid_ids[
                    (invalid_ids >= 0) & (invalid_ids < num_lanes)
                ]
                invalid_step[invalid_ids] = True

            state = env.unwrapped.transport_state
            if state is None:
                raise RuntimeError("Transport state was not updated")
            collection_state = state.collection_rate.detach().cpu().numpy()
            checkpoint_state = effector.get_ckpt(env_ids=None, device=device)
            positions = checkpoint_state["pos"].detach().cpu().numpy()
            velocities = checkpoint_state["v"].detach().cpu().numpy()
            horizontal_velocity = velocities[:, [0, 2]]
            all_distance = np.full(num_lanes, np.nan, dtype=np.float32)
            active_lanes = np.flatnonzero(active)
            if active_lanes.size:
                all_distance[active_lanes] = np.linalg.norm(
                    positions[active_lanes][:, [0, 2]]
                    - routes["targets"][active_rows[active_lanes]][:, [0, 2]],
                    axis=1,
                )
            newly_arrived = (
                active
                & (lane_arrival_steps < 0)
                & (all_distance <= arrival_radius + 1e-9)
            )
            lane_arrival_steps[newly_arrived] = lane_steps[newly_arrived]

            # Store this post-step state before any selected lane is reset.
            for lane in active_lanes:
                row = int(active_rows[lane])
                step_index = int(lane_steps[lane]) - 1
                collection[step_index, row] = collection_state[lane]
                distance[step_index, row] = all_distance[lane]
                horizontal_speed[step_index, row] = float(
                    np.linalg.norm(horizontal_velocity[lane])
                )
                horizontal_velocity_trace[step_index, row] = horizontal_velocity[lane]

            arrival_window_complete = active & arrival_window_complete_mask(
                lane_steps,
                lane_arrival_steps,
                observation_steps=observation_steps,
            )
            finished = active & (
                invalid_step
                | done
                | arrival_window_complete
                | (lane_steps >= horizon_steps)
            )
            finished_lanes = np.flatnonzero(finished)
            for lane in finished_lanes:
                row = int(active_rows[lane])
                is_invalid = bool(invalid_step[lane])
                invalid[row] |= is_invalid
                completed_rows += 1
            progress.update(len(finished_lanes))

            lane_rows[finished] = -1
            lane_steps[finished] = 0
            lane_arrival_steps[finished] = -1
            refill_count = min(len(finished_lanes), total_rows - next_row)
            refill_lanes = finished_lanes[:refill_count]
            if refill_lanes.size:
                refill_rows = np.arange(
                    next_row, next_row + len(refill_lanes), dtype=np.int64
                )
                next_row += len(refill_lanes)
                lane_rows[refill_lanes] = refill_rows
                _set_batch_state(
                    env,
                    row_indices=refill_rows,
                    samples=samples,
                    routes=routes,
                    lane_ids=refill_lanes,
                )
                _refresh_observations_for_lanes(env, observations, refill_lanes)

    collection[:, invalid] = np.nan
    distance[:, invalid] = np.nan
    horizontal_speed[:, invalid] = np.nan
    horizontal_velocity_trace[:, invalid] = np.nan
    velocity_delta = np.diff(
        horizontal_velocity_trace,
        axis=0,
        prepend=np.zeros((1, total_rows, 2), dtype=np.float32),
    )
    horizontal_acceleration = np.linalg.norm(velocity_delta, axis=2) / control_dt
    horizontal_acceleration[:, invalid] = np.nan
    effective_speed = compute_target_progress_speed(
        distance,
        initial_distance=routes["route_distance"],
        control_dt=control_dt,
    )

    return {
        "collection_rate": collection,
        "agent_target_distance_m": distance,
        "horizontal_speed_mps": horizontal_speed,
        "effective_target_speed_mps": effective_speed,
        "horizontal_acceleration_mps2": horizontal_acceleration,
        "invalid_episode": invalid,
    }


def build_episode_rows(
    *,
    samples: np.ndarray,
    routes: Mapping[str, np.ndarray],
    first90_metrics: Mapping[str, np.ndarray],
    collection_metrics: Mapping[str, np.ndarray],
    arrival_collection_metrics: Mapping[str, np.ndarray],
    motion_metrics: Mapping[str, np.ndarray],
    invalid_episodes: np.ndarray,
    control_dt: float,
) -> list[dict[str, Any]]:
    """Build a flat table with one row per Saltelli parameter row."""
    strict_time = _step_times(
        collection_metrics["strict_completion_step"], control_dt
    )
    hysteresis_time = _step_times(
        collection_metrics["hysteresis_completion_step"], control_dt
    )
    rows = []
    for index, values in enumerate(samples):
        start = routes["starts"][index]
        target = routes["targets"][index]
        rows.append(
            {
                "sample_id": index,
                "saltelli_group_id": int(routes["group_id"][index]),
                "saltelli_row_in_group": int(routes["row_in_group"][index]),
                "mu": float(values[0]),
                "rho": float(values[1]),
                "yield_stress": float(values[2]),
                "flow_index": float(values[3]),
                "slip_length": float(values[4]),
                "start_x": float(start[0]),
                "start_z": float(start[2]),
                "target_x": float(target[0]),
                "target_z": float(target[2]),
                "route_distance_m": float(routes["route_distance"][index]),
                "invalid_episode": bool(invalid_episodes[index]),
                "agent_arrival_observed": bool(
                    motion_metrics["agent_arrival_observed"][index]
                ),
                "agent_arrival_time_s": float(
                    motion_metrics["agent_arrival_time"][index]
                ),
                "agent_arrival_observed_time_s": float(
                    motion_metrics["agent_arrival_observed_time"][index]
                ),
                "arrival_window_complete": bool(
                    arrival_collection_metrics["arrival_window_complete"][index]
                ),
                "arrival_window_observed_steps": int(
                    arrival_collection_metrics["arrival_window_observed_steps"][index]
                ),
                "evaluation_completion_time_s": float(
                    arrival_collection_metrics["arrival_window_completion_step"][index]
                    * control_dt
                )
                if arrival_collection_metrics["arrival_window_complete"][index]
                else float("nan"),
                "arrival_window_collection_mean": float(
                    arrival_collection_metrics["arrival_window_collection_mean"][index]
                ),
                "arrival_window_collection_min": float(
                    arrival_collection_metrics["arrival_window_collection_min"][index]
                ),
                "collection90_observed": bool(
                    first90_metrics["threshold_observed"][index]
                ),
                "first90_time_s": float(
                    first90_metrics["first_threshold_time"][index]
                ),
                "collection90_observed_time_s": float(
                    first90_metrics["observed_time"][index]
                ),
                "threshold_observed": bool(
                    collection_metrics["threshold_observed"][index]
                ),
                "first_threshold_time_s": float(
                    collection_metrics["first_threshold_time"][index]
                ),
                "threshold_observed_time_s": float(
                    collection_metrics["observed_time"][index]
                ),
                "strict_stable_success": bool(
                    collection_metrics["strict_stable_success"][index]
                ),
                "strict_completion_time_s": float(strict_time[index]),
                "hysteresis_stable_success": bool(
                    collection_metrics["hysteresis_stable_success"][index]
                ),
                "hysteresis_completion_time_s": float(hysteresis_time[index]),
                "retention_window_complete": bool(
                    collection_metrics["retention_window_complete"][index]
                ),
                "retention_observed_steps": int(
                    collection_metrics["retention_observed_steps"][index]
                ),
                "retention_mean": float(
                    collection_metrics["retention_mean"][index]
                ),
                "retention_min": float(collection_metrics["retention_min"][index]),
                "retention_coverage95": float(
                    collection_metrics["retention_coverage"][index]
                ),
                "fixed_horizon_collection": float(
                    collection_metrics["fixed_horizon_collection"][index]
                ),
                "peak_collection": float(
                    collection_metrics["peak_collection"][index]
                ),
                "transport_horizontal_speed_mean_mps": float(
                    motion_metrics["transport_horizontal_speed_mean"][index]
                ),
                "transport_effective_speed_mean_mps": float(
                    motion_metrics["transport_effective_speed_mean"][index]
                ),
                "transport_horizontal_speed_peak_mps": float(
                    motion_metrics["transport_horizontal_speed_peak"][index]
                ),
                "transport_horizontal_acceleration_mean_mps2": float(
                    motion_metrics["transport_horizontal_acceleration_mean"][index]
                ),
                "transport_horizontal_acceleration_peak_mps2": float(
                    motion_metrics["transport_horizontal_acceleration_peak"][index]
                ),
            }
        )
    return rows


def build_summary(
    rows: Sequence[Mapping[str, Any]], *, horizon: float
) -> dict[str, Any]:
    """Build an overall validity and outcome summary."""
    valid = [row for row in rows if not row["invalid_episode"]]
    if not valid:
        raise RuntimeError("all sensitivity episodes were numerically invalid")
    threshold_events = np.asarray(
        [row["threshold_observed"] for row in valid], dtype=bool
    )
    threshold_times = np.asarray(
        [row["threshold_observed_time_s"] for row in valid], dtype=np.float64
    )
    collection90_events = np.asarray(
        [row["collection90_observed"] for row in valid], dtype=bool
    )
    collection90_times = np.asarray(
        [row["collection90_observed_time_s"] for row in valid], dtype=np.float64
    )
    arrival_events = np.asarray(
        [row["agent_arrival_observed"] for row in valid], dtype=bool
    )
    arrival_times = np.asarray(
        [row["agent_arrival_observed_time_s"] for row in valid], dtype=np.float64
    )
    complete_retention = [row for row in valid if row["retention_window_complete"]]
    complete_arrival_windows = [
        row for row in valid if row["arrival_window_complete"]
    ]
    return {
        "total_rows": len(rows),
        "valid_rows": len(valid),
        "invalid_rate": 1.0 - len(valid) / len(rows),
        "agent_arrival_rate": float(np.mean(arrival_events)),
        "agent_arrival_rmst_s": restricted_mean_time_to_event(
            arrival_times, arrival_events, horizon=horizon
        ),
        "arrival_window_complete_rate": float(
            np.mean([row["arrival_window_complete"] for row in valid])
        ),
        "arrival_window_collection_mean": _safe_mean(
            np.asarray(
                [
                    row["arrival_window_collection_mean"]
                    for row in complete_arrival_windows
                ]
            )
        ),
        "arrival_window_collection_min_mean": _safe_mean(
            np.asarray(
                [
                    row["arrival_window_collection_min"]
                    for row in complete_arrival_windows
                ]
            )
        ),
        "threshold_rate": float(np.mean(threshold_events)),
        "threshold_rmst_s": restricted_mean_time_to_event(
            threshold_times, threshold_events, horizon=horizon
        ),
        "collection90_rate": float(np.mean(collection90_events)),
        "collection90_rmst_s": restricted_mean_time_to_event(
            collection90_times, collection90_events, horizon=horizon
        ),
        "strict_stable_rate": float(
            np.mean([row["strict_stable_success"] for row in valid])
        ),
        "hysteresis_stable_rate": float(
            np.mean([row["hysteresis_stable_success"] for row in valid])
        ),
        "retention_complete_rate": float(
            np.mean([row["retention_window_complete"] for row in valid])
        ),
        "retention_mean_complete_windows": _safe_mean(
            np.asarray([row["retention_mean"] for row in complete_retention])
        ),
        "fixed_horizon_collection_mean": _safe_mean(
            np.asarray([row["fixed_horizon_collection"] for row in valid])
        ),
        "transport_horizontal_speed_mean_mps": _safe_mean(
            np.asarray([row["transport_horizontal_speed_mean_mps"] for row in valid])
        ),
        "transport_effective_speed_mean_mps": _safe_mean(
            np.asarray([row["transport_effective_speed_mean_mps"] for row in valid])
        ),
        "transport_horizontal_acceleration_mean_mps2": _safe_mean(
            np.asarray(
                [
                    row["transport_horizontal_acceleration_mean_mps2"]
                    for row in valid
                ]
            )
        ),
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def model_specs_from_args(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Return requested checkpoints and their training-time observation masks."""
    specs: list[dict[str, Any]] = []
    if args.oracle:
        specs.append({"name": "oracle", "path": args.oracle, "excluded": ()})
    if args.blind_all:
        specs.append(
            {
                "name": "blind_all",
                "path": args.blind_all,
                "excluded": tuple(PARAMETER_NAMES),
            }
        )

    for name in PARAMETER_NAMES:
        path = getattr(args, f"blind_{name}", None)
        if path:
            specs.append({"name": f"blind_{name}", "path": path, "excluded": (name,)})

    for kept_name in PARAMETER_NAMES:
        path = getattr(args, f"only_{kept_name}", None)
        if path:
            specs.append(
                {
                    "name": f"only_{kept_name}",
                    "path": path,
                    "excluded": tuple(
                        name for name in PARAMETER_NAMES if name != kept_name
                    ),
                }
            )

    if not specs:
        raise ValueError(
            "at least one model is required; provide --oracle, --blind_all, "
            "--blind_<parameter>, or --only_<parameter>"
        )
    return specs


def select_eval_policy(runner, *, stochastic_eval: bool, device):
    """Return deterministic inference or stochastic training-style policy."""
    if stochastic_eval:
        runner.train_mode()
        runner.alg.policy.to(device)
        return runner.alg.policy.act
    return runner.get_inference_policy(device=device)


def mask_policy_observations(policy, excluded: Sequence[str]):
    """Mask physics columns for Blind/Only checkpoints before policy inference."""
    excluded = tuple(excluded)
    if not excluded:
        return policy
    unknown = set(excluded).difference(PHYSICS_OBS_INDICES)
    if unknown:
        raise ValueError(f"unknown physics observation names: {sorted(unknown)}")

    def masked_policy(observations):
        # TensorDict.clone keeps the environment's current observation intact;
        # this matters because the same observation object is reused by the
        # vector wrapper between model calls.
        modified = observations.clone()
        policy_obs = modified["policy"].clone()
        for name in excluded:
            policy_obs[:, PHYSICS_OBS_INDICES[name]] = 0.0
        modified["policy"] = policy_obs
        return policy(modified)

    return masked_policy


def _model_metadata(
    *,
    spec: Mapping[str, Any],
    checkpoint: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "model_name": str(spec["name"]),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _checkpoint_sha256(checkpoint),
        "excluded_physics_observations": list(spec["excluded"]),
        "stochastic_eval": bool(args.stochastic_eval),
    }


def _write_model_outputs(
    *,
    output_dir: Path,
    model_metadata: Mapping[str, Any],
    model_name: str,
    samples: np.ndarray,
    routes: Mapping[str, np.ndarray],
    traces: Mapping[str, np.ndarray],
    first90_metrics: Mapping[str, np.ndarray],
    collection_metrics: Mapping[str, np.ndarray],
    arrival_collection_metrics: Mapping[str, np.ndarray],
    motion_metrics: Mapping[str, np.ndarray],
    rows: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    control_dt: float,
) -> None:
    """Write one model's result files using the common Transport schema."""
    model_prefix = model_name
    _write_csv(output_dir / f"{model_prefix}_episodes.csv", rows)
    _write_csv(output_dir / f"{model_prefix}_summary.csv", [summary])
    strict_completion_time = _step_times(
        collection_metrics["strict_completion_step"], control_dt
    )
    hysteresis_completion_time = _step_times(
        collection_metrics["hysteresis_completion_step"], control_dt
    )

    result_kwargs = {
        "schema_version": np.asarray(SCHEMA_VERSION, dtype=np.int32),
        "model_name": np.asarray(model_name),
        "parameter_names": np.asarray(PARAMETER_NAMES),
        "parameters": samples,
        "base_sample_count": np.asarray(len(samples) // ROWS_PER_SALTELLI_GROUP, dtype=np.int32),
        "rows_per_group": np.asarray(ROWS_PER_SALTELLI_GROUP, dtype=np.int32),
        "saltelli_group_id": routes["group_id"],
        "saltelli_row_in_group": routes["row_in_group"],
        "starts": routes["starts"],
        "targets": routes["targets"],
        "route_distance_m": routes["route_distance"],
        "collection_rate": traces["collection_rate"].T,
        "agent_target_distance_m": traces["agent_target_distance_m"].T,
        "horizontal_speed_mps": traces["horizontal_speed_mps"].T,
        "effective_target_speed_mps": traces["effective_target_speed_mps"].T,
        "horizontal_acceleration_mps2": traces["horizontal_acceleration_mps2"].T,
        "invalid_episode": traces["invalid_episode"],
        "agent_arrival_observed": motion_metrics["agent_arrival_observed"],
        "agent_arrival_time_s": motion_metrics["agent_arrival_time"],
        "arrival_window_complete": arrival_collection_metrics[
            "arrival_window_complete"
        ],
        "arrival_window_observed_steps": arrival_collection_metrics[
            "arrival_window_observed_steps"
        ],
        "arrival_window_completion_step": arrival_collection_metrics[
            "arrival_window_completion_step"
        ],
        "arrival_window_collection_mean": arrival_collection_metrics[
            "arrival_window_collection_mean"
        ],
        "arrival_window_collection_min": arrival_collection_metrics[
            "arrival_window_collection_min"
        ],
        "collection90_observed": first90_metrics["threshold_observed"],
        "first90_time_s": first90_metrics["first_threshold_time"],
        "collection90_observed_time_s": first90_metrics["observed_time"],
        "threshold_observed": collection_metrics["threshold_observed"],
        "first_threshold_time_s": collection_metrics["first_threshold_time"],
        "threshold_observed_time_s": collection_metrics["observed_time"],
        "strict_stable_success": collection_metrics["strict_stable_success"],
        "strict_completion_step": collection_metrics["strict_completion_step"],
        "strict_completion_time_s": strict_completion_time,
        "hysteresis_stable_success": collection_metrics["hysteresis_stable_success"],
        "hysteresis_completion_step": collection_metrics["hysteresis_completion_step"],
        "hysteresis_completion_time_s": hysteresis_completion_time,
        "retention_window_complete": collection_metrics["retention_window_complete"],
        "retention_mean": collection_metrics["retention_mean"],
        "retention_min": collection_metrics["retention_min"],
        "retention_coverage95": collection_metrics["retention_coverage"],
        "fixed_horizon_collection": collection_metrics["fixed_horizon_collection"],
        "peak_collection": collection_metrics["peak_collection"],
        "transport_horizontal_speed_mean_mps": motion_metrics[
            "transport_horizontal_speed_mean"
        ],
        "transport_effective_speed_mean_mps": motion_metrics[
            "transport_effective_speed_mean"
        ],
        "transport_horizontal_acceleration_mean_mps2": motion_metrics[
            "transport_horizontal_acceleration_mean"
        ],
        "control_dt": np.asarray(control_dt),
    }
    result_path = output_dir / f"{model_prefix}_results.npz"
    np.savez_compressed(result_path, **result_kwargs)
    (output_dir / f"{model_prefix}_metadata.json").write_text(
        json.dumps(dict(model_metadata), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run_collection(args: argparse.Namespace) -> Path:
    if args.num_samples <= 0 or args.num_envs <= 0:
        raise ValueError("num_samples and num_envs must be positive")
    if args.speed_scale <= 0.0:
        raise ValueError("speed_scale must be positive")
    if args.fixed_route_distance is not None and not args.paired_random_positions:
        raise ValueError(
            "fixed_route_distance requires --paired_random_positions"
        )
    for name in ("horizon_seconds", "hold_seconds"):
        value = getattr(args, name)
        if value is not None and value <= 0.0:
            raise ValueError(f"{name} must be positive")

    import gymnasium as gym
    import shutil
    import torch

    from rheo import init_taichi
    from rheo.utils.misc import set_headless_mode, set_random_seed
    from rheo_env.rsl_rl_wrapper import RslRlVecEnvWrapper
    from rheo_env.utils import get_env_cfgs
    from rsl_rl.runners import OnPolicyRunner

    model_specs = model_specs_from_args(args)
    resolved_models = [
        (spec, resolve_checkpoint(spec["path"])) for spec in model_specs
    ]
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else _default_output_dir()
    )
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    env_info = get_env_cfgs("Transport-v0")
    cfg = env_info.env_cfg_cls()
    cfg.domain_randomization.sampling_method = "fixed"
    # The saved metric is the measured bowl-to-target distance. Keep the
    # matching progress reward enabled and do not depend on legacy Sinkhorn.
    require_target_distance_reward(cfg.rewards)
    cfg.actions.action_scale_v = tuple(
        value * args.speed_scale for value in cfg.actions.action_scale_v
    )
    control_dt = float(cfg.simulator_step_time) * int(cfg.decimation)
    configured_episode_steps = max(
        1, int(cfg.max_episode_length) // int(cfg.decimation)
    )
    requested_horizon_seconds = args.horizon_seconds
    if requested_horizon_seconds is None:
        horizon_steps = configured_episode_steps
    else:
        horizon_steps = max(
            1, int(math.ceil(requested_horizon_seconds / control_dt - 1e-9))
        )
    args.horizon_seconds = horizon_steps * control_dt
    args.hold_seconds = (
        float(cfg.task.success_hold_seconds)
        if args.hold_seconds is None
        else float(args.hold_seconds)
    )
    args.collection_threshold = (
        float(cfg.task.collection_threshold)
        if args.collection_threshold is None
        else float(args.collection_threshold)
    )
    args.hysteresis_threshold = (
        max(0.0, args.collection_threshold - 0.02)
        if args.hysteresis_threshold is None
        else float(args.hysteresis_threshold)
    )
    # Keep the threshold diagnostics aligned with the requested observation
    # duration. Evaluation completion itself is distance-based below.
    cfg.task.collection_threshold = args.collection_threshold
    cfg.task.success_hold_seconds = args.hold_seconds
    if args.hold_seconds > args.horizon_seconds:
        raise ValueError(
            "stability hold duration cannot exceed the evaluation horizon"
        )
    if not 0.0 < args.observation_seconds <= args.horizon_seconds:
        raise ValueError(
            "observation duration must be positive and not exceed the horizon"
        )
    if not (
        0.0
        <= args.hysteresis_threshold
        <= args.collection_threshold
        <= 1.0
    ):
        raise ValueError("collection thresholds are invalid")
    cfg.max_episode_length = (horizon_steps + 1) * int(cfg.decimation)
    cfg.terminations = FixedHorizonTerminationsCfg(
        time_out=cfg.terminations.time_out
    )

    parameter_config = get_parameter_config(cfg)
    samples = generate_sobol_samples(
        base_sample_count=args.num_samples,
        seed=args.seed,
        parameter_config=parameter_config,
    )
    if len(samples) != args.num_samples * ROWS_PER_SALTELLI_GROUP:
        raise RuntimeError("SALib returned an unexpected number of Saltelli rows")
    if args.paired_random_positions:
        routes = generate_group_paired_routes(
            base_sample_count=args.num_samples,
            rows_per_group=ROWS_PER_SALTELLI_GROUP,
            position_range_x=cfg.task.route_position_range_x,
            position_range_z=cfg.task.route_position_range_z,
            min_distance=cfg.task.min_route_distance,
            height=cfg.task.target_height,
            seed=args.seed,
            fixed_distance=args.fixed_route_distance,
        )
        route_mode = (
            "paired random route with fixed distance per Saltelli group"
            if args.fixed_route_distance is not None
            else "paired random route per Saltelli group"
        )
    else:
        fixed_start, fixed_target = configured_route(cfg)
        routes = generate_fixed_route_plan(
            base_sample_count=args.num_samples,
            rows_per_group=ROWS_PER_SALTELLI_GROUP,
            start=fixed_start,
            target=fixed_target,
        )
        route_mode = "configured fixed route"
    num_lanes = min(args.num_envs, len(samples))
    if args.headless:
        set_headless_mode(True)
    set_random_seed(args.seed)
    init_taichi(
        num_envs=num_lanes,
        device_memory_GB=min(20, max(4, 2 + num_lanes * 0.04)),
    )
    env = gym.make(
        env_info.gym_id,
        num_envs=num_lanes,
        seed=args.seed,
        device="cuda",
        render_mode=None if args.headless else "human",
        cfg=cfg,
        material="WATER",
    )
    env = RslRlVecEnvWrapper(env)
    device = torch.device("cuda")
    agent_cfg = env_info.agent_cfg_cls(
        seed=args.seed,
        device=str(device),
        num_steps_per_env=env.max_episode_length,
    )
    agent_cfg.policy.physics_dim = 5
    agent_cfg.policy.use_film = bool(args.film)
    train_cfg = agent_cfg.to_dict()
    train_cfg["policy"]["class_name"] = env_info.model_cls
    runner = OnPolicyRunner(
        env=env, train_cfg=train_cfg, log_dir=None, device=str(device)
    )

    print(
        f"Transport Sobol evaluation: N={args.num_samples}, rows={len(samples)}, "
        f"lanes={num_lanes}, models={len(resolved_models)}, route={route_mode}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    if args.paired_random_positions:
        np.savez_compressed(
            output_dir / "evaluation_positions.npz",
            agent_positions=routes["starts"],
            target_positions=routes["targets"],
            saltelli_group_ids=routes["group_id"],
            row_in_group=routes["row_in_group"],
            rows_per_group=np.int32(ROWS_PER_SALTELLI_GROUP),
            seed=np.int64(args.seed),
        )

    model_metadata: dict[str, dict[str, Any]] = {}
    model_summaries: dict[str, Mapping[str, Any]] = {}
    try:
        for spec, checkpoint in resolved_models:
            model_name = str(spec["name"])
            runner.load(str(checkpoint), load_optimizer=False)
            policy = mask_policy_observations(
                select_eval_policy(
                    runner, stochastic_eval=args.stochastic_eval, device=device
                ),
                spec["excluded"],
            )
            with torch.inference_mode():
                traces = evaluate_parameter_rows(
                    env=env,
                    policy=policy,
                    samples=samples,
                    routes=routes,
                    horizon_steps=horizon_steps,
                    control_dt=control_dt,
                    arrival_radius=args.arrival_radius,
                    observation_seconds=args.observation_seconds,
                    device=device,
                    description=model_name,
                )

            first90_metrics = compute_collection_metrics(
                traces["collection_rate"],
                control_dt=control_dt,
                threshold=FIRST_COLLECTION_THRESHOLD,
                hysteresis_threshold=FIRST_COLLECTION_THRESHOLD,
                hold_seconds=args.hold_seconds,
            )
            collection_metrics = compute_collection_metrics(
                traces["collection_rate"],
                control_dt=control_dt,
                threshold=args.collection_threshold,
                hysteresis_threshold=args.hysteresis_threshold,
                hold_seconds=args.hold_seconds,
            )
            motion_metrics = compute_motion_metrics(
                traces["agent_target_distance_m"],
                traces["horizontal_speed_mps"],
                traces["effective_target_speed_mps"],
                traces["horizontal_acceleration_mps2"],
                control_dt=control_dt,
                arrival_radius=args.arrival_radius,
            )
            arrival_collection_metrics = (
                compute_arrival_window_collection_metrics(
                    traces["collection_rate"],
                    arrival_steps=motion_metrics["agent_arrival_step"],
                    control_dt=control_dt,
                    window_seconds=args.observation_seconds,
                )
            )
            rows = build_episode_rows(
                samples=samples,
                routes=routes,
                first90_metrics=first90_metrics,
                collection_metrics=collection_metrics,
                arrival_collection_metrics=arrival_collection_metrics,
                motion_metrics=motion_metrics,
                invalid_episodes=traces["invalid_episode"],
                control_dt=control_dt,
            )
            summary = build_summary(rows, horizon=horizon_steps * control_dt)
            metadata = _model_metadata(
                spec=spec, checkpoint=checkpoint, args=args
            )
            metadata.update(
                {
                    "parameter_names": list(PARAMETER_NAMES),
                    "parameter_config": parameter_config,
                    "base_sample_count": args.num_samples,
                    "saltelli_rows": len(samples),
                    "rows_per_group": ROWS_PER_SALTELLI_GROUP,
                    "num_envs": num_lanes,
                    "seed": args.seed,
                    "control_dt": control_dt,
                    "horizon_seconds_requested": requested_horizon_seconds,
                    "horizon_seconds_actual": horizon_steps * control_dt,
                    "episode_horizon_source": (
                        "Transport config"
                        if requested_horizon_seconds is None
                        else "CLI"
                    ),
                    "horizon_steps": horizon_steps,
                    "evaluation_scheduler": "dynamic_lane_queue",
                    "evaluation_completion": "first_arrival_plus_observation_window",
                    "early_terminal_trace_padding": "nan",
                    "hold_seconds": args.hold_seconds,
                    "observation_seconds": args.observation_seconds,
                    "first_collection_threshold": FIRST_COLLECTION_THRESHOLD,
                    "collection_threshold": args.collection_threshold,
                    "hysteresis_threshold": args.hysteresis_threshold,
                    "arrival_radius": args.arrival_radius,
                    "speed_scale": args.speed_scale,
                    "route_mode": route_mode,
                    "fixed_route_distance_m": args.fixed_route_distance,
                    "route_start": routes["starts"][0].tolist(),
                    "route_target": routes["targets"][0].tolist(),
                    "route_pairing": (
                        (
                            "one seeded random route at a fixed distance shared by "
                            "each 7-row Saltelli group"
                            if args.fixed_route_distance is not None
                            else "one seeded random route shared by each 7-row "
                            "Saltelli group"
                        )
                        if args.paired_random_positions
                        else "one configured fixed route shared by all rows"
                    ),
                    "arguments": vars(args),
                }
            )
            _write_model_outputs(
                output_dir=output_dir,
                model_metadata=metadata,
                model_name=model_name,
                samples=samples,
                routes=routes,
                traces=traces,
                first90_metrics=first90_metrics,
                collection_metrics=collection_metrics,
                arrival_collection_metrics=arrival_collection_metrics,
                motion_metrics=motion_metrics,
                rows=rows,
                summary=summary,
                control_dt=control_dt,
            )
            model_metadata[model_name] = metadata
            model_summaries[model_name] = summary
    finally:
        env.close()

    primary_name = "oracle" if "oracle" in model_metadata else next(iter(model_metadata))
    shutil.copyfile(
        output_dir / f"{primary_name}_results.npz",
        output_dir / "transport_sensitivity_results.npz",
    )
    shutil.copyfile(
        output_dir / f"{primary_name}_episodes.csv",
        output_dir / "episodes.csv",
    )
    shutil.copyfile(
        output_dir / f"{primary_name}_summary.csv",
        output_dir / "summary.csv",
    )
    primary_metadata = dict(model_metadata[primary_name])
    primary_metadata["models"] = model_metadata
    primary_metadata["primary_model"] = primary_name
    (output_dir / "metadata.json").write_text(
        json.dumps(primary_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for model_name, summary in model_summaries.items():
        print(
            f"[{model_name}] arrival={summary['agent_arrival_rate'] * 100:.1f}%, "
            f"arrival_window={summary['arrival_window_complete_rate'] * 100:.1f}%, "
            f"mean_collection="
            f"{summary['arrival_window_collection_mean'] * 100:.1f}%, "
            f"hit90={summary['collection90_rate'] * 100:.1f}%, "
            f"hit95={summary['threshold_rate'] * 100:.1f}%"
        )
    print(f"Artifacts: {output_dir}")
    return output_dir


def main(argv: Sequence[str] | None = None) -> int:
    run_collection(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
