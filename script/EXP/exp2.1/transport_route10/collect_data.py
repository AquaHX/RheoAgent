#!/usr/bin/env python3
"""Collect continuous multi-waypoint M0/M6 sensitivity evaluations (2.1 exp).

All samples/models share a fixed 1.0 m alternating route. Default targets:
x=1.50, 0.50, 1.50, 0.50, 1.50 m; y=.15, z=.50 m. Obstacles are placed
at each nominal leg midpoint x=1.00 m. Only material properties are sampled.
MPM y upper bound stays .4 m; actor fluid mask radius stays 3 m.

On first XZ distance <= .03 m, observe for 2 s under continued policy control.
The observation clock continues even if the bowl leaves the arrival radius.
Then change
ONLY target/obstacle geometry, preserving bowl, particles and material state.
The reported mean is the LAST waypoint's complete two-second observation window.
Each leg has --horizon_seconds (default 5) to arrive, plus 2 s to observe.
Timeout/failure ends the entire row; no partial final-window mean is reported.
A complete sequence or failed row releases its lane for the next material.

--num_samples N generates 7N paired rows for each model. Use --num_waypoints
(default 5) to choose the number of visits; 1 runs a single visit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[4]
SOURCE_DIR = PROJECT_ROOT / "source"
for path in (SOURCE_DIR,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
sys.path.insert(0, str(PROJECT_ROOT / "script/EXP/common"))
from initial_state_panel import repeated_panel, save_plan, jitter_starts_along_x

from rheo_env.transport.route_sampling import centered_route_x_pairs  # noqa: E402


@dataclass
class FixedHorizonTerminationsCfg:
    """Evaluation termination config that cannot stop on task success."""

    time_out: Any


def restricted_mean_time_to_event(
    observed_time: np.ndarray,
    event_observed: np.ndarray,
    *,
    horizon: float,
) -> float:
    """Kaplan-Meier restricted mean event time up to ``horizon``."""
    times = np.asarray(observed_time, dtype=np.float64)
    events = np.asarray(event_observed, dtype=bool)
    if times.ndim != 1 or events.shape != times.shape or times.size == 0:
        raise ValueError("observed_time and event_observed must be non-empty 1D arrays")
    if horizon <= 0.0 or np.any(times < 0.0) or np.any(times > horizon):
        raise ValueError("observed times must lie within a positive horizon")

    survival = 1.0
    area = 0.0
    previous = 0.0
    at_risk = int(times.size)
    for time in np.unique(times):
        area += survival * (float(time) - previous)
        if time >= horizon:
            previous = horizon
            break
        at_time = times == time
        event_count = int(np.count_nonzero(events & at_time))
        if at_risk > 0:
            survival *= 1.0 - event_count / at_risk
        at_risk -= int(np.count_nonzero(at_time))
        previous = float(time)
    if previous < horizon:
        area += survival * (horizon - previous)
    return float(area)


def compute_motion_metrics(
    agent_distance_trace: np.ndarray,
    horizontal_speed_trace: np.ndarray,
    effective_speed_trace: np.ndarray,
    horizontal_acceleration_trace: np.ndarray,
    *,
    control_dt: float,
    arrival_radius: float,
) -> dict[str, np.ndarray]:
    """Compute agent-arrival timing and pre-threshold transport speeds."""
    distance = np.asarray(agent_distance_trace, dtype=np.float64)
    horizontal = np.asarray(horizontal_speed_trace, dtype=np.float64)
    effective = np.asarray(effective_speed_trace, dtype=np.float64)
    acceleration = np.asarray(horizontal_acceleration_trace, dtype=np.float64)
    if distance.ndim != 2 or horizontal.shape != distance.shape:
        raise ValueError("distance and horizontal speed traces must share a 2D shape")
    if effective.shape != distance.shape or acceleration.shape != distance.shape:
        raise ValueError("motion traces must share the distance trace shape")
    if control_dt <= 0.0 or arrival_radius < 0.0:
        raise ValueError("control_dt must be positive and arrival_radius non-negative")

    num_steps, num_episodes = distance.shape
    arrival_step = np.full(num_episodes, -1, dtype=np.int64)
    for step_index in range(num_steps):
        newly_arrived = (arrival_step < 0) & (
            distance[step_index] <= arrival_radius + 1e-9
        )
        arrival_step[newly_arrived] = step_index + 1
    arrival_observed = arrival_step >= 0
    arrival_time = np.where(arrival_observed, arrival_step * control_dt, np.nan)

    horizontal_mean = np.empty(num_episodes, dtype=np.float64)
    effective_mean = np.empty(num_episodes, dtype=np.float64)
    horizontal_peak = np.empty(num_episodes, dtype=np.float64)
    acceleration_mean = np.empty(num_episodes, dtype=np.float64)
    acceleration_peak = np.empty(num_episodes, dtype=np.float64)
    for episode in range(num_episodes):
        stop = arrival_step[episode] if arrival_step[episode] > 0 else num_steps
        horizontal_mean[episode] = float(np.mean(horizontal[:stop, episode]))
        effective_mean[episode] = float(np.mean(effective[:stop, episode]))
        horizontal_peak[episode] = float(np.max(horizontal[:stop, episode]))
        acceleration_mean[episode] = float(np.mean(acceleration[:stop, episode]))
        acceleration_peak[episode] = float(np.max(acceleration[:stop, episode]))

    return {
        "agent_arrival_step": arrival_step,
        "agent_arrival_observed": arrival_observed,
        "agent_arrival_time": arrival_time,
        "agent_arrival_observed_time": np.where(
            arrival_observed, arrival_time, num_steps * control_dt
        ),
        "transport_horizontal_speed_mean": horizontal_mean,
        "transport_effective_speed_mean": effective_mean,
        "transport_horizontal_speed_peak": horizontal_peak,
        "transport_horizontal_acceleration_mean": acceleration_mean,
        "transport_horizontal_acceleration_peak": acceleration_peak,
    }


def compute_target_progress_speed(
    agent_distance_trace: np.ndarray,
    *,
    initial_distance: np.ndarray,
    control_dt: float,
) -> np.ndarray:
    """Compute radial progress speed from the stepwise target distance change."""
    distance = np.asarray(agent_distance_trace, dtype=np.float64)
    initial = np.asarray(initial_distance, dtype=np.float64)
    if distance.ndim != 2 or initial.shape != (distance.shape[1],):
        raise ValueError("distance trace and initial distances have invalid shapes")
    if control_dt <= 0.0:
        raise ValueError("control_dt must be greater than zero")
    previous = np.vstack((initial, distance[:-1]))
    return (previous - distance) / control_dt


def resolve_checkpoint(path_value: str | Path) -> Path:
    """Resolve a checkpoint file or the highest numbered checkpoint in a run dir."""
    path = Path(path_value).expanduser().resolve()
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"checkpoint path does not exist: {path}")
    candidates = []
    for candidate in path.glob("model_*.pt"):
        try:
            iteration = int(candidate.stem.removeprefix("model_"))
        except ValueError:
            continue
        candidates.append((iteration, candidate))
    if not candidates:
        raise FileNotFoundError(f"no model_*.pt checkpoints found in: {path}")
    return max(candidates, key=lambda item: item[0])[1]


def _checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

PARAMETER_NAMES = ("mu", "rho", "yield_stress", "flow_index", "slip_length")
ABLATION_MODELS = (
    ("blind_mu", "mu", "M1"),
    ("blind_rho", "rho", "M2"),
    ("blind_yield_stress", "yield_stress", "M3"),
    ("blind_slip_length", "slip_length", "M4"),
    ("blind_flow_index", "flow_index", "M5"),
)
PHYSICS_OBS_INDICES = {
    "rho": -5,
    "mu": -4,
    "yield_stress": -3,
    "flow_index": -2,
    "slip_length": -1,
}
ROWS_PER_SALTELLI_GROUP = len(PARAMETER_NAMES) + 2
FIRST_COLLECTION_THRESHOLD = 0.90
SCHEMA_VERSION = 6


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
    """Average collection over a fixed post-arrival window or its final tail."""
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
        start = int(arrivals[episode])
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
        complete, arrivals + window_samples, -1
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
    """Return collection rate divided by first-arrival time."""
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
    return (arrivals >= 1) & (steps - arrivals >= observation_steps)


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


DEFAULT_EVALUATION_ROUTE_DISTANCE = 1.5


def configured_route(cfg) -> tuple[np.ndarray, np.ndarray]:
    """Return a centered, deterministic evaluation route.

    Keep geometry fixed for material sensitivity evaluations.  The route is
    symmetric about the table center, so the derived midpoint wall remains at
    the scene center for every episode.
    """
    table_center = np.asarray(cfg.scene.statics[0].pos, dtype=np.float32)
    distance = getattr(cfg.task, "fixed_route_distance", None)
    if distance is None:
        distance = DEFAULT_EVALUATION_ROUTE_DISTANCE
    starts, targets = centered_route_x_pairs(
        num_routes=1,
        distance=float(distance),
        position_range_x=cfg.task.route_position_range_x,
        center_x=float(table_center[0]),
    )
    route_z = float(sum(cfg.task.route_position_range_z) / 2.0)
    start = np.asarray(
        (starts[0], float(cfg.task.target_height), route_z),
        dtype=np.float32,
    )
    target = np.asarray(
        (targets[0], float(cfg.task.target_height), route_z),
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", help="M0 checkpoint")
    for argument, excluded, model_name in ABLATION_MODELS:
        parser.add_argument(
            f"--{argument}",
            help=f"{model_name} checkpoint without the {excluded} observation",
        )
    parser.add_argument("--blind_all", help="M6 checkpoint")
    parser.add_argument("--only_mu_ys", help="Checkpoint observing only mu and yield_stress")
    parser.add_argument("--num_samples", type=int, default=256, help="Sobol base N; 7N rows per model")
    parser.add_argument("--num_envs", type=int, default=60)
    parser.add_argument("--mpm-grid-size", type=int, choices=(64,96,128), default=None)
    parser.add_argument("--horizon_seconds", type=float, default=5.0, help="Maximum travel time per waypoint, excluding the 2 s policy-controlled observation")
    parser.add_argument("--observation_seconds", type=float, choices=(2.0,), default=2.0)
    parser.add_argument("--arrival_radius", type=float, choices=(0.03,), default=0.03)
    parser.add_argument("--num_waypoints", type=int, default=5, help="Number of alternating target visits (default 5)")
    parser.add_argument(
        "--physics_mode", choices=("baseline", "regularized_flip"), default="baseline",
        help="regularized_flip: 128 grid, low FLIP damping and geometric particle redistribution (experimental)",
    )
    parser.add_argument("--route-distance", type=float, default=1.0)
    parser.add_argument("--damping-rate", type=float, default=100.0)
    parser.add_argument("--redistribution-iterations", type=int, default=2)
    parser.add_argument("--cg-iterations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--material-panel", help="Fixed material NPZ crossed with initial-state repeats; not Sobol sampling")
    parser.add_argument("--initial-state-repeats", type=int, default=32)
    parser.add_argument("--initial-state-seed", type=int, default=31415)
    parser.add_argument("--initial-jitter-m", type=float, default=0.03,
                        help="Uniform +/- displacement of bowl initial x only; respects fixed z motion plane")
    parser.add_argument("--film", action="store_true")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--headless", dest="headless", action="store_true")
    parser.add_argument("--render", dest="headless", action="store_false")
    parser.set_defaults(
        headless=True, paired_random_positions=False, fixed_route_distance=None,
        speed_scale=1.0, stochastic_eval=False, hold_seconds=2.0,
        collection_threshold=None, hysteresis_threshold=None,
    )
    args = parser.parse_args(argv)
    model_arguments = (
        args.oracle,
        *(getattr(args, argument) for argument, _, _ in ABLATION_MODELS),
        args.blind_all,
        args.only_mu_ys,
    )
    if not any(model_arguments):
        parser.error(
            "provide at least one model checkpoint: --oracle, --blind_<parameter>, "
            "--blind_all, or --only_mu_ys"
        )
    return args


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
    # Rollout state may have been allocated while policy inference was active.
    # PyTorch only permits in-place mutation of those tensors in inference mode.
    with torch.inference_mode():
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


def build_waypoint_plan(cfg, num_waypoints: int) -> dict[str, np.ndarray]:
    """One deterministic sequence shared by every sample, lane and model."""
    if num_waypoints < 1:
        raise ValueError("num_waypoints must be positive")
    start, opposite = configured_route(cfg)
    targets = np.stack([opposite if i % 2 == 0 else start for i in range(num_waypoints)])
    starts = np.vstack((start, targets[:-1]))
    walls = (starts + targets) * 0.5
    walls[:, 1] = float(cfg.task.wall_height) * 0.5
    return {"starts": starts, "targets": targets, "walls": walls}


def set_waypoint_geometry(env, lane_ids, plan, waypoint_indices) -> None:
    """Change only target and obstacle geometry; never reset bowl or fluid."""
    unwrapped = env.unwrapped
    lane_ids = np.asarray(lane_ids, dtype=np.int32)
    indices = np.asarray(waypoint_indices, dtype=np.int64)
    unwrapped._set_target_positions(lane_ids, plan["targets"][indices])
    unwrapped._set_wall_positions(lane_ids, plan["walls"][indices])


def evaluate_waypoint_parameter_rows(
    *, env, policy, samples, routes, plan, travel_steps: int,
    control_dt: float, arrival_radius: float, observation_seconds: float,
    device, description: str, step_observer=None,
) -> dict[str, np.ndarray]:
    """Run continuous transport with policy-controlled observation and lane refill.

    Each material row keeps its physical state through all waypoints. Only
    completion of the final hold, failure, or a travel timeout ends that row.
    Target changes use the fixed plan, never a lane's actual arrival position.
    Legacy ``holding`` fields denote observation, not a forced stop. The policy
    controls every active lane throughout the full window after first arrival.
    """
    import torch
    from tqdm import tqdm

    num_lanes = env.unwrapped.num_envs
    total_rows = len(samples)
    num_waypoints = len(plan["targets"])
    if not 0 < num_lanes <= total_rows or travel_steps < 1 or num_waypoints < 1:
        raise ValueError("invalid lane count, travel horizon or waypoint count")
    if control_dt <= 0 or observation_seconds <= 0 or arrival_radius < 0:
        raise ValueError("invalid timestep, hold duration or arrival radius")
    hold_steps = max(1, int(math.ceil(observation_seconds / control_dt - 1e-9)))
    horizon_steps = num_waypoints * (travel_steps + hold_steps)
    shape = (horizon_steps, total_rows)
    collection = np.full(shape, np.nan, dtype=np.float32)
    distance = np.full(shape, np.nan, dtype=np.float32)
    horizontal_speed = np.full(shape, np.nan, dtype=np.float32)
    effective_speed = np.full(shape, np.nan, dtype=np.float32)
    horizontal_velocity = np.full((*shape, 2), np.nan, dtype=np.float32)
    waypoint_trace = np.full(shape, -1, dtype=np.int32)
    holding_trace = np.zeros(shape, dtype=bool)
    arrival_steps = np.full((total_rows, num_waypoints), -1, dtype=np.int32)
    completion_steps = np.full_like(arrival_steps, -1)
    window_means = np.full((total_rows, num_waypoints), np.nan, dtype=np.float64)
    hold_motion_max = np.zeros((total_rows, num_waypoints), dtype=np.float32)
    invalid = np.zeros(total_rows, dtype=bool)
    stop_reason = np.full(total_rows, "", dtype="U32")
    lane_rows = np.arange(num_lanes, dtype=np.int64)
    lane_steps = np.zeros(num_lanes, dtype=np.int32)
    lane_waypoints = np.zeros(num_lanes, dtype=np.int32)
    lane_leg_steps = np.zeros(num_lanes, dtype=np.int32)
    lane_arrivals = np.full(num_lanes, -1, dtype=np.int32)
    hold_position = np.zeros((num_lanes, 3), dtype=np.float32)
    previous_distance = np.linalg.norm(routes["targets"][:num_lanes, [0, 2]] - routes["starts"][:num_lanes, [0, 2]], axis=1)
    next_row = num_lanes
    effector = env.unwrapped.agent.effectors[0]

    env.reset()
    _set_batch_state(env, row_indices=lane_rows, samples=samples, routes=routes)
    set_waypoint_geometry(env, np.arange(num_lanes), plan, lane_waypoints)
    observations = env.get_observations()
    with torch.inference_mode(), tqdm(total=total_rows, desc=description, ncols=80, unit="episode") as progress:
        while np.any(lane_rows >= 0):
            active = lane_rows >= 0
            active_lanes = np.flatnonzero(active)
            holding = active & (lane_arrivals >= 1)
            actions = policy(observations).clone()
            inactive = np.flatnonzero(~active)
            actions[torch.as_tensor(inactive, device=actions.device, dtype=torch.long)] = 0.0
            observations, _reward, dones, extras = env.step(actions)
            lane_steps[active] += 1
            lane_leg_steps[active] += 1
            invalid_step = np.zeros(num_lanes, dtype=bool)
            if isinstance(extras, dict):
                ids = np.asarray(extras.get("invalid_envs", ()), dtype=np.int64)
                ids = ids[(ids >= 0) & (ids < num_lanes)]
                invalid_step[ids] = True
            # Configured environment timeout is beyond the entire sequence.
            # Any done returned here is unexpected and cannot produce a score.
            invalid_step |= dones.detach().cpu().numpy().reshape(-1).astype(bool)
            ckpt = effector.get_ckpt(env_ids=None, device=device)
            positions = ckpt["pos"].detach().cpu().numpy()
            velocity = ckpt["v"].detach().cpu().numpy()[:, [0, 2]]
            rates = env.unwrapped.transport_state.collection_rate.detach().cpu().numpy()
            current_distance = np.linalg.norm(
                positions[:, [0, 2]] - plan["targets"][lane_waypoints][:, [0, 2]], axis=1,
            )
            newly_arrived = active & ~invalid_step & (lane_arrivals < 0) & (current_distance <= arrival_radius + 1e-9)
            lane_arrivals[newly_arrived] = lane_steps[newly_arrived]
            hold_position[newly_arrived] = positions[newly_arrived]
            arrival_steps[lane_rows[newly_arrived], lane_waypoints[newly_arrived]] = lane_steps[newly_arrived]
            for lane in active_lanes:
                row, waypoint, step = lane_rows[lane], lane_waypoints[lane], lane_steps[lane] - 1
                collection[step, row] = rates[lane]
                distance[step, row] = current_distance[lane]
                horizontal_speed[step, row] = np.linalg.norm(velocity[lane])
                horizontal_velocity[step, row] = velocity[lane]
                effective_speed[step, row] = (previous_distance[lane] - current_distance[lane]) / control_dt
                waypoint_trace[step, row] = waypoint
                holding_trace[step, row] = holding[lane]
                if holding[lane]:
                    hold_motion_max[row, waypoint] = max(
                        hold_motion_max[row, waypoint], np.linalg.norm(positions[lane] - hold_position[lane]),
                    )
            previous_distance[active] = current_distance[active]
            hold_complete = active & ~invalid_step & arrival_window_complete_mask(
                lane_steps, lane_arrivals, observation_steps=hold_steps,
            )
            if step_observer is not None:
                # Read-only diagnostic hook, before target changes or lane resets.
                step_observer(env=env, rows=lane_rows.copy(), steps=lane_steps.copy(),
                              waypoints=lane_waypoints.copy(), holding=holding.copy(),
                              hold_complete=hold_complete.copy(), actions=actions,
                              positions=positions, targets=plan["targets"][lane_waypoints])
            for lane in np.flatnonzero(hold_complete):
                row, waypoint = lane_rows[lane], lane_waypoints[lane]
                end = lane_steps[lane]
                completion_steps[row, waypoint] = end
                window_means[row, waypoint] = np.mean(collection[end-hold_steps:end, row], dtype=np.float64)
            timed_out = active & (lane_arrivals < 0) & (lane_leg_steps >= travel_steps)
            succeeded = hold_complete & (lane_waypoints == num_waypoints - 1)
            finished = active & (invalid_step | timed_out | succeeded)
            for lane in np.flatnonzero(finished):
                row = lane_rows[lane]
                invalid[row] = invalid_step[lane]
                stop_reason[row] = "invalid" if invalid_step[lane] else ("completed" if succeeded[lane] else "waypoint_timeout")
            # Intermediate legs: geometry only. Do not call _set_batch_state,
            # env.reset, physics setters, or any particle/agent reset here.
            advancing = np.flatnonzero(hold_complete & ~finished)
            if len(advancing):
                lane_waypoints[advancing] += 1
                lane_arrivals[advancing] = -1
                lane_leg_steps[advancing] = 0
                set_waypoint_geometry(env, advancing, plan, lane_waypoints[advancing])
                previous_distance[advancing] = np.linalg.norm(
                    positions[advancing][:, [0, 2]] - plan["targets"][lane_waypoints[advancing]][:, [0, 2]], axis=1,
                )
                _refresh_observations_for_lanes(env, observations, advancing)
            finished_lanes = np.flatnonzero(finished)
            if len(finished_lanes):
                progress.update(len(finished_lanes))
            lane_rows[finished] = -1
            refill = finished_lanes[:min(len(finished_lanes), total_rows - next_row)]
            if len(refill):
                rows = np.arange(next_row, next_row + len(refill), dtype=np.int64)
                next_row += len(refill)
                lane_rows[refill] = rows
                lane_steps[refill] = 0
                lane_leg_steps[refill] = 0
                lane_waypoints[refill] = 0
                lane_arrivals[refill] = -1
                _set_batch_state(env, row_indices=rows, samples=samples, routes=routes, lane_ids=refill)
                set_waypoint_geometry(env, refill, plan, lane_waypoints[refill])
                previous_distance[refill] = routes["route_distance"][rows]
                _refresh_observations_for_lanes(env, observations, refill)

    for trace in (collection, distance, horizontal_speed, horizontal_velocity, effective_speed):
        trace[:, invalid] = np.nan
    acceleration = np.linalg.norm(np.diff(horizontal_velocity, axis=0, prepend=np.zeros((1, total_rows, 2))), axis=2) / control_dt
    window_means[invalid] = np.nan
    return {
        "collection_rate": collection, "agent_target_distance_m": distance,
        "horizontal_speed_mps": horizontal_speed, "effective_target_speed_mps": effective_speed,
        "horizontal_acceleration_mps2": acceleration, "invalid_episode": invalid,
        "waypoint_index": waypoint_trace, "holding": holding_trace,
        "waypoint_arrival_step": arrival_steps, "waypoint_completion_step": completion_steps,
        "waypoint_collection_mean": window_means, "waypoint_hold_motion_max_m": hold_motion_max,
        "completed_waypoints": np.sum(completion_steps >= 1, axis=1), "stop_reason": stop_reason,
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
    for argument, excluded, _ in ABLATION_MODELS:
        path = getattr(args, argument, None)
        if path:
            specs.append({"name": argument, "path": path, "excluded": (excluded,)})
    if args.blind_all:
        specs.append(
            {
                "name": "blind_all",
                "path": args.blind_all,
                "excluded": tuple(PARAMETER_NAMES),
            }
        )

    if getattr(args, "only_mu_ys", None):
        specs.append({
            "name": "only_mu_ys", "path": args.only_mu_ys,
            "excluded": ("rho", "flow_index", "slip_length"),
        })

    if not specs:
        raise ValueError(
            "at least one model is required; provide --oracle, --blind_all, "
            "--blind_<parameter>, or --only_mu_ys"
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
        "base_sample_count": np.asarray(len(np.unique(routes["group_id"])), dtype=np.int32),
        "rows_per_group": np.asarray(len(np.unique(routes["row_in_group"])), dtype=np.int32),
        "sampling_design": np.asarray(model_metadata.get("sampling_design", "saltelli")),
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
    result_kwargs.update({
        "num_waypoints": np.asarray(model_metadata["num_waypoints"]),
        "waypoint_targets": np.asarray(model_metadata["waypoint_targets"]),
        "waypoint_obstacles": np.asarray(model_metadata["waypoint_obstacles"]),
        "waypoint_index": traces["waypoint_index"].T,
        "holding": traces["holding"].T,
        **{key: traces[key] for key in (
            "waypoint_arrival_step", "waypoint_completion_step", "waypoint_collection_mean",
            "waypoint_hold_motion_max_m", "completed_waypoints", "stop_reason",
        )},
    })
    result_path = output_dir / f"{model_prefix}_results.npz"
    np.savez_compressed(result_path, **result_kwargs)
    (output_dir / f"{model_prefix}_metadata.json").write_text(
        json.dumps(dict(model_metadata), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run_collection(args: argparse.Namespace) -> Path:
    model_specs = model_specs_from_args(args)
    if args.paired_random_positions or args.fixed_route_distance is not None:
        raise ValueError("2.1 exp uses a fixed centered 1.5 m route")
    if args.arrival_radius != 0.03 or args.observation_seconds != 2.0:
        raise ValueError("2.1 exp requires arrival_radius=0.03 and observation_seconds=2")
    if args.horizon_seconds is None:
        args.horizon_seconds = 5.0
    if args.num_waypoints < 1:
        raise ValueError("num_waypoints must be positive")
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
    physics_mode = getattr(args, "physics_mode", "baseline")
    grid_size = getattr(args, "mpm_grid_size", None)
    if grid_size is None:
        grid_size = 128 if physics_mode == "regularized_flip" else 64
    cfg = env_info.env_cfg_cls(mpm_grid_size=grid_size)
    if physics_mode == "regularized_flip":
        cfg.mpm_flip_pic_damping_rate = args.damping_rate
        cfg.mpm_particle_redistribution_iterations = args.redistribution_iterations
    cfg.mpm_implicit_viscosity_iterations = args.cg_iterations
    assert cfg.mpm_flip_pic_damping_rate == 100.0
    assert cfg.mpm_particle_redistribution_iterations == 2
    assert cfg.mpm_implicit_viscosity_iterations == 8
    print(f"[Evaluation config] route={args.route_distance} damp={cfg.mpm_flip_pic_damping_rate} reg={cfg.mpm_particle_redistribution_iterations} cg={cfg.mpm_implicit_viscosity_iterations}", flush=True)
    # Pin this experiment independently of changes to training defaults upstream.
    cfg.mpm_domain_min = (0.10, 0.00, 0.30)
    cfg.mpm_domain_max = (1.90, 0.40, 0.70)
    cfg.observations.policy.grid_sensor_2d.params["min_distance"] = 3.0
    cfg.observations.policy.grid_sensor_2d.params["critic_min_distance"] = 0.0
    cfg.task.fixed_route_distance = args.route_distance
    cfg.task.wall_height = 0.25
    cfg.task.wall_thickness = 0.12
    cfg.task.wall_depth = 0.16
    cfg.task.wall_endpoint_clearance = 0.15
    cfg.task.target_height = 0.15
    cfg.task.spill_height_threshold = 0.08
    cfg.decimation = 50
    cfg.action_interpolation_steps = 10
    cfg.actions.action_scale_v = (1., 1., 1., 0., 0., 0.)
    assert cfg.simulator_step_time == 0.002
    assert tuple(cfg.scene.statics[1].scale) == (0.06, 1.25, 0.08)
    cfg.domain_randomization.sampling_method = "fixed"
    # The saved metric is the measured bowl-to-target distance. Keep the
    # matching progress reward enabled and do not depend on legacy Sinkhorn.
    require_target_distance_reward(cfg.rewards)
    cfg.actions.action_scale_v = tuple(
        value * args.speed_scale for value in cfg.actions.action_scale_v
    )
    control_dt = float(cfg.simulator_step_time) * int(cfg.decimation)
    requested_horizon_seconds = args.horizon_seconds
    travel_steps = max(1, int(math.ceil(args.horizon_seconds / control_dt - 1e-9)))
    observation_steps = max(1, int(math.ceil(args.observation_seconds / control_dt - 1e-9)))
    horizon_steps = args.num_waypoints * (travel_steps + observation_steps)
    args.horizon_seconds = travel_steps * control_dt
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
    material_panel = getattr(args, "material_panel", None)
    if material_panel:
        samples, material_ids, state_ids = repeated_panel(
            material_panel, args.initial_state_repeats, parameter_config)
        group_count, group_size = args.initial_state_repeats, len(np.unique(material_ids))
    else:
        samples = generate_sobol_samples(
            base_sample_count=args.num_samples, seed=args.seed, parameter_config=parameter_config)
        if len(samples) != args.num_samples * ROWS_PER_SALTELLI_GROUP:
            raise RuntimeError("SALib returned an unexpected number of Saltelli rows")
        group_count, group_size = args.num_samples, ROWS_PER_SALTELLI_GROUP
    plan = build_waypoint_plan(cfg, args.num_waypoints)
    routes = generate_fixed_route_plan(
        base_sample_count=group_count, rows_per_group=group_size,
        start=plan["starts"][0], target=plan["targets"][0],
    )
    route_mode = f"fixed alternating route with {args.num_waypoints} waypoints"
    if material_panel:
        if not 0 < args.initial_jitter_m <= 0.04:
            raise ValueError("initial-jitter-m must be in (0, 0.04] for this fixed domain")
        routes["starts"] = jitter_starts_along_x(
            routes["starts"], state_ids, args.initial_state_seed, args.initial_jitter_m,
            cfg.actions.boundary_lower, cfg.actions.boundary_upper)
        routes["route_distance"] = np.linalg.norm(
            routes["targets"][:, [0, 2]] - routes["starts"][:, [0, 2]], axis=1)
        route_mode = f"random initial bowl x only; shared fixed {args.num_waypoints}-target sequence"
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
    np.savez_compressed(output_dir / "waypoint_plan.npz", **plan)
    if material_panel:
        save_plan(output_dir, material_panel, samples, material_ids, state_ids,
                  args.initial_state_seed, agent_positions=routes["starts"], target_positions=routes["targets"])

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
                traces = evaluate_waypoint_parameter_rows(
                    env=env,
                    policy=policy,
                    samples=samples,
                    routes=routes,
                    plan=plan,
                    travel_steps=travel_steps,
                    control_dt=control_dt,
                    arrival_radius=args.arrival_radius,
                    observation_seconds=args.observation_seconds,
                    device=device,
                    description=model_name,
                )

            # Threshold diagnostics also refer only to the final waypoint.
            final_leg = traces["waypoint_index"] == args.num_waypoints - 1
            final_collection = np.where(final_leg, traces["collection_rate"], np.nan)
            final_distance = np.where(final_leg, traces["agent_target_distance_m"], np.nan)
            first90_metrics = compute_collection_metrics(
                final_collection,
                control_dt=control_dt,
                threshold=FIRST_COLLECTION_THRESHOLD,
                hysteresis_threshold=FIRST_COLLECTION_THRESHOLD,
                hold_seconds=args.hold_seconds,
            )
            collection_metrics = compute_collection_metrics(
                final_collection,
                control_dt=control_dt,
                threshold=args.collection_threshold,
                hysteresis_threshold=args.hysteresis_threshold,
                hold_seconds=args.hold_seconds,
            )
            motion_metrics = compute_motion_metrics(
                final_distance,
                traces["horizontal_speed_mps"],
                traces["effective_target_speed_mps"],
                traces["horizontal_acceleration_mps2"],
                control_dt=control_dt,
                arrival_radius=args.arrival_radius,
            )
            arrival_collection_metrics = (
                compute_arrival_window_collection_metrics(
                    traces["collection_rate"],
                    arrival_steps=traces["waypoint_arrival_step"][:, -1],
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
            for index, row in enumerate(rows):
                row["num_waypoints"] = args.num_waypoints
                row["completed_waypoints"] = int(traces["completed_waypoints"][index])
                row["stop_reason"] = str(traces["stop_reason"][index])
                row["target_x"] = float(plan["targets"][-1, 0])
                row["target_z"] = float(plan["targets"][-1, 2])
                for waypoint in range(args.num_waypoints):
                    prefix = f"waypoint_{waypoint + 1}"
                    row[f"{prefix}_arrival_step"] = int(traces["waypoint_arrival_step"][index, waypoint])
                    row[f"{prefix}_completion_step"] = int(traces["waypoint_completion_step"][index, waypoint])
                    row[f"{prefix}_mean_collection"] = float(traces["waypoint_collection_mean"][index, waypoint])
            summary = build_summary(rows, horizon=horizon_steps * control_dt)
            metadata = _model_metadata(
                spec=spec, checkpoint=checkpoint, args=args
            )
            metadata.update(
                {
                    "physics_mode": physics_mode,
                    "mpm_grid_cell_size": cfg.mpm_grid_cell_size,
                    "mpm_implicit_viscosity_iterations": cfg.mpm_implicit_viscosity_iterations,
                    "mpm_flip_pic_damping_rate": cfg.mpm_flip_pic_damping_rate,
                    "mpm_particle_redistribution_iterations": cfg.mpm_particle_redistribution_iterations,
                    "particle_redistribution_interval_seconds": cfg.simulator_step_time,
                    "mpm_domain_min": list(cfg.mpm_domain_min),
                    "mpm_domain_max": list(cfg.mpm_domain_max),
                    "actor_min_distance_m": 3.0,
                    "critic_min_distance_m": 0.0,
                    "collection_window": "(final_waypoint_arrival, final_waypoint_arrival + 2s]",
                    "num_waypoints": args.num_waypoints,
                    "waypoint_targets": plan["targets"].tolist(),
                    "waypoint_obstacles": plan["walls"].tolist(),
                    "waypoint_travel_seconds": travel_steps * control_dt,
                    "hold_actions": "policy",
                    "intermediate_reset": "target_and_obstacle_geometry_only",
                    "parameter_names": list(PARAMETER_NAMES),
                    "parameter_config": parameter_config,
                    "base_sample_count": group_count,
                    "saltelli_rows": None if material_panel else len(samples),
                    "sampling_design": "initial_state_repeats" if material_panel else "saltelli",
                    "initial_state_protocol": "initial_state_protocol.json" if material_panel else None,
                    "rows_per_group": group_size,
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
                    "evaluation_completion": "final_waypoint_policy_observation_complete",
                    "early_terminal_trace_padding": "nan",
                    "hold_seconds": args.hold_seconds,
                    "observation_seconds": args.observation_seconds,
                    "first_collection_threshold": FIRST_COLLECTION_THRESHOLD,
                    "collection_threshold": args.collection_threshold,
                    "hysteresis_threshold": args.hysteresis_threshold,
                    "arrival_radius": args.arrival_radius,
                    "speed_scale": args.speed_scale,
                    "route_mode": route_mode,
                    "fixed_route_distance_m": None if material_panel else float(routes["route_distance"][0]),
                    "route_start": routes["starts"][0].tolist(),
                    "route_target": plan["targets"][-1].tolist(),
                    "route_pairing": (
                        "same initial displacement shared across materials and policies; initial_state_plan.npz"
                        if material_panel else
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
