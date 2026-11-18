#!/usr/bin/env python3
"""Paired, fixed-horizon evaluation for Transport policies.

Every material receives the same distance-stratified routes and every lane runs
for the same wall-clock horizon. The evaluator separates:

* agent arrival: bowl center enters ``--arrival-radius``;
* fluid arrival: collection first reaches ``--collection-threshold``;
* retention: collection during a fixed window after first arrival;
* strict stability: the threshold is held on every step;
* hysteresis stability: enter at 95%, reset only below 93% by default.
* motion: actual bowl speed, target-directed speed, and horizontal acceleration.

Episodes that never arrive remain right-censored at the horizon. Compare RMST
(lower is faster), event rates, and route-paired deltas instead of averaging
only successful episode lengths. Retention comparisons use only complete,
equal-duration windows; partial late-arrival windows remain in the raw output.

Example:
    python script/EXP/exp2.1/transport/eval_fair_transport.py \
        --checkpoint logs/rsl_rl/transport_run/<run> \
        --materials WATER HONEY KETCHUP TOOTHPASTE \
        --routes-per-material 32 --horizon-seconds 5 \
        --speed-scale 2.0 --headless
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
from typing import Any, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[3]
SOURCE_DIR = PROJECT_ROOT / "source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

DEFAULT_MATERIALS = (
    "WATER",
    "GLYCEROL",
    "HONEY",
    "CORNSTARCH",
    "KETCHUP",
    "MAYONNAISE",
    "TOOTHPASTE",
    "TEST_MATERIAL_2",
)


@dataclass
class FixedHorizonTerminationsCfg:
    """Evaluation termination config that cannot stop on task success."""

    time_out: Any


def _hold_intervals(hold_seconds: float, control_dt: float) -> int:
    return max(1, int(math.ceil(hold_seconds / control_dt - 1e-9)))


def compute_collection_metrics(
    collection_trace: np.ndarray,
    *,
    control_dt: float,
    threshold: float,
    hysteresis_threshold: float,
    hold_seconds: float,
) -> dict[str, np.ndarray]:
    """Compute threshold and stability timing from a ``(steps, episodes)`` trace."""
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
    hold_intervals = _hold_intervals(hold_seconds, control_dt)
    hold_samples = hold_intervals + 1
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
        enters = values >= threshold - comparison_epsilon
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
    horizon = num_steps * control_dt
    observed_time = np.where(threshold_observed, first_time, horizon)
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
        retention_complete[episode] = requested_stop <= num_steps
        retention_observed_steps[episode] = len(window)
        retention_mean[episode] = float(np.mean(window))
        retention_min[episode] = float(np.min(window))
        retention_coverage[episode] = float(
            np.mean(window >= threshold - comparison_epsilon)
        )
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
        "fixed_horizon_collection": trace[-1].copy(),
        "peak_collection": np.max(trace, axis=0),
    }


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


def generate_paired_routes(
    *,
    material_names: Sequence[str],
    routes_per_material: int,
    position_range_x: tuple[float, float],
    position_range_z: tuple[float, float],
    min_distance: float,
    height: float,
    seed: int,
    candidate_count: int,
) -> dict[str, np.ndarray]:
    """Generate a distance-stratified route panel repeated for every material."""
    if not material_names:
        raise ValueError("at least one material is required")
    if routes_per_material <= 0:
        raise ValueError("routes_per_material must be greater than zero")
    if candidate_count < routes_per_material:
        raise ValueError("candidate_count must be at least routes_per_material")
    from rheo_env.transport.transport_env import sample_route_pairs

    rng = np.random.default_rng(seed)
    starts, targets = sample_route_pairs(
        num_routes=candidate_count,
        position_range_x=position_range_x,
        position_range_z=position_range_z,
        min_distance=min_distance,
        height=height,
        rng=rng,
    )
    distances = np.linalg.norm(targets[:, [0, 2]] - starts[:, [0, 2]], axis=1)
    order = np.argsort(distances)
    selected = order[
        np.linspace(0, len(order) - 1, routes_per_material).round().astype(np.int64)
    ]
    panel_starts = starts[selected]
    panel_targets = targets[selected]
    panel_distances = distances[selected]
    material_count = len(material_names)
    return {
        "starts": np.tile(panel_starts, (material_count, 1)),
        "targets": np.tile(panel_targets, (material_count, 1)),
        "route_distance": np.tile(panel_distances, material_count),
        "route_id": np.tile(np.arange(routes_per_material, dtype=np.int64), material_count),
        "material_index": np.repeat(
            np.arange(material_count, dtype=np.int64), routes_per_material
        ),
        "panel_starts": panel_starts,
        "panel_targets": panel_targets,
        "panel_distances": panel_distances,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fair paired Transport evaluation with separate arrival, retention, "
            "and fixed-horizon metrics"
        )
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint .pt file or run directory (latest numbered model is selected)",
    )
    parser.add_argument("--materials", nargs="+", default=list(DEFAULT_MATERIALS))
    parser.add_argument("--routes-per-material", type=int, default=32)
    parser.add_argument("--horizon-seconds", type=float, default=5.0)
    parser.add_argument("--hold-seconds", type=float, default=2.0)
    parser.add_argument("--collection-threshold", type=float, default=0.95)
    parser.add_argument("--hysteresis-threshold", type=float, default=0.93)
    parser.add_argument("--arrival-radius", type=float, default=0.03)
    parser.add_argument(
        "--speed-scale",
        type=float,
        default=2.0,
        help="Multiply configured action speed limits (2.0 maps Transport 0.5 to 1.0)",
    )
    parser.add_argument(
        "--slip-length",
        type=float,
        default=None,
        help="Wall slip length (defaults to the Transport environment setting)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--route-candidates", type=int, default=20_000)
    parser.add_argument("--film", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--headless", dest="headless", action="store_true")
    parser.add_argument("--render", dest="headless", action="store_false")
    parser.set_defaults(headless=True)
    return parser.parse_args(argv)


def _material_properties(material_names: Sequence[str]) -> dict[str, np.ndarray]:
    from rheo import macros

    properties = {
        "rho": [],
        "mu": [],
        "yield_stress": [],
        "flow_index": [],
    }
    for name in material_names:
        material_id = getattr(macros, name, None)
        if material_id is None or material_id not in macros.RHO:
            raise ValueError(f"unknown fluid material: {name}")
        properties["rho"].append(float(macros.RHO[material_id]))
        properties["mu"].append(float(macros.MU[material_id]))
        properties["yield_stress"].append(float(macros.YIELD_STRESS[material_id]))
        properties["flow_index"].append(float(macros.FLOW_INDEX[material_id]))
    return {
        key: np.asarray(values, dtype=np.float32) for key, values in properties.items()
    }


def _safe_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    return float(np.mean(values[finite])) if finite.any() else float("nan")


def _step_to_time(steps: np.ndarray, control_dt: float) -> np.ndarray:
    steps = np.asarray(steps, dtype=np.int64)
    return np.where(steps >= 0, steps * control_dt, np.nan)


def build_episode_rows(
    *,
    material_names: Sequence[str],
    routes: dict[str, np.ndarray],
    properties: dict[str, np.ndarray],
    collection_metrics: dict[str, np.ndarray],
    motion_metrics: dict[str, np.ndarray],
    collection_trace: np.ndarray,
    control_dt: float,
    hold_seconds: float,
    slip_length: float,
) -> list[dict[str, Any]]:
    """Build one flat output row per material-route episode."""
    hold_intervals = _hold_intervals(hold_seconds, control_dt)
    strict_time = _step_to_time(
        collection_metrics["strict_completion_step"], control_dt
    )
    hysteresis_time = _step_to_time(
        collection_metrics["hysteresis_completion_step"], control_dt
    )
    ideal_completion_step = (
        collection_metrics["first_threshold_step"] + hold_intervals
    )
    strict_delay = np.where(
        collection_metrics["strict_stable_success"],
        (collection_metrics["strict_completion_step"] - ideal_completion_step)
        * control_dt,
        np.nan,
    )
    hysteresis_delay = np.where(
        collection_metrics["hysteresis_stable_success"],
        (collection_metrics["hysteresis_completion_step"] - ideal_completion_step)
        * control_dt,
        np.nan,
    )
    rows = []
    for episode, material_index in enumerate(routes["material_index"]):
        material_index = int(material_index)
        agent_step = int(motion_metrics["agent_arrival_step"][episode])
        collection_at_arrival = (
            float(collection_trace[agent_step - 1, episode])
            if agent_step > 0
            else float("nan")
        )
        start = routes["starts"][episode]
        target = routes["targets"][episode]
        rows.append(
            {
                "material": material_names[material_index],
                "route_id": int(routes["route_id"][episode]),
                "route_distance_m": float(routes["route_distance"][episode]),
                "start_x": float(start[0]),
                "start_z": float(start[2]),
                "target_x": float(target[0]),
                "target_z": float(target[2]),
                "rho": float(properties["rho"][material_index]),
                "mu": float(properties["mu"][material_index]),
                "yield_stress": float(properties["yield_stress"][material_index]),
                "flow_index": float(properties["flow_index"][material_index]),
                "slip_length": float(slip_length),
                "agent_arrival_observed": bool(
                    motion_metrics["agent_arrival_observed"][episode]
                ),
                "agent_arrival_time_s": float(
                    motion_metrics["agent_arrival_time"][episode]
                ),
                "agent_arrival_observed_time_s": float(
                    motion_metrics["agent_arrival_observed_time"][episode]
                ),
                "threshold_observed": bool(
                    collection_metrics["threshold_observed"][episode]
                ),
                "first_threshold_time_s": float(
                    collection_metrics["first_threshold_time"][episode]
                ),
                "threshold_observed_time_s": float(
                    collection_metrics["observed_time"][episode]
                ),
                "strict_stable_success": bool(
                    collection_metrics["strict_stable_success"][episode]
                ),
                "strict_completion_time_s": float(strict_time[episode]),
                "strict_instability_delay_s": float(strict_delay[episode]),
                "hysteresis_stable_success": bool(
                    collection_metrics["hysteresis_stable_success"][episode]
                ),
                "hysteresis_completion_time_s": float(hysteresis_time[episode]),
                "hysteresis_instability_delay_s": float(hysteresis_delay[episode]),
                "retention_window_complete": bool(
                    collection_metrics["retention_window_complete"][episode]
                ),
                "retention_observed_steps": int(
                    collection_metrics["retention_observed_steps"][episode]
                ),
                "retention_observed_duration_s": float(
                    max(0, collection_metrics["retention_observed_steps"][episode] - 1)
                    * control_dt
                ),
                "retention_mean": float(collection_metrics["retention_mean"][episode]),
                "retention_min": float(collection_metrics["retention_min"][episode]),
                "retention_coverage95": float(
                    collection_metrics["retention_coverage"][episode]
                ),
                "collection_at_agent_arrival": collection_at_arrival,
                "fixed_horizon_collection": float(
                    collection_metrics["fixed_horizon_collection"][episode]
                ),
                "peak_collection": float(
                    collection_metrics["peak_collection"][episode]
                ),
                "transport_horizontal_speed_mean_mps": float(
                    motion_metrics["transport_horizontal_speed_mean"][episode]
                ),
                "transport_effective_speed_mean_mps": float(
                    motion_metrics["transport_effective_speed_mean"][episode]
                ),
                "transport_horizontal_speed_peak_mps": float(
                    motion_metrics["transport_horizontal_speed_peak"][episode]
                ),
                "transport_horizontal_acceleration_mean_mps2": float(
                    motion_metrics["transport_horizontal_acceleration_mean"][episode]
                ),
                "transport_horizontal_acceleration_peak_mps2": float(
                    motion_metrics["transport_horizontal_acceleration_peak"][episode]
                ),
            }
        )
    return rows


def build_summary_rows(
    rows: Sequence[dict[str, Any]],
    *,
    material_names: Sequence[str],
    horizon: float,
) -> list[dict[str, Any]]:
    """Aggregate fair per-material summaries, including censored RMST metrics."""
    summaries = []
    for material in material_names:
        group = [row for row in rows if row["material"] == material]
        threshold_events = np.asarray(
            [row["threshold_observed"] for row in group], dtype=bool
        )
        threshold_times = np.asarray(
            [row["threshold_observed_time_s"] for row in group], dtype=np.float64
        )
        arrival_events = np.asarray(
            [row["agent_arrival_observed"] for row in group], dtype=bool
        )
        arrival_times = np.asarray(
            [row["agent_arrival_observed_time_s"] for row in group], dtype=np.float64
        )
        summary = {
            "material": material,
            "episodes": len(group),
            "agent_arrival_rate": float(np.mean(arrival_events)),
            "agent_arrival_rmst_s": restricted_mean_time_to_event(
                arrival_times, arrival_events, horizon=horizon
            ),
            "threshold_rate": float(np.mean(threshold_events)),
            "threshold_rmst_s": restricted_mean_time_to_event(
                threshold_times, threshold_events, horizon=horizon
            ),
            "first_threshold_mean_events_s": _safe_mean(
                np.asarray(
                    [row["first_threshold_time_s"] for row in group],
                    dtype=np.float64,
                )
            ),
            "strict_stable_rate": float(
                np.mean([row["strict_stable_success"] for row in group])
            ),
            "hysteresis_stable_rate": float(
                np.mean([row["hysteresis_stable_success"] for row in group])
            ),
            "strict_completion_mean_events_s": _safe_mean(
                np.asarray(
                    [row["strict_completion_time_s"] for row in group],
                    dtype=np.float64,
                )
            ),
            "strict_instability_delay_mean_s": _safe_mean(
                np.asarray(
                    [row["strict_instability_delay_s"] for row in group],
                    dtype=np.float64,
                )
            ),
            "retention_window_complete_rate": float(
                np.mean([row["retention_window_complete"] for row in group])
            ),
            "retention_window_complete_rate_given_threshold": _safe_mean(
                np.asarray(
                    [
                        row["retention_window_complete"]
                        for row in group
                        if row["threshold_observed"]
                    ],
                    dtype=np.float64,
                )
            ),
            "retention_mean_observed": _safe_mean(
                np.asarray([row["retention_mean"] for row in group])
            ),
            "retention_mean_complete_windows": _safe_mean(
                np.asarray(
                    [
                        row["retention_mean"]
                        for row in group
                        if row["retention_window_complete"]
                    ]
                )
            ),
            "retention_min_observed_mean": _safe_mean(
                np.asarray([row["retention_min"] for row in group])
            ),
            "retention_coverage95_observed_mean": _safe_mean(
                np.asarray([row["retention_coverage95"] for row in group])
            ),
            "fixed_horizon_collection_mean": _safe_mean(
                np.asarray([row["fixed_horizon_collection"] for row in group])
            ),
            "peak_collection_mean": _safe_mean(
                np.asarray([row["peak_collection"] for row in group])
            ),
            "transport_horizontal_speed_mean_mps": _safe_mean(
                np.asarray(
                    [row["transport_horizontal_speed_mean_mps"] for row in group]
                )
            ),
            "transport_effective_speed_mean_mps": _safe_mean(
                np.asarray(
                    [row["transport_effective_speed_mean_mps"] for row in group]
                )
            ),
            "transport_horizontal_acceleration_mean_mps2": _safe_mean(
                np.asarray(
                    [
                        row["transport_horizontal_acceleration_mean_mps2"]
                        for row in group
                    ]
                )
            ),
            "transport_horizontal_acceleration_peak_mps2": _safe_mean(
                np.asarray(
                    [
                        row["transport_horizontal_acceleration_peak_mps2"]
                        for row in group
                    ]
                )
            ),
        }
        summaries.append(summary)
    return summaries


def build_paired_delta_rows(
    rows: Sequence[dict[str, Any]], material_names: Sequence[str]
) -> list[dict[str, Any]]:
    """Build route-matched pairwise deltas without dropping discordant failures."""
    by_key = {(row["material"], row["route_id"]): row for row in rows}
    route_ids = sorted({int(row["route_id"]) for row in rows})
    paired = []
    for index_a, material_a in enumerate(material_names):
        for material_b in material_names[index_a + 1 :]:
            for route_id in route_ids:
                a = by_key[(material_a, route_id)]
                b = by_key[(material_b, route_id)]
                both_threshold = bool(
                    a["threshold_observed"] and b["threshold_observed"]
                )
                both_retention_complete = bool(
                    a["retention_window_complete"]
                    and b["retention_window_complete"]
                )
                paired.append(
                    {
                        "material_a": material_a,
                        "material_b": material_b,
                        "route_id": route_id,
                        "route_distance_m": a["route_distance_m"],
                        "a_threshold_observed": a["threshold_observed"],
                        "b_threshold_observed": b["threshold_observed"],
                        "both_threshold_observed": both_threshold,
                        "delta_first_threshold_s_b_minus_a": (
                            b["first_threshold_time_s"]
                            - a["first_threshold_time_s"]
                            if both_threshold
                            else float("nan")
                        ),
                        "a_strict_stable_success": a["strict_stable_success"],
                        "b_strict_stable_success": b["strict_stable_success"],
                        "delta_fixed_collection_b_minus_a": (
                            b["fixed_horizon_collection"]
                            - a["fixed_horizon_collection"]
                        ),
                        "a_retention_window_complete": a[
                            "retention_window_complete"
                        ],
                        "b_retention_window_complete": b[
                            "retention_window_complete"
                        ],
                        "both_retention_windows_complete": both_retention_complete,
                        "delta_retention_mean_b_minus_a": (
                            b["retention_mean"] - a["retention_mean"]
                            if both_retention_complete
                            else float("nan")
                        ),
                        "delta_effective_speed_mps_b_minus_a": (
                            b["transport_effective_speed_mean_mps"]
                            - a["transport_effective_speed_mean_mps"]
                        ),
                        "delta_acceleration_mps2_b_minus_a": (
                            b["transport_horizontal_acceleration_mean_mps2"]
                            - a["transport_horizontal_acceleration_mean_mps2"]
                        ),
                    }
                )
    return paired


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_output_dir() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return PROJECT_ROOT / "outputs" / f"transport_fair_eval_{timestamp}"


def run_evaluation(args: argparse.Namespace) -> Path:
    import gymnasium as gym
    import torch

    from rheo import init_taichi
    from rheo.utils.misc import set_headless_mode, set_random_seed
    from rheo_env.rsl_rl_wrapper import RslRlVecEnvWrapper
    from rheo_env.utils import get_env_cfgs
    from rsl_rl.runners import OnPolicyRunner

    checkpoint = resolve_checkpoint(args.checkpoint)
    material_names = tuple(name.upper() for name in args.materials)
    if len(material_names) < 2:
        raise ValueError("fair paired evaluation requires at least two materials")
    if len(set(material_names)) != len(material_names):
        raise ValueError("materials must not contain duplicates")
    properties = _material_properties(material_names)
    if args.horizon_seconds <= 0.0 or args.hold_seconds <= 0.0:
        raise ValueError("horizon and hold durations must be greater than zero")
    if args.hold_seconds > args.horizon_seconds:
        raise ValueError("hold duration cannot exceed evaluation horizon")
    if args.speed_scale <= 0.0:
        raise ValueError("speed_scale must be greater than zero")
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
    cfg.actions.action_scale_v = tuple(
        value * args.speed_scale for value in cfg.actions.action_scale_v
    )
    slip_length = (
        float(cfg.actions.kinematic_boundary_slip_length)
        if args.slip_length is None
        else float(args.slip_length)
    )
    if slip_length < 0.0:
        raise ValueError("slip_length must be non-negative")
    base_control_dt = float(cfg.simulator_step_time) * int(cfg.decimation)
    horizon_steps = max(
        1, int(math.ceil(args.horizon_seconds / base_control_dt - 1e-9))
    )
    # The evaluation owns termination. Keep the environment alive for every
    # sample through the full horizon, including samples that become stable.
    cfg.max_episode_length = (horizon_steps + 1) * int(cfg.decimation)
    cfg.terminations = FixedHorizonTerminationsCfg(
        time_out=cfg.terminations.time_out
    )

    routes = generate_paired_routes(
        material_names=material_names,
        routes_per_material=args.routes_per_material,
        position_range_x=cfg.task.route_position_range_x,
        position_range_z=cfg.task.route_position_range_z,
        min_distance=cfg.task.min_route_distance,
        height=cfg.task.target_height,
        seed=args.seed,
        candidate_count=args.route_candidates,
    )
    num_envs = len(routes["route_id"])
    if args.headless:
        set_headless_mode(True)
    set_random_seed(args.seed)
    init_taichi(
        num_envs=num_envs,
        device_memory_GB=min(20, max(4, 2 + num_envs * 0.04)),
    )
    env = gym.make(
        env_info.gym_id,
        num_envs=num_envs,
        seed=args.seed,
        device="cuda",
        render_mode=None if args.headless else "human",
        cfg=cfg,
        material="WATER",
    )
    env = RslRlVecEnvWrapper(env)
    unwrapped = env.unwrapped
    env_ids = np.arange(num_envs, dtype=np.int32)
    unwrapped.set_episode_initial_positions(
        env_ids, routes["starts"], routes["targets"]
    )
    material_index = routes["material_index"]
    unwrapped.set_physical_props(
        env_ids=env_ids,
        rho=properties["rho"][material_index],
        mu=properties["mu"][material_index],
        yield_stress=properties["yield_stress"][material_index],
        flow_index=properties["flow_index"][material_index],
    )
    unwrapped.taichi_env.simulator.set_slip_length(
        env_ids=env_ids,
        slip_length=np.full(num_envs, slip_length, dtype=np.float32),
    )
    if unwrapped.transport_state is not None:
        unwrapped.transport_state.reset()
    unwrapped._env_step_counters.zero_()
    env.episode_length_buf.zero_()

    observations = env.get_observations()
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
    runner.load(str(checkpoint), load_optimizer=False)
    policy = runner.get_inference_policy(device=device)

    control_dt = (
        float(unwrapped.cfg.simulator_step_time) * int(unwrapped.decimation)
    )
    collection_trace = np.empty((horizon_steps, num_envs), dtype=np.float32)
    distance_trace = np.empty_like(collection_trace)
    horizontal_speed_trace = np.empty_like(collection_trace)
    horizontal_velocity_trace = np.empty(
        (horizon_steps, num_envs, 2), dtype=np.float32
    )

    effector = unwrapped.agent.effectors[0]
    with torch.inference_mode():
        for step in range(horizon_steps):
            actions = policy(observations)
            observations, _reward, dones, _extras = env.step(actions)
            if bool(torch.any(dones)):
                raise RuntimeError(
                    "an evaluation lane terminated before the fixed horizon; "
                    "evaluation termination isolation is broken"
                )
            state = unwrapped.transport_state
            if state is None:
                raise RuntimeError("Transport state was not updated during evaluation")
            collection_trace[step] = state.collection_rate.detach().cpu().numpy()
            try:
                checkpoint_state = effector.get_ckpt(env_ids=None, device=device)
            except TypeError:
                checkpoint_state = effector.get_ckpt(env_ids=None)
            positions = checkpoint_state["pos"]
            velocities = checkpoint_state["v"]
            if isinstance(positions, torch.Tensor):
                positions = positions.detach().cpu().numpy()
            if isinstance(velocities, torch.Tensor):
                velocities = velocities.detach().cpu().numpy()
            positions = np.asarray(positions)
            velocities = np.asarray(velocities)
            distance_trace[step] = np.linalg.norm(
                positions[:, [0, 2]] - routes["targets"][:, [0, 2]], axis=1
            )
            horizontal = velocities[:, [0, 2]]
            horizontal_velocity_trace[step] = horizontal
            horizontal_speed_trace[step] = np.linalg.norm(horizontal, axis=1)

    effective_speed_trace = compute_target_progress_speed(
        distance_trace,
        initial_distance=routes["route_distance"],
        control_dt=control_dt,
    )

    velocity_delta = np.diff(
        horizontal_velocity_trace,
        axis=0,
        prepend=np.zeros((1, num_envs, 2), dtype=np.float32),
    )
    horizontal_acceleration_trace = np.linalg.norm(velocity_delta, axis=2) / control_dt

    collection_metrics = compute_collection_metrics(
        collection_trace,
        control_dt=control_dt,
        threshold=args.collection_threshold,
        hysteresis_threshold=args.hysteresis_threshold,
        hold_seconds=args.hold_seconds,
    )
    motion_metrics = compute_motion_metrics(
        distance_trace,
        horizontal_speed_trace,
        effective_speed_trace,
        horizontal_acceleration_trace,
        control_dt=control_dt,
        arrival_radius=args.arrival_radius,
    )
    rows = build_episode_rows(
        material_names=material_names,
        routes=routes,
        properties=properties,
        collection_metrics=collection_metrics,
        motion_metrics=motion_metrics,
        collection_trace=collection_trace,
        control_dt=control_dt,
        hold_seconds=args.hold_seconds,
        slip_length=slip_length,
    )
    horizon = horizon_steps * control_dt
    summaries = build_summary_rows(
        rows, material_names=material_names, horizon=horizon
    )
    paired = build_paired_delta_rows(rows, material_names)

    output_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(output_dir / "episodes.csv", rows)
    _write_csv(output_dir / "summary.csv", summaries)
    _write_csv(output_dir / "paired_deltas.csv", paired)
    np.savez_compressed(
        output_dir / "traces.npz",
        collection_rate=collection_trace,
        agent_target_distance_m=distance_trace,
        horizontal_speed_mps=horizontal_speed_trace,
        effective_target_speed_mps=effective_speed_trace,
        horizontal_velocity_mps=horizontal_velocity_trace,
        horizontal_acceleration_mps2=horizontal_acceleration_trace,
        starts=routes["starts"],
        targets=routes["targets"],
        route_id=routes["route_id"],
        route_distance_m=routes["route_distance"],
        material_index=routes["material_index"],
        material_names=np.asarray(material_names),
        control_dt=np.asarray(control_dt),
    )
    metadata = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _checkpoint_sha256(checkpoint),
        "materials": list(material_names),
        "properties": {key: value.tolist() for key, value in properties.items()},
        "routes_per_material": args.routes_per_material,
        "seed": args.seed,
        "control_dt": control_dt,
        "horizon_seconds_requested": args.horizon_seconds,
        "horizon_seconds_actual": horizon,
        "horizon_steps": horizon_steps,
        "hold_seconds": args.hold_seconds,
        "collection_threshold": args.collection_threshold,
        "hysteresis_threshold": args.hysteresis_threshold,
        "arrival_radius": args.arrival_radius,
        "speed_scale": args.speed_scale,
        "slip_length": slip_length,
        "route_distance_min": float(routes["panel_distances"].min()),
        "route_distance_max": float(routes["panel_distances"].max()),
        "arguments": vars(args),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    env.close()

    print(f"Checkpoint: {checkpoint}")
    print(
        f"Paired routes: {args.routes_per_material} per material, "
        f"distance {metadata['route_distance_min']:.3f}-"
        f"{metadata['route_distance_max']:.3f} m"
    )
    print(
        "material          hit95  strict  hysteresis  RMST95  final_col  "
        "retention  effective_v"
    )
    for summary in summaries:
        retention = summary["retention_mean_complete_windows"]
        retention_text = (
            f"{retention * 100:8.2f}%" if math.isfinite(retention) else "      n/a"
        )
        print(
            f"{summary['material']:<17} "
            f"{summary['threshold_rate'] * 100:5.1f}% "
            f"{summary['strict_stable_rate'] * 100:6.1f}% "
            f"{summary['hysteresis_stable_rate'] * 100:10.1f}% "
            f"{summary['threshold_rmst_s']:7.3f} "
            f"{summary['fixed_horizon_collection_mean'] * 100:8.2f}% "
            f"{retention_text} "
            f"{summary['transport_effective_speed_mean_mps']:11.3f}"
        )
    print(f"Artifacts: {output_dir}")
    return output_dir


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_evaluation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
