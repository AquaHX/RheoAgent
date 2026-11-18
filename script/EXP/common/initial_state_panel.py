"""Outcome-blind material panel and explicitly indexed initial-state repeats."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

NAMES = ["mu", "rho", "yield_stress", "flow_index", "slip_length"]


def jitter_starts_along_x(starts, state_ids, seed, half_width, lower, upper):
    """Translate only the permitted route coordinate; validate every XYZ bound."""
    starts = np.array(starts, dtype=np.float32, copy=True)
    state_ids = np.asarray(state_ids)
    lower, upper = np.asarray(lower, dtype=np.float32), np.asarray(upper, dtype=np.float32)
    if starts.shape != (len(state_ids), 3) or lower.shape != (3,) or upper.shape != (3,):
        raise ValueError("invalid route/boundary dimensions")
    if not np.isfinite(starts).all() or not np.isfinite(half_width) or half_width <= 0:
        raise ValueError("initial positions and positive jitter must be finite")
    states, inverse = np.unique(state_ids, return_inverse=True)
    offsets = np.random.default_rng(seed).uniform(-half_width, half_width, len(states))
    starts[:, 0] += offsets[inverse]
    if np.any(starts < lower) or np.any(starts > upper):
        raise ValueError("initial-state plan violates configured bowl motion bounds")
    return starts


def repeated_panel(path, repeats, parameter_config):
    if repeats < 1:
        raise ValueError("initial-state repeats must be positive")
    with np.load(path, allow_pickle=False) as d:
        if list(d["parameter_names"]) != NAMES:
            raise ValueError("material panel has unexpected parameter order")
        panel = np.asarray(d["parameters"], dtype=np.float32)
    if panel.ndim != 2 or panel.shape[1] != 5 or not np.isfinite(panel).all():
        raise ValueError("material panel must be finite K x 5")
    if len(np.unique(panel, axis=0)) != len(panel):
        raise ValueError("material panel contains duplicates")
    for i, name in enumerate(NAMES):
        low, high = parameter_config[name]["range"]
        if np.any((panel[:, i] < low) | (panel[:, i] > high)):
            raise ValueError(f"panel parameter {name} is outside evaluation range")
    return (np.tile(panel, (repeats, 1)),
            np.tile(np.arange(len(panel), dtype=np.int32), repeats),
            np.repeat(np.arange(repeats, dtype=np.int32), len(panel)))


def save_plan(output_dir, path, samples, material_id, state_id, seed, **arrays):
    np.savez_compressed(Path(output_dir) / "initial_state_plan.npz",
                        parameters=samples, parameter_names=NAMES, material_id=material_id,
                        initial_state_id=state_id, trial_id=np.arange(len(samples)),
                        initial_state_seed=seed, **arrays)
    metadata = {
        "sampling_design": "fixed_materials_crossed_with_random_initial_states",
        "material_panel": str(Path(path).resolve()),
        "material_panel_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "n_materials": len(np.unique(material_id)), "states_per_material": len(np.unique(state_id)),
        "initial_state_seed": seed, "paired_across_policies": True,
        "endpoint_threshold_pct": 95,
        "endpoint_definition": "pour: valid terminal collection >=95%; transport: complete five-waypoint observation and mean target-region collection >=95%",
        "inference_scope": "conditional on the chosen checkpoints, materials and initial-state distribution",
        "not_saltelli": True,
    }
    (Path(output_dir) / "initial_state_protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")


def select_panel(source, output, count=7):
    with np.load(source, allow_pickle=False) as d:
        values = np.asarray(d["parameters"], dtype=np.float64)
        if list(d["parameter_names"]) != NAMES:
            raise ValueError("unexpected source parameter order")
    scaled = values.copy()
    scaled[:, 0] = np.log10(scaled[:, 0])
    low = np.array([-3,800,0,.25,0])
    width = np.array([5,800,200,1.25,.1])
    scaled = (scaled-low)/width
    selected = [int(np.argmin(np.sum((scaled-.5)**2,axis=1)))]
    for _ in range(count-1):
        distance = np.min(np.sum((scaled[:,None,:]-scaled[selected][None,:,:])**2,axis=2),axis=1)
        distance[selected] = -1
        selected.append(int(np.argmax(distance)))
    output = Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    np.savez_compressed(output,parameters=values[selected].astype(np.float32),
                        parameter_names=NAMES,source_row=selected)
    output.with_suffix(".json").write_text(json.dumps({
        "source": str(Path(source).resolve()), "selection": "nearest normalized center, then greedy farthest-point; no outcome inputs",
        "source_rows": selected, "count": count,
        "coordinates": "log10(mu), linear rho/yield_stress/flow_index/slip_length; theoretical range normalized",
    },indent=2)+"\n")
    print(output)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--count",type=int,default=7)
    args=parser.parse_args()
    select_panel(args.source,args.output,args.count)
