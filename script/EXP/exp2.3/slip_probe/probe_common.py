"""Small, dependency-light helpers shared by calibration probes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "source"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))


def _density(macros, material_id: int) -> float:
    if material_id not in macros.RHO:
        raise ValueError(f"{macros.MAT_NAME[material_id]!r} has no measured density yet; pass rho explicitly")
    return float(macros.RHO[material_id])


def load_material_defaults(name: str) -> dict:
    """Resolve a material name to the HB parameters stored in ``rheo.macros``."""
    from rheo import macros

    requested = str(name).strip().lower().replace("_", "-")
    aliases = {value.lower().replace("_", "-"): key for key, value in macros.MAT_NAME.items()}
    aliases.update({key.lower().replace("_", "-"): value for key, value in vars(macros).items()
                    if key.isupper() and isinstance(value, int) and value in macros.MAT_NAME})
    matches = [aliases[requested]] if requested in aliases else []
    if not matches:
        available = ", ".join(sorted(set(macros.MAT_NAME.values())))
        raise ValueError(f"unknown material {name!r}; available names: {available}")
    material_id = matches[0]
    if macros.MAT_CLASS[material_id] != macros.MAT_LIQUID:
        raise ValueError(f'{name!r} is not a liquid HB material')
    result = {
        "material_name": macros.MAT_NAME[material_id],
        "material_id": int(material_id),
        "K": float(macros.MU[material_id]),
        "rho": _density(macros, material_id),
        "tau_y": float(macros.YIELD_STRESS[material_id]),
        "n": float(macros.FLOW_INDEX[material_id]),
        "source": "material_table",
    }
    from rheo.calibrated_params import CALIBRATION_ID, DENSITY_SOURCE, MEASURED_MATERIALS, SOURCE_DIR
    symbol = next((s for s, i in macros.LIQUID_BY_SYMBOL.items() if i == material_id), None)
    entry = MEASURED_MATERIALS.get(symbol)
    if entry is not None:
        result['calibration'] = dict(id=CALIBRATION_ID, rheometry=SOURCE_DIR, density_source=DENSITY_SOURCE,
                                     parameter_module='rheo.calibrated_params')
    return result


def resolve_material_parameters(args) -> dict:
    """Resolve material defaults and explicit CLI overrides, recording provenance."""
    fields = ("K", "rho", "tau_y", "n")
    defaults = load_material_defaults(args.material) if args.material else {
        "material_name": "explicit", "material_id": None, "source": "explicit_cli"}
    explicit = {field: float(getattr(args, field)) for field in fields
                if getattr(args, field, None) is not None}
    if not args.material and len(explicit) != len(fields):
        raise ValueError("without --material, provide --K --rho --tau-y --n")
    result = dict(defaults, **explicit)
    for field in fields:
        value = result[field]
        if not np.isfinite(value) or value < 0 or (field in ("rho", "n") and value == 0):
            raise ValueError(f"invalid {field}: {value}")
    if args.material and explicit:
        result["source"] = "material_table_plus_explicit_cli"
    result["field_sources"] = {field: "explicit_cli" if field in explicit else "rheo.macros"
                               for field in fields}
    result["explicit_overrides"] = explicit
    return result


def apply_physics_params(env, lane_ids: np.ndarray, params: np.ndarray) -> None:
    """Apply ``(K, rho, tau_y, n, slip)`` rows to vector-environment lanes."""
    lane_ids = np.asarray(lane_ids, dtype=np.int32).reshape(-1)
    params = np.asarray(params, dtype=np.float32)
    if params.shape != (len(lane_ids), 5):
        raise ValueError(f"params must have shape {(len(lane_ids), 5)}, got {params.shape}")
    simulator = env.unwrapped.taichi_env.simulator
    simulator.set_physical_props(
        env_ids=lane_ids,
        rho=params[:, 1],
        mu=params[:, 0],
        yield_stress=params[:, 2],
        flow_index=params[:, 3],
    )
    model = getattr(env.unwrapped.cfg.actions, "kinematic_boundary_friction_model", "")
    if model != "hb_wall_traction":
        raise RuntimeError(f"receiver calibration requires hb_wall_traction, got {model!r}")
    simulator.set_slip_length(env_ids=lane_ids, slip_length=params[:, 4])


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

