#!/usr/bin/env python3
"""Shared Pouring parameter semantics for evaluation and analysis scripts.

The fifth Pouring physics channel is the cup-wall Navier slip length ``b``
(meters).  The simulator and the training observation code still expose the
legacy generic name ``friction`` in a few low-level APIs, so this module keeps
name compatibility while making analysis outputs use ``slip_length`` and the
correct units.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_SOURCE_ROOT = _PROJECT_ROOT / "source"
if str(_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT))

from rheo.utils.physics_normalization import (  # noqa: E402
    get_friction_log_scale,
    get_mu_log_scale,
    get_physics_parameter_ranges,
)
from rheo_env.pouring import PouringEnvCfg  # noqa: E402


PARAM_NAMES = ("mu", "rho", "yield_stress", "flow_index", "slip_length")
LEGACY_WALL_PARAMETER = "friction"
WALL_PARAMETER = "slip_length"


def canonical_parameter(name: str) -> str:
    """Map the historical fifth-channel name to the Pouring name."""
    return WALL_PARAMETER if name == LEGACY_WALL_PARAMETER else name


def legacy_parameter(name: str) -> str:
    """Return the historical name used by pre-slip-length result files."""
    return LEGACY_WALL_PARAMETER if canonical_parameter(name) == WALL_PARAMETER else name


def training_ranges(cfg=None) -> dict[str, tuple[float, float]]:
    """Read the exact physics ranges used by Pouring training."""
    cfg = cfg or PouringEnvCfg()
    generic = get_physics_parameter_ranges(cfg)
    return {
        "rho": tuple(generic["rho"]),
        "mu": tuple(generic["mu"]),
        "yield_stress": tuple(generic["yield_stress"]),
        "flow_index": tuple(generic["flow_index"]),
        WALL_PARAMETER: tuple(generic["friction"]),
    }


def wall_log_scale(cfg=None) -> bool:
    return get_friction_log_scale(cfg or PouringEnvCfg())


def analysis_parameter_config(cfg=None) -> dict[str, dict]:
    cfg = cfg or PouringEnvCfg()
    ranges = training_ranges(cfg)
    return {
        "mu": {
            "range": ranges["mu"], "log_scale": get_mu_log_scale(cfg), "unit": "Pa*s",
            "display_name": "Viscosity mu", "blind_col": "blind_mu_ratio",
        },
        "rho": {
            "range": ranges["rho"], "log_scale": False, "unit": "kg/m^3",
            "display_name": "Density rho", "blind_col": "blind_rho_ratio",
        },
        "yield_stress": {
            "range": ranges["yield_stress"], "log_scale": False, "unit": "Pa",
            "display_name": "Yield stress tau_y", "blind_col": "blind_yield_stress_ratio",
        },
        "flow_index": {
            "range": ranges["flow_index"], "log_scale": False, "unit": "",
            "display_name": "Flow index n", "blind_col": "blind_flow_index_ratio",
        },
        WALL_PARAMETER: {
            "range": ranges[WALL_PARAMETER], "log_scale": wall_log_scale(cfg), "unit": "m",
            "display_name": "Wall slip length b", "blind_col": "blind_slip_length_ratio",
        },
    }


def get_column(row_or_frame, name: str):
    """Read a canonical column, falling back to legacy ``friction``."""
    name = canonical_parameter(name)
    if name in row_or_frame:
        return row_or_frame[name]
    legacy = legacy_parameter(name)
    if legacy in row_or_frame:
        return row_or_frame[legacy]
    raise KeyError(f"Missing Pouring parameter column '{name}' (legacy '{legacy}' also absent)")


def ensure_parameter_columns(frame):
    """Return a frame with canonical parameter columns, preserving old columns."""
    name = WALL_PARAMETER
    aliases = {
        name: LEGACY_WALL_PARAMETER,
        f"blind_{name}_ratio": f"blind_{LEGACY_WALL_PARAMETER}_ratio",
        f"blind_{name}_step": f"blind_{LEGACY_WALL_PARAMETER}_step",
        f"blind_{name}_efficiency": f"blind_{LEGACY_WALL_PARAMETER}_efficiency",
    }
    missing = [
        (canonical, legacy)
        for canonical, legacy in aliases.items()
        if canonical not in frame and legacy in frame
    ]
    if missing:
        frame = frame.copy()
        for canonical, legacy in missing:
            frame[canonical] = frame[legacy]
    return frame


def canonicalize_mapping(mapping: Mapping[str, object]) -> dict[str, object]:
    """Copy a parameter mapping while accepting legacy ``friction`` input."""
    result = dict(mapping)
    if WALL_PARAMETER not in result and LEGACY_WALL_PARAMETER in result:
        result[WALL_PARAMETER] = result[LEGACY_WALL_PARAMETER]
    result.pop(LEGACY_WALL_PARAMETER, None)
    return result


def sample_to_mapping(sample: np.ndarray) -> dict[str, float]:
    return {name: float(sample[i]) for i, name in enumerate(PARAM_NAMES)}
