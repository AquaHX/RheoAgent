"""Validated real-data adapters and completed simulation-curve loading."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from receiver_features import clean_curve


def csv_rows(path):
    with Path(path).open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f'empty CSV: {path}')
    return rows


def read_real_curve(path, initial_fill_g=None, tare_g=0.):
    """Read one repeat, honoring existing OCR fit_included flags.

    Mass in grams is net received mass after subtracting the explicit tare.
    Percent data is declared by the caller to be percent of initial fill.
    Multiple videos/materials in an aggregate CSV are rejected.
    """
    path = Path(path)
    rows = csv_rows(path)
    for key in ('video', 'material'):
        values = {r[key] for r in rows if r.get(key)}
        if len(values) > 1:
            raise ValueError(f'{path}: provide one repeat/material per CSV ({key} is mixed)')
    if initial_fill_g is not None and (not np.isfinite(initial_fill_g) or initial_fill_g <= 0):
        raise ValueError('initial fill must be finite and positive')
    if not np.isfinite(tare_g):
        raise ValueError('tare must be finite')
    time_key = next((key for key in ('time_after_stop_s', 'time_since_spin_end_s') if key in rows[0]), None)
    mass_key = next((key for key in ('mass_pct', 'receiver_mass_pct', 'mass_g', 'fitted_scale_mass_g') if key in rows[0]), None)
    if time_key is None or mass_key is None:
        raise ValueError(f'{path}: unsupported time/mass columns')
    is_pct = mass_key.endswith('pct')
    if is_pct and tare_g != 0:
        raise ValueError('tare in grams cannot be applied to percentage input')
    if not is_pct and initial_fill_g is None:
        raise ValueError(f'{path}: grams require --initial-fill-g; never use the final reading as fill')
    pairs = []
    for row in rows:
        if row.get('fit_included', '1').strip().lower() in ('0', 'false'):
            continue
        if row.get(mass_key, '').strip() in ('', 'None'):
            continue
        t, y = float(row[time_key]), float(row[mass_key])
        if not np.isfinite(t) or not np.isfinite(y):
            raise ValueError(f'{path}: non-finite measurement')
        if t >= 0:
            pairs.append((t, y if is_pct else (y-tare_g)*100./initial_fill_g))
    if len(pairs) < 3:
        raise ValueError(f'{path}: need at least three included post-stop readings')
    curve = clean_curve(*zip(*pairs))
    provenance = dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      mass_column=mass_key, initial_fill_g=initial_fill_g, tare_g=tare_g,
                      normalization='percent_of_initial_fill', included_unique_samples=len(curve[0]))
    return curve, provenance


def simulation_signature(meta):
    """Exclude lane/slip and hold duration, retain parameters affecting the motion."""
    keys = ('material', 'control_dt_s', 'physics_dt_s', 'dx_m', 'rotation_axis_world',
            'omega_signed_rad_s', 'duration_executed_s', 'settle_s_executed',
            'agent_pos', 'target_pos', 'wall_subgrid_coefficient', 'seed',
            'receiver_mass_mode', 'receiver_rim_margin_m', 'receiver_sdf_sha256')
    return {key: meta[key] for key in keys}


def load_simulations(root):
    audit_path = Path(root)/'capture_validation.json'
    if audit_path.exists() and not json.loads(audit_path.read_text())['sampled_capture_pass']:
        raise ValueError(f'{root}: capture audit failed; spilled material must not be used for calibration')
    directories = sorted(Path(root).glob('lambda_*/'))
    if not directories:
        raise ValueError(f'no lambda_* directories in {root}')
    simulations = []
    signature = None
    for directory in directories:
        meta_path = directory/'metadata.json'
        meta = json.loads(meta_path.read_text())
        if meta.get('status') != 'complete':
            raise ValueError(f'{directory}: incomplete/failed simulation cannot be fitted')
        if 'landing_preflight' in meta:
            raise ValueError(f'{directory}: landing preflight is not a formal receiver simulation')
        current = simulation_signature(meta)
        if signature is None:
            signature = current
        elif signature != current:
            raise ValueError(f'{directory}: material/geometry/motion differs across lambda candidates')
        rows = csv_rows(directory/'process.csv')
        if len(rows) != meta['recorded_samples']:
            raise ValueError(f'{directory}: CSV sample count disagrees with metadata')
        expected_end = float(meta['hold_s_executed'])
        if abs(float(rows[-1]['time_since_spin_end_s'])-expected_end) > 1e-6:
            raise ValueError(f'{directory}: CSV does not reach the recorded hold duration')
        pairs = [(float(r['time_since_spin_end_s']), float(r['receiver_mass_pct']))
                 for r in rows if float(r['time_since_spin_end_s']) >= 0]
        if len(pairs) < 3:
            raise ValueError(f'{directory}: need at least three post-spin samples')
        t, y = clean_curve(*zip(*pairs))
        simulations.append(dict(lambda_m=float(meta['slip_m']), t=t, y=y,
                                directory=str(directory.resolve()), metadata=meta))
    if len({s['lambda_m'] for s in simulations}) != len(simulations):
        raise ValueError('duplicate lambda candidates')
    return sorted(simulations, key=lambda s: s['lambda_m'])
