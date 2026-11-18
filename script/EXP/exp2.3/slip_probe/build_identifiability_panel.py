#!/usr/bin/env python3
"""Sobol panel for the identifiability check of the slip probe (fig. S plan-value B; SI Coarse material information).

For every tested material whose pouring plan measures the slip, 8 scrambled Sobol points (seed 20261019, 5 dimensions,
the first four used) over its registered literature range of (K, rho, tau_y, n), each range clipped to the training
domain, K log-uniform and the others uniform, crossed with 7 slip lengths 10^-4 ... 10^-1 m (half-decade steps).
Reproduces the rows of the 2026-11-01 panel for honey and glucose syrup exactly; mayonnaise uses its 2026-11-05 range.

Usage: python build_identifiability_panel.py --lookup <lookup_decisions.json> --materials Honey "Glucose syrup" ...
           --output outputs/exp2.3/probe_identifiability_grid128/probe_panel.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc

DOMAIN = dict(K=(0.001, 100.), rho=(800., 1600.), tau_y=(0., 200.), n=(0.25, 1.5))
SLIPS = 10 ** np.arange(-4, -0.99, 0.5)


def rows(rng):
    u = qmc.Sobol(5, scramble=True, seed=20261019).random(8)
    lo = {k: max(rng[k][0], DOMAIN[k][0]) for k in DOMAIN}
    hi = {k: min(rng[k][1], DOMAIN[k][1]) for k in DOMAIN}
    K = np.exp(np.log(lo['K']) + u[:, 0] * (np.log(hi['K']) - np.log(lo['K'])))
    cols = [K] + [lo[k] + u[:, j] * (hi[k] - lo[k]) for j, k in ((1, 'rho'), (2, 'tau_y'), (3, 'n'))]
    return np.array([[c[i] for c in cols] + [lam] for i in range(8) for lam in SLIPS])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--lookup', type=Path, required=True, help='registered lookup_decisions json (material, range)')
    ap.add_argument('--materials', nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    ranges = {r['material']: r['range'] for r in json.loads(a.lookup.read_text())}
    params, cohort = [], []
    for m in a.materials:
        p = rows(ranges[m]); params.append(p); cohort += [m] * len(p)
    params = np.concatenate(params).astype(np.float32)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.output, parameters=params, cohort=np.array(cohort), source_row_ids=np.arange(len(params)),
             material_row=np.arange(len(params)), lookup=str(a.lookup), lookup_ranges=json.dumps({m: ranges[m] for m in a.materials}))
    print(f'{len(params)} rows -> {a.output}')


if __name__ == '__main__':
    main()
