#!/usr/bin/env python3
"""Slip probe rule of the manuscript: slip length from the outflow time.

The outflow time T of a curve (collected percent of the fill against time after the cup
stop, pre-stop samples included) runs from the onset of outflow, the last time below
``--onset-pct`` of the fill, to the first time the curve reaches the level L. L is half of
the mean collected fraction of the three trials at the end of the shortest recording; it
is the same mass for the trials and for every simulated slip length, so T compares how
fast the same amount leaves the cup, independent of the material left on the walls.
Counting from the onset also removes the offset between the stop times and between the
angles at which outflow starts in simulation and on the robot.

Tolerance: max(--floor-s, 2 x SD of the trial times). When the mean simulated time at slip
lengths of at most 0.001 m differs from that at slip lengths of at least 0.01 m by no more
than the floor, slip is not resolved and lambda = 0 (no slip). Otherwise the slip range holds
the slip lengths whose time, interpolated linearly in lambda, lies within the tolerance of the
trial mean, and lambda is its linear middle; beyond the domain, the nearest end. This matches
the training domain, lambda uniform on [0, 0.1] m (paper/reproduce-b4b640f). ``--domain log``
restores the Nov rule (log10 interpolation, logarithmic middles) for comparison only. The final collected fractions (last reading of each trial,
end of each simulation) are reported, not fitted: the wall model has no adhesion.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fit_consistent_set import ideal_catcher_curves


def read_full_curve(path, initial_fill_g, tare_g=0.):
    """Every readable sample of one trial, before and after the stop, as percent of the fill."""
    t, y = [], []
    with Path(path).open(newline='') as handle:
        for row in csv.DictReader(handle):
            try:
                mass = float(row['mass_g'])
            except (KeyError, ValueError):
                continue
            t.append(float(row['time_after_stop_s'])); y.append((mass-tare_g)/initial_fill_g*100.)
    t, y = np.asarray(t), np.asarray(y)
    order = np.argsort(t)
    t, y = t[order], y[order]
    # 物理上不可能的读数（OCR 误读，如洗手凝胶 IMG_5817 首帧 350%）：超出 [-5%, 150%] 的去掉
    keep = (y >= -5.) & (y <= 150.)
    t, y = t[keep], y[keep]
    # 孤立误读：与前后两个读数都差 10 pp 以上、而前后两个读数彼此相差不到 10 pp（真实台阶会停在新水平，不受影响）
    if len(y) > 2:
        spike = np.zeros(len(y), bool)
        d_prev, d_next = np.abs(y[1:-1]-y[:-2]), np.abs(y[1:-1]-y[2:])
        spike[1:-1] = (d_prev > 10.) & (d_next > 10.) & (np.abs(y[2:]-y[:-2]) < 10.)
        t, y = t[~spike], y[~spike]
    return t, y


def sustained_onset(t, y, onset_pct=2., confirm_pct=5.):
    """Index of the first sample from which the reading stays at or above ``onset_pct`` until it reaches
    ``confirm_pct`` (or to the end of the record); None if there is none. Display jitter before the stop (e.g.
    hand-sanitizer gel IMG_5818, 0-2.8% while the tare settles) does not start the clock."""
    above = y >= onset_pct
    for i in np.flatnonzero(above):
        reach = np.flatnonzero(y[i:] >= confirm_pct)
        stop = i + reach[0] if len(reach) else len(y) - 1
        if above[i:stop + 1].all():
            return int(i)
    return None


def outflow_time(t, y, level, onset_pct=2.):
    """Time from the onset of outflow to the first crossing of ``level``; NaN if never reached."""
    hit = np.flatnonzero(y >= level)
    if not len(hit):
        return np.nan
    i = hit[0]
    t_level = t[0] if i == 0 else np.interp(level, [y[i-1], y[i]], [t[i-1], t[i]])
    below = np.flatnonzero(y[:i+1] < onset_pct)
    if not len(below):
        return np.nan
    j = below[-1]
    return float(t_level-np.interp(onset_pct, [y[j], y[j+1]], [t[j], t[j+1]]))


def fit_outflow_time(simulations, trials, onset_pct=2., floor_s=.3, k_sigma=2., high_min=.01, low_max=.001, domain='linear'):
    end = min(min(t[-1] for t, _ in trials), min(s['t'][-1] for s in simulations))
    at_end = [float(np.interp(end, t, y)) for t, y in trials]
    level = .5*float(np.mean(at_end))
    t_real = np.array([outflow_time(t, y, level, onset_pct) for t, y in trials])
    tolerance = max(floor_s, k_sigma*float(np.std(t_real, ddof=1)))
    lam = np.array([s['lambda_m'] for s in simulations])
    t_sim = np.array([outflow_time(s['t'], s['y'], level, onset_pct) for s in simulations])
    sim_final = np.array([float(s['y'][-1]) for s in simulations])
    real_final = [float(y[-1]) for _, y in trials]
    response = float(np.nanmean(t_sim[lam <= low_max*(1+1e-9)])-np.nanmean(t_sim[lam >= high_min*(1-1e-9)]))
    order = np.argsort(lam)
    lam, t_sim, sim_final = lam[order], t_sim[order], sim_final[order]
    log = domain == 'log'
    fwd, inv = (np.log10, lambda v: 10**v) if log else ((lambda v: np.asarray(v, float)), (lambda v: v))
    x, ok, target = fwd(lam), np.isfinite(t_sim), float(t_real.mean())
    if abs(response) <= floor_s:
        status, value, rng = 'unresolved', (float(10**((x[0]+x[-1])/2)) if log else 0.0), None
    else:
        dense = np.linspace(x[0], x[-1], 3001)
        inside = dense[np.abs(np.interp(dense, x[ok], t_sim[ok])-target) <= tolerance]
        if len(inside):
            lo, hi = float(inv(inside[0])), float(inv(inside[-1]))
            mid = float(10**np.median(inside)) if log else 0.5*(lo+hi)
            status, value, rng = 'resolved', mid, [lo, hi]
        else:
            status, value, rng = 'beyond_domain', float(lam[ok][np.argmin(np.abs(t_sim[ok]-target))]), None
    return dict(status=status, lambda_m=value, range_m=rng, level_pct=level, recording_end_s=float(end),
                collected_at_end_pct=at_end, outflow_time_trials_s=t_real.tolist(), outflow_time_mean_s=target,
                outflow_time_sd_s=float(np.std(t_real, ddof=1)), tolerance_s=tolerance, response_s=response,
                lambda_grid_m=lam.tolist(), outflow_time_sim_s=[None if not np.isfinite(v) else float(v) for v in t_sim],
                final_collected_trials_pct=real_final, final_collected_sim_pct=sim_final.tolist(),
                final_collected_sim_at_lambda_pct=float(np.interp(fwd(value), x, sim_final)), domain=domain,
                rule=dict(onset_pct=onset_pct, floor_s=floor_s, k_sigma=k_sigma, high_min_m=high_min, low_max_m=low_max))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--simulation-root', type=Path, required=True, help='landing-plane runs (run_landing_preflight.py)')
    parser.add_argument('--real', type=Path, nargs=3, required=True, metavar='CSV')
    parser.add_argument('--initial-fill-g', type=float, nargs='+', required=True, help='one value or one per trial')
    parser.add_argument('--tare-g', type=float, nargs='+', default=[0.])
    parser.add_argument('--onset-pct', type=float, default=2.)
    parser.add_argument('--floor-s', type=float, default=.3, help='time resolution of the balance readings')
    parser.add_argument('--domain', choices=('linear', 'log'), default='linear')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    fills = args.initial_fill_g*3 if len(args.initial_fill_g) == 1 else args.initial_fill_g
    tares = args.tare_g*3 if len(args.tare_g) == 1 else args.tare_g
    simulations = ideal_catcher_curves(args.simulation_root, 2.)
    trials = [read_full_curve(p, f, t) for p, f, t in zip(args.real, fills, tares)]
    report = fit_outflow_time(simulations, trials, args.onset_pct, args.floor_s, domain=args.domain)
    report.update(material=simulations[0]['metadata']['material']['material_name'],
                  simulation_root=str(args.simulation_root.resolve()), real=[str(p.resolve()) for p in args.real],
                  initial_fill_g=fills, tare_g=tares)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(f"{report['material']}: {report['status']} lambda={report['lambda_m']:.3g} range={report['range_m']} "
          f"T={report['outflow_time_mean_s']:.2f}+-{report['tolerance_s']:.2f}s response={report['response_s']:.2f}s")
    return report


if __name__ == '__main__':
    main()
