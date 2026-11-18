#!/usr/bin/env python3
"""Slip probe rule of the manuscript: consistent lambda set, median lambda.

Each simulated lambda is compared with the three real repeats of one material
on a common post-stop window, as collected fraction (percent of initial fill).
Every repeat receives its own stop-time shift within the stop uncertainty.
A lambda is consistent when the simulation stays within the repeatability of
the repeat mean over the whole window (``--criterion max``, default) or on
average (``--criterion rms``). The median of the consistent set gives lambda.
When every sampled lambda is consistent the probe cannot resolve slip and
lambda falls back to the middle of the domain; an empty set is reported,
never filled in.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from probe_common import write_csv
from receiver_curve_io import load_simulations, read_real_curve
from receiver_features import clean_curve


def simulation_curves(root, pre_stop_s):
    """Validated formal curves, keeping motion-phase samples for negative shifts."""
    simulations = load_simulations(root)
    for sim in simulations:
        with (Path(sim['directory'])/'process.csv').open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        pairs = [(float(r['time_since_spin_end_s']), float(r['receiver_mass_pct']))
                 for r in rows if float(r['time_since_spin_end_s']) >= -pre_stop_s]
        sim['t'], sim['y'] = clean_curve(*zip(*pairs))
        fill = float(rows[0]['fill_mass_g'])
        onset = [float(r['time_since_spin_end_s']) for r in rows
                 if float(r['receiver_mass_g']) > .5]
        sim['onset_s'] = onset[0] if onset else None
        sim['fill_g'] = fill
    return simulations


def ideal_catcher_curves(root, pre_stop_s):
    """Landing-plane runs: material removed below the receiver-rim plane, percent of fill."""
    simulations = []
    for directory in sorted(Path(root).glob('lambda_*/')):
        meta = json.loads((directory/'metadata.json').read_text())
        if meta.get('status') != 'complete' or 'landing_preflight' not in meta:
            raise ValueError(f'{directory}: completed landing-plane run required')
        with (directory/'process.csv').open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        fill = float(rows[0]['fill_mass_g'])
        t = np.array([float(r['time_since_spin_end_s']) for r in rows])
        caught = fill-np.array([float(r['total_mass_g']) for r in rows])
        keep = t >= -pre_stop_s
        curve_t, curve_y = clean_curve(t[keep], caught[keep]/fill*100.)
        onset = t[np.argmax(caught > .5)] if np.any(caught > .5) else None
        simulations.append(dict(lambda_m=float(meta['slip_m']), t=curve_t, y=curve_y, fill_g=fill,
                                onset_s=None if onset is None else float(onset),
                                directory=str(directory.resolve()), metadata=meta))
    if not simulations:
        raise ValueError(f'no lambda_* directories in {root}')
    if len({s['lambda_m'] for s in simulations}) != len(simulations):
        raise ValueError('duplicate lambda candidates')
    return sorted(simulations, key=lambda s: s['lambda_m'])


def real_onset(path, threshold_g=.5):
    """First readable scale value above threshold, relative to the cup stop."""
    with Path(path).open(newline='') as handle:
        for row in csv.DictReader(handle):
            try:
                if float(row['mass_g']) > threshold_g:
                    return float(row['time_after_stop_s'])
            except (KeyError, ValueError):
                continue
    return None


def final_fraction_range(lambdas, finals, real_final, epsilon, fallback, identifiability_pp=2., log_slip=False,
                         high_min=.04, low_max=.01):
    """Paper identifiability check, then lambda where the final fraction meets the measurement.

    The probe distinguishes slip lengths when the simulated response (slip lengths
    of at least ``high_min`` minus at most ``low_max``) exceeds ``identifiability_pp``
    (the 2-pp floor of the repeatability, as in the planning check). Final fractions
    are interpolated between grid points, in log10(lambda) with ``log_slip``; the
    range is every lambda whose interpolated value lies within the repeatability of
    the material, and its middle is taken on the same axis.
    """
    lam, fin = np.asarray(lambdas, float), np.asarray(finals, float)
    response = float(fin[lam >= high_min*(1-1e-9)].mean()-fin[lam <= low_max*(1+1e-9)].mean())
    if abs(response) <= identifiability_pp:
        return dict(status='unresolved_fallback', lambda_m=fallback, range_m=[float(lam[0]), float(lam[-1])],
                    identifiability_response_pp=response)
    axis = np.log10(lam) if log_slip else lam
    back = (lambda v: float(10**v)) if log_slip else float
    dense = np.linspace(axis[0], axis[-1], 2001)
    inside = dense[np.abs(np.interp(dense, axis, fin)-real_final) <= epsilon]
    if not len(inside):
        above = real_final > fin.max()
        edge = lam[np.argmax(fin)] if above else lam[np.argmin(fin)]
        return dict(status='beyond_grid', lambda_m=None, range_m=None, nearest_grid_m=float(edge),
                    real_exceeds_all_simulations=bool(above), identifiability_response_pp=response)
    return dict(status='resolved', lambda_m=back(np.median(inside)), range_m=[back(inside[0]), back(inside[-1])],
                identifiability_response_pp=response)


def fit_consistent_set(simulations, repeats, max_shift=.4, shift_step=.02,
                       repeatability_pp=None, floor_pp=2., k_sigma=2., fallback=.05, criterion='max',
                       global_shift=0., identifiability_pp=2., log_slip=False, high_min=.04, low_max=.01):
    """``global_shift`` is a common simulation lag (s) added to every repeat's shift."""
    if criterion not in ('max', 'rms'):
        raise ValueError("criterion must be 'max' or 'rms'")
    real_start = max(t[0] for t, _ in repeats)
    real_end = min(t[-1] for t, _ in repeats)
    sim_start = max(s['t'][0] for s in simulations)-(global_shift-max_shift)
    sim_end = min(s['t'][-1] for s in simulations)-(global_shift+max_shift)
    window = (max(real_start, sim_start), min(real_end, sim_end))
    if window[1]-window[0] < 2.:
        raise ValueError(f'common window {window} is shorter than 2 s')
    grid = np.linspace(*window, max(201, int((window[1]-window[0])*20)+1))
    real = np.array([PchipInterpolator(t, y, extrapolate=False)(grid) for t, y in repeats])
    mean = real.mean(axis=0)
    sigma = float(np.sqrt(np.mean(real.std(axis=0, ddof=1)**2)))
    if repeatability_pp is None:
        epsilon, source = max(floor_pp, k_sigma*sigma), f'max({floor_pp:g} pp, {k_sigma:g} x pooled repeat SD)'
    else:
        epsilon, source = float(repeatability_pp), 'supplied'
    half = max(1, int(np.ceil(max_shift/shift_step))) if max_shift else 0
    shifts = global_shift+(np.linspace(-max_shift, max_shift, 2*half+1) if max_shift else np.array([0.]))
    candidates = []
    for sim in simulations:
        f = PchipInterpolator(sim['t'], sim['y'], extrapolate=False)
        per_repeat, aligned = [], []
        for i, y in enumerate(real):
            rms = np.array([np.sqrt(np.mean((f(grid+d)-y)**2)) for d in shifts])
            j = int(np.argmin(rms))
            aligned.append(f(grid+shifts[j])-y)
            per_repeat.append(dict(repeat=i+1, rms_pp=float(rms[j]), delta_t_s=float(shifts[j]),
                                   shift_at_bound=bool(max_shift and abs(abs(shifts[j]-global_shift)-max_shift) < 1e-9),
                                   rms_no_shift_pp=float(np.sqrt(np.mean((f(grid+global_shift)-y)**2)))))
        # Deviation of the simulation from the repeat mean; averaging the aligned
        # residuals keeps single-repeat noise out of the comparison.
        error, error0 = np.mean(aligned, axis=0), f(grid+global_shift)-mean
        deviation = dict(max=float(np.max(np.abs(error))), rms=float(np.sqrt(np.mean(error**2))))
        unshifted = dict(max=float(np.max(np.abs(error0))), rms=float(np.sqrt(np.mean(error0**2))))
        candidates.append(dict(lambda_m=sim['lambda_m'], deviation_pp=deviation[criterion],
                               deviation_max_pp=deviation['max'], deviation_rms_pp=deviation['rms'],
                               deviation_no_shift_pp=unshifted[criterion],
                               consistent=deviation[criterion] <= epsilon,
                               consistent_rms=deviation['rms'] <= epsilon,
                               consistent_no_shift=unshifted[criterion] <= epsilon,
                               worst_time_s=float(grid[np.argmax(np.abs(error))]),
                               sim_at_window_end_pct=float(f(grid[-1]+global_shift)), sim_onset_s=sim['onset_s'],
                               repeats=per_repeat))
    grid_lambdas = [c['lambda_m'] for c in candidates]
    def decide(key):
        chosen = [c['lambda_m'] for c in candidates if c[key]]
        if not chosen:
            return dict(status='no_consistent_lambda', lambda_m=None, consistent_set_m=[])
        if len(chosen) == len(candidates):
            return dict(status='unresolved_fallback', lambda_m=fallback, consistent_set_m=chosen)
        ids = [grid_lambdas.index(v) for v in chosen]
        return dict(status='resolved', lambda_m=float(np.median(chosen)), consistent_set_m=chosen,
                    contiguous=ids == list(range(ids[0], ids[-1]+1)),
                    touches_grid_edge=bool(ids[0] == 0 or ids[-1] == len(candidates)-1))
    nearest = min(candidates, key=lambda c: c['deviation_pp'])
    curves = np.array([PchipInterpolator(s['t'], s['y'], extrapolate=False)(grid) for s in simulations])
    spread = float(max(np.sqrt(np.mean((a-b)**2)) for a in curves for b in curves))
    final = final_fraction_range(grid_lambdas, [c['sim_at_window_end_pct'] for c in candidates],
                                 float(mean[-1]), epsilon, fallback, identifiability_pp, log_slip, high_min, low_max)
    # Manuscript rule (Methods, Slip probe): identifiability on the final collected
    # fraction, then the middle of the interpolated slip range; beyond the whole
    # domain, its nearest end. The over-time comparisons below are diagnostics.
    if final['status'] == 'beyond_grid':
        paper = dict(status='beyond_grid', lambda_m=final['nearest_grid_m'], range_m=None)
    else:
        paper = dict(status=final['status'], lambda_m=final['lambda_m'], range_m=final['range_m'])
    return dict(
        decision_paper=paper,
        decision=decide('consistent'), decision_rms=decide('consistent_rms'),
        decision_no_shift=decide('consistent_no_shift'), decision_final_fraction=final, criterion=criterion,
        nearest_lambda_m=nearest['lambda_m'], nearest_deviation_pp=nearest['deviation_pp'],
        repeatability_pp=epsilon, repeatability_source=source, pooled_repeat_sd_pp=sigma,
        comparison_window_s=list(window), global_shift_s=global_shift,
        delta_t_bounds_s=[global_shift-max_shift, global_shift+max_shift],
        delta_convention='positive delta evaluates simulation at real time + delta',
        max_pairwise_sim_rms_pp=spread, probe_resolves=spread > epsilon,
        real_mean_at_window_end_pct=float(mean[-1]), real_at_window_end_pct_by_repeat=real[:, -1].tolist(),
        candidates=candidates,
        rule='each repeat aligned by its best stop-time shift; deviation = max (or RMS) over the window of '
             'mean_r(sim(t+delta_r)-real_r(t)); consistent: deviation <= repeatability; '
             'lambda = median of consistent set; all consistent -> fallback; none -> unreported'), grid, real


def plot(out, material, simulations, repeats, report, grid, real):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ramp = ['#86b6ef', '#6da7ec', '#3987e5', '#256abf', '#1c5cab', '#104281', '#0d366b']
    ink, muted, band = '#0b0b0b', '#52514e', '#e4e3df'
    plt.rcParams.update({'axes.edgecolor': muted, 'axes.labelcolor': ink, 'xtick.color': muted,
                         'ytick.color': muted, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, (ax, prof) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.7, 1]))
    eps, mean = report['repeatability_pp'], real.mean(axis=0)
    ax.fill_between(grid, mean-eps, mean+eps, color=band, lw=0, label=f'real mean ± {eps:.1f} pp')
    end = report['comparison_window_s'][1]
    for i, (sim, c) in enumerate(zip(simulations, report['candidates'])):
        color = ramp[min(i, len(ramp)-1)]
        keep = sim['t'] <= end+.5
        ax.plot(sim['t'][keep], sim['y'][keep], color=color, lw=2 if c['consistent'] else 1.2,
                ls='-' if c['consistent'] else (0, (4, 2)), label=f"λ={sim['lambda_m']:g} m")
        ax.annotate(f"{sim['lambda_m']:g}", (sim['t'][keep][-1], sim['y'][keep][-1]), xytext=(4, 0),
                    textcoords='offset points', va='center', fontsize=7, color=muted)
    for i, (t, y) in enumerate(repeats):
        ax.plot(t[t <= end], y[t <= end], 'o', ms=2.5, color=ink, alpha=.55, label='real repeats' if i == 0 else None)
    ax.axvspan(*report['comparison_window_s'], color=band, alpha=.25, lw=0)
    ax.set(xlabel='time after cup stop (s)', ylabel='collected (% of initial fill)',
           title=f'{material}: simulated λ curves vs real repeats', xlim=(-1, end+.08*end+1))
    ax.grid(alpha=.25, lw=.6)
    ax.legend(fontsize=7, ncol=2, frameon=False, loc='lower right')
    lam = [c['lambda_m'] for c in report['candidates']]
    dev = [c['deviation_pp'] for c in report['candidates']]
    prof.plot(lam, dev, color='#256abf', lw=2)
    for c in report['candidates']:
        prof.plot(c['lambda_m'], c['deviation_pp'], 'o', ms=8, color='#256abf',
                  mfc='#256abf' if c['consistent'] else '#fcfcfb', mew=2)
    prof.axhline(eps, color=muted, ls=':', lw=1.2)
    prof.annotate(f'repeatability {eps:.1f} pp', (lam[-1], eps), xytext=(0, 4), textcoords='offset points',
                  ha='right', fontsize=8, color=muted)
    decision = report['decision_paper']
    if decision['lambda_m'] is not None:
        prof.axvline(decision['lambda_m'], color=ink, lw=1, ls='--')
    titles = dict(resolved='λ = {:.3g} m (middle of the slip range)', unresolved_fallback='unresolved → λ = {:g} m',
                  beyond_grid='beyond the domain → λ = {:g} m')
    title = titles[decision['status']].format(decision['lambda_m'])
    prof.set(xlabel='slip length λ (m)', ylabel=f"{report['criterion'].upper()} deviation from repeat mean (pp)",
             title=title, ylim=(0, None))
    if report.get('log_slip'):
        prof.set_xscale('log')
    prof.grid(alpha=.25, lw=.6)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulation-root', type=Path, required=True)
    parser.add_argument('--real', type=Path, nargs=3, required=True, metavar='CSV')
    fill = parser.add_mutually_exclusive_group(required=True)
    fill.add_argument('--initial-fill-g', type=float, nargs='+', help='one value or one per repeat')
    fill.add_argument('--fill-volume-ml', type=float,
                      help='estimate fill as volume x simulated (measured) density when no weighing exists')
    parser.add_argument('--tare-g', type=float, nargs='+', default=[0.])
    parser.add_argument('--max-shift', type=float, default=.4, help='stop-time uncertainty (s)')
    parser.add_argument('--shift-step', type=float, default=.02)
    parser.add_argument('--repeatability-pp', type=float, help='pilot repeatability; default estimated from repeats')
    parser.add_argument('--repeatability-floor-pp', type=float, default=2.)
    parser.add_argument('--repeatability-k', type=float, default=2.)
    parser.add_argument('--fallback-lambda', type=float, help='unresolved slip (default 0.05 m, or the logarithmic middle with --log-slip)')
    parser.add_argument('--criterion', choices=['max', 'rms'], default='max',
                        help='max: within repeatability at every time; rms: on average over the window')
    parser.add_argument('--log-slip', action='store_true',
                        help='logarithmic slip axis: interpolation and range middle in log10(lambda); defaults '
                             'high-min 0.01, low-max 0.001 and the fallback at the logarithmic middle of the grid')
    parser.add_argument('--high-min', type=float, help='identifiability: high-slip group (default 0.04, or 0.01 with --log-slip)')
    parser.add_argument('--low-max', type=float, help='identifiability: low-slip group (default 0.01, or 0.001 with --log-slip)')
    parser.add_argument('--identifiability-pp', type=float, default=2.,
                        help='simulated high-minus-low slip response below which the probe cannot resolve slip')
    parser.add_argument('--global-shift', type=float, default=0.,
                        help='common simulation lag (s), e.g. calibrated on a slip-insensitive reference liquid')
    parser.add_argument('--pre-stop-s', type=float, default=2.)
    parser.add_argument('--ideal-catcher', action='store_true',
                        help='simulation root holds landing-plane runs (run_landing_preflight.py), not receiver runs')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if len({p.resolve() for p in args.real}) != 3:
        parser.error('provide three distinct repeat CSVs')
    if args.ideal_catcher:
        simulations = ideal_catcher_curves(args.simulation_root, args.pre_stop_s)
    else:
        simulations = simulation_curves(args.simulation_root, args.pre_stop_s)
    material = simulations[0]['metadata']['material']
    if args.fill_volume_ml is not None:
        fills = [args.fill_volume_ml*material['rho']/1000.]*3
        fill_source = f"estimated: {args.fill_volume_ml:g} mL x rho {material['rho']:.6g} kg/m^3 (no weighed fill)"
    else:
        if len(args.initial_fill_g) not in (1, 3):
            parser.error('--initial-fill-g takes one value or three repeat values')
        fills = args.initial_fill_g*3 if len(args.initial_fill_g) == 1 else args.initial_fill_g
        fill_source = 'weighed initial fill supplied'
    if len(args.tare_g) not in (1, 3):
        parser.error('--tare-g takes one value or three repeat values')
    tares = args.tare_g*3 if len(args.tare_g) == 1 else args.tare_g
    loaded = [read_real_curve(p, f, t) for p, f, t in zip(args.real, fills, tares)]
    repeats = [item[0] for item in loaded]
    grid_lambdas = [s['lambda_m'] for s in simulations]
    if args.log_slip and min(grid_lambdas) <= 0:
        parser.error('--log-slip needs positive slip lengths')
    high_min = args.high_min if args.high_min is not None else (.01 if args.log_slip else .04)
    low_max = args.low_max if args.low_max is not None else (.001 if args.log_slip else .01)
    fallback = args.fallback_lambda if args.fallback_lambda is not None else (
        float(np.sqrt(min(grid_lambdas)*max(grid_lambdas))) if args.log_slip else .05)
    report, grid, real = fit_consistent_set(simulations, repeats, args.max_shift, args.shift_step,
                                            args.repeatability_pp, args.repeatability_floor_pp,
                                            args.repeatability_k, fallback, args.criterion,
                                            args.global_shift, args.identifiability_pp, args.log_slip, high_min, low_max)
    report.update(log_slip=args.log_slip, identifiability_groups_m=dict(high_min=high_min, low_max=low_max),
                  fallback_lambda_m=fallback)
    report.update(material=material, initial_fill_g=fills, fill_source=fill_source,
                  simulated_fill_g=simulations[0]['fill_g'], tare_g=tares,
                  real_onset_s=[real_onset(p) for p in args.real], real_inputs=[item[1] for item in loaded],
                  simulation_root=str(args.simulation_root.resolve()),
                  lambda_grid_m=[s['lambda_m'] for s in simulations],
                  limitations=['Geometric receiver inventory, not instantaneous scale load (impact, filtering).',
                               'Discrete lambda grid; the median is a grid statistic, not a continuous estimate.'])
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    write_csv(out.parent/'consistent_set_scores.csv',
              [dict(lambda_m=c['lambda_m'], deviation_max_pp=c['deviation_max_pp'],
                    deviation_rms_pp=c['deviation_rms_pp'], consistent=c['consistent'],
                    consistent_rms=c['consistent_rms'], worst_time_s=c['worst_time_s'],
                    deviation_no_shift_pp=c['deviation_no_shift_pp'], sim_onset_s=c['sim_onset_s'],
                    **{f'delta_t_repeat{r["repeat"]}_s': r['delta_t_s'] for r in c['repeats']})
               for c in report['candidates']])
    plot(out.parent/'consistent_set_fit.png', material['material_name'], simulations, repeats, report, grid, real)
    d, paper = report['decision'], report['decision_paper']
    print(f"{material['material_name']}: manuscript rule {paper['status']} lambda={paper['lambda_m']} "
          f"range={paper['range_m']} repeatability={report['repeatability_pp']:.2f}pp; "
          f"over-time {report['criterion']}: {d['status']} set={d['consistent_set_m']}")
    return report


if __name__ == '__main__':
    main()
