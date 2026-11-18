#!/usr/bin/env python3
"""滑移探针：整条接液曲线的似然标定（与 fit_outflow_time.py 的出流时间规则对照）。

对每条曲线（真机三次、仿真各 λ），以出流起点（接液比例首次越过 --onset-pct 前的最后时刻）为零点，
取接液比例 q_k（--q-min 到 --q-frac × 真机三次末端比例的最小值，共 --levels 个）的到达时间 t_k。
上限低于真机末端，是因为壁面模型没有粘附，仿真不会留下杯壁残留。

似然：z_k = (t_k^sim(λ) − mean_k^real) / sqrt(SE_k^2 + δ^2)，SE_k 为三次试验的标准误，δ 为读数时间分辨率；
各水平来自同样的三条曲线、高度相关，所以 log L(λ) = −½ · mean_k z_k²，即按一个有效观测计（偏保守）。
仿真在保持时间内未达到某一水平时，用仿真结束时刻代替（右删失，近似）。
先验：λ 在 [0, 0.1] m 上均匀（与训练域相同）。λ 在稠密网格上，仿真 t_k 在候选 λ 之间线性插值。

输出：后验中位数、95% 区间、MAP，最小 rms z（>2 表示在任何 λ 下都拟合不上，提示模型偏差），
以及区间是否覆盖大部分定义域（不可辨识）。
"""
import argparse
import json
from pathlib import Path

import numpy as np

from fit_consistent_set import ideal_catcher_curves
from fit_outflow_time import read_full_curve, sustained_onset


def level_times(t, y, levels, onset_pct):
    """Time from the outflow onset to the first crossing of each level; NaN where not reached."""
    out = np.full(len(levels), np.nan)
    i0 = sustained_onset(t, y, onset_pct)
    if i0 is None:
        return out, np.nan
    t0 = t[0] if i0 == 0 else float(np.interp(onset_pct, [y[i0-1], y[i0]], [t[i0-1], t[i0]]))
    for k, q in enumerate(levels):
        hit = np.flatnonzero(y[i0:] >= q) + i0
        if len(hit):
            i = hit[0]
            out[k] = (t[0] if i == 0 else float(np.interp(q, [y[i-1], y[i]], [t[i-1], t[i]]))) - t0
    return out, t0


def calibrate(simulations, trials, onset_pct=2., q_min=5., q_frac=.75, n_levels=15, delta_s=.3,
              lam_max=.1, n_dense=4001, q_max_abs=None):
    end = min(min(t[-1] for t, _ in trials), min(s['t'][-1] for s in simulations))
    real_end = [float(np.interp(end, t, y)) for t, y in trials]
    q_max = q_frac*min(real_end) if q_max_abs is None else min(q_max_abs, q_frac*min(real_end))
    levels = np.linspace(q_min, q_max, n_levels)
    real = np.array([level_times(t, y, levels, onset_pct)[0] for t, y in trials])
    mean, sd = np.nanmean(real, 0), np.nanstd(real, 0, ddof=1)
    sigma = np.sqrt(sd**2/real.shape[0] + delta_s**2)
    lam = np.array([s['lambda_m'] for s in simulations])
    sim = []
    for s in simulations:
        tk, t0 = level_times(s['t'], s['y'], levels, onset_pct)
        censor = (s['t'][-1] - t0) if np.isfinite(t0) else s['t'][-1]
        sim.append(np.where(np.isfinite(tk), tk, censor))
    sim = np.array(sim)
    dense = np.linspace(0., lam_max, n_dense)
    pred = np.stack([np.interp(dense, lam, sim[:, k]) for k in range(n_levels)], 1)
    z2 = ((pred-mean)/sigma)**2
    loglik = -.5*z2.mean(1)
    post = np.exp(loglik-loglik.max()); post /= post.sum()
    cdf = np.cumsum(post)
    q = lambda p: float(dense[np.searchsorted(cdf, p)])
    lo, med, hi = q(.025), q(.5), q(.975)
    rms_z_min = float(np.sqrt(z2.mean(1).min()))
    status = ('model_discrepancy' if rms_z_min > 2 else
              'unidentified' if hi-lo > .8*lam_max else 'identified')
    return dict(status=status, lambda_median_m=med, lambda_ci95_m=[lo, hi], lambda_map_m=float(dense[np.argmax(post)]),
                rms_z_min=rms_z_min, levels_pct=levels.tolist(), real_level_times_mean_s=mean.tolist(),
                real_level_times_sd_s=sd.tolist(), sim_lambda_grid_m=lam.tolist(), sim_level_times_s=sim.tolist(),
                settings=dict(onset_pct=onset_pct, q_min=q_min, q_frac=q_frac, q_max_abs=q_max_abs, n_levels=n_levels, delta_s=delta_s,
                              prior='uniform [0, 0.1] m', effective_observations=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--simulation-root', type=Path, required=True)
    ap.add_argument('--real', type=Path, nargs=3, required=True)
    ap.add_argument('--initial-fill-g', type=float, nargs='+', required=True)
    ap.add_argument('--tare-g', type=float, nargs='+', default=[0.])
    ap.add_argument('--delta-s', type=float, default=.3)
    ap.add_argument('--q-max', type=float, default=None, help='upper collected level in percent (early-outflow fit)')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    fills = a.initial_fill_g*3 if len(a.initial_fill_g) == 1 else a.initial_fill_g
    tares = a.tare_g*3 if len(a.tare_g) == 1 else a.tare_g
    sims = ideal_catcher_curves(a.simulation_root, 2.)
    trials = [read_full_curve(p, f, t) for p, f, t in zip(a.real, fills, tares)]
    r = calibrate(sims, trials, delta_s=a.delta_s, q_max_abs=a.q_max)
    r.update(material=sims[0]['metadata']['material']['material_name'], simulation_root=str(a.simulation_root.resolve()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(r, indent=2, ensure_ascii=False)+'\n')
    print(f"{r['material']}: {r['status']} median={r['lambda_median_m']:.4g} CI95={[round(v, 4) for v in r['lambda_ci95_m']]} "
          f"MAP={r['lambda_map_m']:.4g} rms_z_min={r['rms_z_min']:.2f}")
    return r


if __name__ == '__main__':
    main()
