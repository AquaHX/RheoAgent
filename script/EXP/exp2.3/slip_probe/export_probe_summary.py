#!/usr/bin/env python3
"""汇总探针 λ 标定（默认 grid128）：λ 点值与 95% 区间、对齐后的接液曲线、出流时间诊断与地图敏感性。

规则（2026-11-11）：主方法为整条曲线似然（fit_likelihood/）。区间覆盖大部分定义域（unidentified）时
λ = 0（无滑移），区间记为 [0, 0.1]；否则 λ 取后验中位数、区间取 95% 后验区间。只用出流前段的结果
（fit_likelihood_early/）作为敏感性对照一并导出。地图敏感性来自 map_label_vs_lambda.py 的输出。

用法：python export_probe_summary.py [--grid 128]
输出：outputs/exp2.3/slip_probe_grid{N}/slip_probe_summary.json，并打印 calibrated_params 用的 λ。
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fit_consistent_set import ideal_catcher_curves  # noqa: E402
from fit_curve_likelihood import level_times  # noqa: E402,F401
from fit_outflow_time import read_full_curve, sustained_onset  # noqa: E402
from run_probe_grid64 import MATERIALS, PAPER_EXCLUDED, REAL, ROOT  # noqa: E402

OUT = None

ONSET = 2.


def aligned(t, y, horizon=40., step=.1):
    """Collected percent against time since the onset of outflow (sustained crossing of 2%), on a fixed grid."""
    i = sustained_onset(t, y, ONSET)
    if i is None:
        return None
    t0 = t[0] if i == 0 else float(np.interp(ONSET, [y[i-1], y[i]], [t[i-1], t[i]]))
    grid = np.arange(0., horizon+1e-9, step)
    keep = grid <= t[-1]-t0
    return dict(t=grid[keep].round(3).tolist(), y=np.interp(grid[keep]+t0, t, y).round(2).tolist())


def round2(v):
    return float(f'{v:.2g}') if v else 0.0


def main():
    global OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', type=int, default=128, choices=(64, 96, 128))
    OUT = ROOT / f'outputs/exp2.3/slip_probe_grid{ap.parse_args().grid}'
    mapsens = json.loads((OUT/'map_label_vs_lambda.json').read_text())
    summary = {}
    for key, (_, _, _, videos, fill, tares) in MATERIALS.items():
        if key in PAPER_EXCLUDED:
            continue
        grid = int(str(OUT.name).rsplit('grid', 1)[1])
        src = OUT
        # 番茄酱、洗手凝胶、蛋黄酱的仿真限制液体体积比 J ∈ [0.5, 2]（否则 1/128 m 上数值发散）
        j_bounds = json.loads((src/key/'metadata.json').read_text()).get('mpm_liquid_j_bounds')
        full = json.loads((src/'fit_likelihood'/f'{key}.json').read_text())
        early = json.loads((src/'fit_likelihood_early'/f'{key}.json').read_text())
        rule = json.loads((src/'fit'/f'{key}.json').read_text())
        ci = full['lambda_ci95_m']
        if full['status'] == 'unidentified' or ci[1] - ci[0] > .08:   # 区间覆盖大部分定义域：不可辨识（含形状不符者）
            lam, lo, hi = 0.0, 0.0, .1
        else:
            lam, (lo, hi) = full['lambda_median_m'], full['lambda_ci95_m']
        sims = ideal_catcher_curves(src/key, 2.)
        trials = [read_full_curve(REAL/key/v/'readouts.csv', fill, tr) for v, tr in zip(videos, tares)]
        lam_grid = np.array([s['lambda_m'] for s in sims])
        sim_at = min(sims, key=lambda s: abs(s['lambda_m']-lam))
        flips = {task: mapsens[task][key]['flips_m'] for task in mapsens}
        stable = {task: not any(lo <= f <= hi for f in fl) for task, fl in flips.items()}
        summary[key] = dict(
            grid=grid, liquid_j_bounds=j_bounds, status=full['status'], lambda_m=round2(lam), interval_m=[round2(lo), round2(hi)],
            rms_z_min=full['rms_z_min'], lambda_grid_m=lam_grid.tolist(),
            early_fit=dict(status=early['status'], median_m=early['lambda_median_m'], ci95_m=early['lambda_ci95_m']),
            outflow_time_rule=dict(status=rule['status'], lambda_m=rule['lambda_m'], range_m=rule['range_m'],
                                   level_pct=rule['level_pct'], trials_mean_s=rule['outflow_time_mean_s'],
                                   trials_sd_s=rule['outflow_time_sd_s'], response_s=rule['response_s']),
            final_collected_trials_pct=[float(y[-1]) for _, y in trials],
            final_collected_sim_at_lambda_pct=float(sim_at['y'][-1]), sim_lambda_shown_m=sim_at['lambda_m'],
            map_label_flips_m=flips, map_label_constant_over_interval=stable,
            curves=dict(trials=[aligned(t, y) for t, y in trials],
                        simulations={f"{s['lambda_m']:.6g}": aligned(s['t'], s['y']) for s in sims}))
    (OUT/'slip_probe_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False)+'\n')
    for k, v in summary.items():
        print(f"{k:20s} {v['status']:17s} lambda={v['lambda_m']:<7g} interval={v['interval_m']} stable={v['map_label_constant_over_interval']}")


if __name__ == '__main__':
    main()
