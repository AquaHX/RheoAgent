#!/usr/bin/env python3
"""仿真 m*：论文的 11 种实测材料 × 两任务 × 两策略，论文模型与正式采集器（todo C1、C2）。

m* = (K, ρ, τ_y, n, λ)，取自 rheo.calibrated_params（流变、称重、探针 λ）。每种材料重复 --replicates 次，
只反映数值噪声（GPU 归约非确定性），报告均值 ± SD。
- Pouring：exp9.18 seed 42，script/EXP/exp2.1/interaction_process/collect_dynamic_pouring.py（2.3 地图的协议，350 mL，grid64）。
- Transport：exp10.19-cg8 seed 43，script/EXP/exp2.3/maps_transport/run_transport_panel.py（route-10，1.0 m 五段）。
质量：Pouring 为接液比例；Transport 为第五个目标到达后 2 s 均值（论文主质量）。

用法（仓库根目录）：
    python script/EXP/exp2.3/real_mstar/run_mstar_sims.py [--replicates 16] [--tasks pouring transport] [--tag NAME]
输出：outputs/exp2.3/real_mstar/<tag>/{panel.npz, pouring/, transport/, summary.json}
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / 'source'))
from rheo.calibrated_params import MEASURED_MATERIALS, CALIBRATION_ID  # noqa: E402

KEYS = {'WATER': 'water', 'GLYCEROL_WATER_85': 'glycerol_water_85', 'HONEY': 'honey', 'GLUCOSE_SYRUP': 'glucose_syrup',
        'XANTHAN_0P1': 'xanthan_0p1', 'XANTHAN_0P5': 'xanthan_0p5', 'CARBOPOL_0P1': 'carbopol_0p1',
        'HAND_SANITIZER_GEL': 'hand_sanitizer_gel', 'KETCHUP': 'ketchup',
        'MAYONNAISE': 'mayonnaise', 'WHEAT_STARCH_35': 'wheat_starch_35'}
EXCLUDED = ()
KEYS = {s: k for s, k in KEYS.items() if s not in EXCLUDED}
POUR_MANIFEST = ROOT / 'outputs/exp2.1/pouring_unified1792_5seed/model_seed42.json'


def build_panel(out, replicates, slip=None):
    rows, names = [], []
    for sym, key in KEYS.items():
        m = MEASURED_MATERIALS[sym]
        for _ in range(replicates):
            rows.append([m['K'], m['rho'], m['tau_y'], m['n'], m['slip_length'] if slip is None else slip]); names.append(key)
    n = len(rows)
    path = out / 'panel.npz'
    np.savez(path, parameters=np.asarray(rows, np.float32),
             parameter_names=np.array(['mu', 'rho', 'yield_stress', 'flow_index', 'slip_length']),
             source_row_ids=np.arange(n), source_group_ids=np.arange(n), source_row_in_group=np.zeros(n, int),
             cohort=np.array(['real_mstar']*n), material=np.array(names))
    return path, names


def run_pouring(panel, out, num_envs):
    cmd = [sys.executable, '-u', str(ROOT/'script/EXP/exp2.1/interaction_process/collect_dynamic_pouring.py'),
           '--scheduler', 'dynamic', '--panel', str(panel), '--model-manifest', str(POUR_MANIFEST),
           '--output-dir', str(out/'pouring'), '--num-envs', str(num_envs), '--seed', '42', '--no-scenes',
           '--snapshot-stride', '1000', '--particle-stride', '10']
    with open(out/'pouring.log', 'w') as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    q = {}
    for model in ('oracle', 'blind_all'):
        with open(out/'pouring'/model/'episodes.csv') as f:
            rows = sorted(csv.DictReader(f), key=lambda r: int(r['row']))
        q[model] = np.array([float(r['quality_pct']) for r in rows])
    return q


def run_transport(panel, out, num_envs):
    cmd = [sys.executable, '-u', str(ROOT/'script/EXP/exp2.3/maps_transport/run_transport_panel.py'),
           str(panel), str(out/'transport'), '42', str(num_envs)]
    with open(out/'transport.log', 'w') as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    q = {}
    for model in ('oracle', 'blind_all'):
        d = np.load(out/'transport'/'evaluation'/f'{model}_results.npz', allow_pickle=True)
        q[model] = 100.*np.asarray(d['waypoint_collection_mean'], float)[:, -1]
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--replicates', type=int, default=16)
    ap.add_argument('--tasks', nargs='+', default=['pouring', 'transport'], choices=['pouring', 'transport'])
    ap.add_argument('--tag', default='lambda_' + CALIBRATION_ID)
    ap.add_argument('--num-envs', type=int, default=192)
    ap.add_argument('--slip', type=float, default=None, help='override λ (m) for every material, e.g. to bracket an unresolved slip')
    ap.add_argument('--only', nargs='+', choices=list(KEYS.values()), help='subset of materials (default: all 10)')
    a = ap.parse_args()
    out = ROOT/'outputs/exp2.3/real_mstar'/a.tag
    out.mkdir(parents=True, exist_ok=True)
    if a.only:
        for s_ in [s_ for s_, k in KEYS.items() if k not in a.only]:
            del KEYS[s_]
    panel, names = build_panel(out, a.replicates, a.slip)
    names = np.array(names)
    summary = dict(calibration_id=CALIBRATION_ID, replicates=a.replicates, slip_override_m=a.slip,
                   m_star={KEYS[s]: {k: MEASURED_MATERIALS[s][k] for k in ('K', 'rho', 'tau_y', 'n', 'slip_length')}
                           for s in KEYS}, tasks={})
    runners = dict(pouring=run_pouring, transport=run_transport)
    for task in a.tasks:
        q = runners[task](panel, out, a.num_envs)
        res = {}
        for key in dict.fromkeys(names):
            sel = names == key
            full, agn = q['oracle'][sel], q['blind_all'][sel]
            res[key] = dict(full_mean=float(full.mean()), full_sd=float(full.std(ddof=1)),
                            agnostic_mean=float(agn.mean()), agnostic_sd=float(agn.std(ddof=1)),
                            cost_pp=float(full.mean()-agn.mean()))
        summary['tasks'][task] = res
        (out/'summary.json').write_text(json.dumps(summary, indent=1)+'\n')
    for task, res in summary['tasks'].items():
        for key, r in res.items():
            print(f"{task:9s} {key:20s} full {r['full_mean']:6.1f}±{r['full_sd']:.1f}  agnostic {r['agnostic_mean']:6.1f}±{r['agnostic_sd']:.1f}  cost {r['cost_pp']:5.1f} pp")


if __name__ == '__main__':
    main()
