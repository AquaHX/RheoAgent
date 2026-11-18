#!/usr/bin/env python3
"""paper 分支的滑移探针重标定：12 种材料，grid64，220 mL 装料，λ 均匀定义域。

对每种材料：在 12 个候选 λ 上跑恒速旋转探针（run_receiver_mass_probe.py），再用出流时间规则
（fit_outflow_time.py --domain linear）对三次真机读数拟合 λ。分辨不出的材料取 λ = 0。
转动时长、保持时间、真机读数与装料质量与 2026-11-10 那批相同（真机数据不变，只换仿真器）。

用法（仓库根目录）：
    python script/EXP/exp2.3/slip_probe/run_probe_grid64.py [--grid 64|96|128] [--only honey water ...] [--skip-existing]
输出：outputs/exp2.3/slip_probe_grid<N>/<material>/（仿真）、fit/<material>.json、slip_lengths_grid<N>.csv。
grid64 的 220 mL 装料只有 461 个粒子，剩余液体在某一倾角整块倒出（与 λ 无关），所以 λ 在 grid96/128 上标定，
grid64 作为对照（2026-11-11）。初始装料：outputs/exp2.3/slip_probe_grid<N>/pour_initial_220ml_<N>.npz。
"""
import os
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = ROOT / 'outputs/exp2.3/slip_probe_grid64'   # 由 --grid 改写
REAL = Path(os.environ.get('RHEO_DATA', 'data')) / '01_materials/slip_probe_robot'
GRID = 64
J_BOUNDS = None   # --j-bounds：液体体积比 J 的限制（屈服应力材料在 1/128 m 上的 NaN）
SLIPS = [0., 1e-4, 10**-3.5, 1e-3, 10**-2.5, .005, .01, .02, 10**-1.5, .04, .07, .1]

# key: (--material, 转动时长 s, 保持 s, 真机录像, 装料质量 g（220 mL × 实测密度）, 各次去皮 g)
MATERIALS = {
    'water': ('water', 7.85, 25., ['IMG_4595', 'IMG_4596', 'IMG_4597'], 219.56, [0, 0, 0]),
    'glycerol_water_85': ('glycerol-water-85wt', 7.85, 25., ['IMG_5697', 'IMG_5698', 'IMG_5699'], 262.8266666666667, [0, 0, 0]),
    'honey': ('honey', 7.85, 65., ['IMG_5690', 'IMG_5691', 'IMG_5692'], 329.48674, [0, 0, 0]),
    'glucose_syrup': ('glucose-syrup', 7.85, 65., ['IMG_5693', 'IMG_5694', 'IMG_5695'], 312.5173333333334, [0, 0, 0]),
    'xanthan_0p1': ('xanthan-0.1wt', 7.85, 25., ['IMG_5882', 'IMG_5883', 'IMG_5884'], 214.536652, [0, 0, 0]),
    'xanthan_0p5': ('xanthan-0.5wt', 7.85, 25., ['IMG_5885', 'IMG_5886', 'IMG_5887'], 214.536652, [0, 0, 0]),
    'carbopol_0p1': ('carbopol-0.1wt', 7.85, 50., ['IMG_5812', 'IMG_5813', 'IMG_5814'], 219.4011111111111, [0, 0, 0]),
    'hand_sanitizer_gel': ('hand-sanitizer-gel', 9.6, 50., ['IMG_5817', 'IMG_5818', 'IMG_5819'], 213.19571428571427, [0, 13.5, 0]),
    'ketchup': ('ketchup', 8.5, 40., ['IMG_4606', 'IMG_4607', 'IMG_4608'], 244.39555555555557, [0, 0, 0]),
    'mayonnaise': ('mayonnaise', 8.5, 85., ['IMG_4615', 'IMG_4616', 'IMG_4617'], 186.89452210127, [0, 0, 0]),
    'wheat_starch_35': ('wheat-starch-35wt', 7.85, 25., ['IMG_5912', 'IMG_5913', 'IMG_5914'], 243.07536, [0, 0, 0]),
}
PAPER_EXCLUDED = ()


def simulate(key, dt_safety='0.5', slips=None, out=None, seed='42', tag=''):
    material, duration, hold, *_ = MATERIALS[key]
    slips = SLIPS if slips is None else slips
    out = OUT / key if out is None else out
    if out.exists():
        shutil.rmtree(out)   # 不完整的上一次运行
    cmd = [sys.executable, '-u', str(HERE / 'run_receiver_mass_probe.py'), '--material', material,
           '--parameter-note', 'rheo.calibrated_params hb_rheometry_20261110; paper/reproduce-b4b640f grid64 220 mL',
           '--output-dir', str(out), '--slip', *map(repr, slips), '--seed', seed, '--omega', '0.2', '--duration', str(duration),
           '--hold-s', str(hold), '--agent-pos', '0.5', '0.35', '0.5', '--landing-plane-y', '0.176263809',
           '--mpm-dt-safety-factor', dt_safety, '--particle-file', str(OUT / f'pour_initial_220ml_{GRID}.npz'),
           '--mpm-grid-size', str(GRID), '--headless']
    if J_BOUNDS is not None:
        cmd += ['--mpm-liquid-j-bounds', *map(str, J_BOUNDS)]
    (OUT / 'logs').mkdir(parents=True, exist_ok=True)
    with open(OUT / 'logs' / f'{key}_dt{dt_safety}{tag}.log', 'w') as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def per_lambda(key):
    """兜底：整批失败时逐个 λ 运行（数值发散是偶发的，换随机种子重试至多 3 次）；仍失败的 λ 记入元数据并在拟合中缺省。"""
    final = OUT / key
    if final.exists():
        shutil.rmtree(final)
    final.mkdir(parents=True)
    failed = []
    for lam in SLIPS:
        for seed in ('42', '43', '44'):
            tmp = OUT / f'_{key}_tmp'
            try:
                simulate(key, '0.25', [lam], tmp, seed, f'_lam{lam:g}_seed{seed}')
            except subprocess.CalledProcessError:
                continue
            for d in tmp.glob('lambda_*'):
                d.rename(final / d.name)
            shutil.rmtree(tmp)
            break
        else:
            failed.append(lam)
        shutil.rmtree(OUT / f'_{key}_tmp', ignore_errors=True)
    (final / 'metadata.json').write_text(json.dumps(dict(status='complete', mode='per_lambda_fallback', dt_safety=0.25,
                                                         failed_lambda_m=failed), indent=1) + '\n')
    print(f'{key}: per-lambda fallback, failed lambdas {failed}', flush=True)


def fit(key):
    _, _, _, videos, fill_g, tares = MATERIALS[key]
    real = [str(REAL / key / v / 'readouts.csv') for v in videos]
    out = OUT / 'fit' / f'{key}.json'
    subprocess.run([sys.executable, str(HERE / 'fit_outflow_time.py'), '--simulation-root', str(OUT / key),
                    '--real', *real, '--initial-fill-g', str(fill_g), '--tare-g', *map(str, tares),
                    '--domain', 'linear', '--out', str(out)], cwd=HERE, check=True)
    return json.loads(out.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--grid', type=int, default=64, choices=(64, 96, 128))
    ap.add_argument('--only', nargs='+', choices=list(MATERIALS))
    ap.add_argument('--skip-existing', action='store_true', help='reuse finished simulations')
    ap.add_argument('--j-bounds', type=float, nargs=2, metavar=('MIN', 'MAX'),
                    help='clamp the liquid volume ratio J in the probe simulation (paper: 0.5 2 for the yield-stress '
                         'materials that diverge on the 1/128 m grid)')
    args = ap.parse_args()
    global OUT, GRID, J_BOUNDS
    GRID, OUT = args.grid, ROOT / f'outputs/exp2.3/slip_probe_grid{args.grid}'
    J_BOUNDS = args.j_bounds
    rows = []
    for key in args.only or list(MATERIALS):
        meta = OUT / key / 'metadata.json'
        done = meta.is_file() and json.loads(meta.read_text()).get('status') == 'complete'
        if not (args.skip_existing and done):
            # 强剪切变稀材料在细网格上可能数值发散：依次降低显式时间步安全系数重跑
            for dt_safety in ('0.5', '0.25', '0.125'):
                try:
                    simulate(key, dt_safety); break
                except subprocess.CalledProcessError:
                    print(f'{key}: failed at dt safety {dt_safety}', flush=True)
            else:
                per_lambda(key)
        r = fit(key)
        rows.append(dict(material=key, status=r['status'], lambda_m=r['lambda_m'],
                         range_lo_m=(r['range_m'] or [None, None])[0], range_hi_m=(r['range_m'] or [None, None])[1],
                         outflow_time_mean_s=r['outflow_time_mean_s'], tolerance_s=r['tolerance_s'],
                         response_s=r['response_s'], level_pct=r['level_pct']))
    with open(OUT / f'slip_lengths_grid{GRID}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['material']:20s} {r['status']:13s} lambda={r['lambda_m']:.4g} range=[{r['range_lo_m']}, {r['range_hi_m']}]")


if __name__ == '__main__':
    main()
