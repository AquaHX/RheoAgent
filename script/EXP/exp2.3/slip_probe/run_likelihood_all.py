#!/usr/bin/env python3
"""对探针仿真批量做整条曲线似然拟合（fit_curve_likelihood.py）。

用法：python run_likelihood_all.py [--grid 128] [--only KEY ...] [--early]
输出：outputs/exp2.3/slip_probe_grid{N}/fit_likelihood/<key>.json；--early 只用出流前段（5–25%），写入 fit_likelihood_early/。
仿真不完整（缺 metadata.json 或无 lambda_* 目录）的材料跳过并提示。
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_probe_grid64 import MATERIALS, REAL, ROOT  # noqa: E402
from fit_curve_likelihood import main as fit  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--grid', type=int, default=128, choices=(64, 96, 128))
    ap.add_argument('--only', nargs='+', choices=list(MATERIALS))
    ap.add_argument('--early', action='store_true')
    a = ap.parse_args()
    out = ROOT / f'outputs/exp2.3/slip_probe_grid{a.grid}'
    sub = 'fit_likelihood_early' if a.early else 'fit_likelihood'
    for key in a.only or list(MATERIALS):
        _, _, _, vids, fill, tares = MATERIALS[key]
        sim = out / key
        meta = sim / 'metadata.json'
        if not (meta.is_file() and json.loads(meta.read_text()).get('status') == 'complete' and any(sim.glob('lambda_*'))):
            print(f'{key}: simulation incomplete, skipped', flush=True); continue
        extra = ['--q-max', '25'] if a.early else []
        fit(['--simulation-root', str(sim), '--real', *[str(REAL / key / v / 'readouts.csv') for v in vids],
             '--initial-fill-g', str(fill), '--tare-g', *map(str, tares), *extra,
             '--out', str(out / sub / f'{key}.json')])


if __name__ == '__main__':
    main()
