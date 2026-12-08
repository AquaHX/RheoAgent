"""Pre-registered analysis of E1 (pouring fixed nominal motion) and E2 (pouring partner replay), see experiments_prereg.json."""
import numpy as np, csv, json, sys
from pathlib import Path
O = (Path(__file__).resolve().parents[5]/'outputs/exp2.2/replay_fixed_motion_E0_E4'); U = (Path(__file__).resolve().parents[5]/'outputs/exp2.1/pouring_unified1792_5seed')
NAMES = ['K', 'rho', 'ty', 'n', 'lam']; rng = np.random.default_rng(9)
mp = np.load(U / 'material_panel.npz'); X = mp['parameters']; rig = mp['source_row_in_group']; gid = mp['source_group_ids']
order = np.lexsort((rig, gid))
def q_rep(path):
    d = {int(r['row']): (float(r['quality_pct']) if r['quality_pct'] not in ('', 'nan') else np.nan) for r in csv.DictReader(open(path))}
    return np.array([d[i] for i in range(len(d))])
def closed(seed, model):
    Q = {}
    for r in csv.DictReader(open(U / 'analysis/paired_quality.csv')):
        if r['task'] == 'pouring' and int(r['seed']) == seed: Q[int(r['row'])] = float(r[model])
    return np.array([Q[i] for i in range(1792)])
def jansen_abs(Ys, B=1000):
    G = [y[order].reshape(256, 7) for y in Ys]
    f = lambda gs: np.mean([[np.sqrt(0.5 * np.nanmean((g[:, 0] - g[:, j]) ** 2)) for j in range(1, 6)] for g in gs], 0)
    m = f(G); b = np.array([f([g[ii] for g in G]) for ii in [rng.integers(0, 256, 256) for _ in range(B)]])
    return {n: [float(m[k]), float(np.percentile(b[:, k], 2.5)), float(np.percentile(b[:, k], 97.5))] for k, n in enumerate(NAMES)}
seeds = [s for s in range(42, 47)]
res = {'E1': {}, 'E2': {}}
bins = {'ty': [0, 40, 80, 120, 160, 201], 'log10K': [-3, -1, 0, 1, 1.5, 2]}
for m in ['blind_all', 'oracle']:
    fx = [q_rep(O / f'E1/E1_pouring_seed{s}_{m}/{m}/episodes.csv') for s in seeds]
    cl = [closed(s, m) for s in seeds]
    r = dict(invalid_counts=[int(np.isnan(f).sum()) for f in fx], total_effect_fixed_pp=jansen_abs(fx), total_effect_closed_pp=jansen_abs(cl))
    for lab, bb in bins.items():
        v = X[:, 2] if lab == 'ty' else np.log10(X[:, 0])
        rows = []
        for a, b in zip(bb[:-1], bb[1:]):
            mk = (v >= a) & (v < b)
            fm = [np.nanmean(f[mk]) for f in fx]; cm = [c[mk].mean() for c in cl]
            rows.append(dict(bin=[a, b], fixed_mean=float(np.mean(fm)), fixed_range=[float(min(fm)), float(max(fm))], closed_mean=float(np.mean(cm)), closed_range=[float(min(cm)), float(max(cm))]))
        r['by_' + lab] = rows
    res['E1'][m] = r
# ---------- E2 (available seeds) ----------
avail = [s for s in seeds if all((O / f'E2/E2_pouring_seed{s}_{m}/{m}/episodes.csv').exists() for m in ['blind_all', 'oracle'])]
res['E2']['seeds'] = avail
for m in ['blind_all', 'oracle']:
    V = {j: [] for j in NAMES}; N = {j: [] for j in NAMES}
    for s in avail:
        spec = np.load(O / f'E2/E2_pouring_seed{s}_{m}_spec.npz'); recv = spec['material_row']; src = spec['source_row']
        qr = q_rep(O / f'E2/E2_pouring_seed{s}_{m}/{m}/episodes.csv'); c = closed(s, m)
        for k, j in enumerate(NAMES):
            sl = slice(k * 512, (k + 1) * 512)
            V[j].append(c[recv[sl]] - qr[sl]); N[j].append(np.abs(qr[sl] - c[src[sl]]))
    out = {}
    for j in NAMES:
        A = np.array(V[j]); Bn = np.array(N[j])
        bs = [np.nanmean(A[:, ii]) for ii in [rng.integers(0, A.shape[1], A.shape[1]) for _ in range(2000)]]
        out[j] = dict(invalid=int(np.isnan(A).sum()), adaptation_value_pp=[float(np.nanmean(A)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), [float(np.nanmean(a)) for a in A]],
                      fixed_motion_sensitivity_pp=float(np.nanmean(Bn)))
    res['E2'][m] = out
import os; OUT = Path(os.environ.get('RHEO_OUT', Path(__file__).resolve().parents[5] / 'outputs/analysis')); OUT.mkdir(parents=True, exist_ok=True)
json.dump(res, open(OUT / 'E1_E2_results.json', 'w'), indent=2)
for m in ['blind_all', 'oracle']:
    r = res['E1'][m]; print(f'\nE1 fixed motion recorded by {m} (5 seeds; invalid per seed {r["invalid_counts"]}): abs total effect pp [CI]')
    for n in NAMES: print(f"   {n:4s} fixed {r['total_effect_fixed_pp'][n][0]:5.2f} [{r['total_effect_fixed_pp'][n][1]:.2f},{r['total_effect_fixed_pp'][n][2]:.2f}]   closed-loop {r['total_effect_closed_pp'][n][0]:5.2f} [{r['total_effect_closed_pp'][n][1]:.2f},{r['total_effect_closed_pp'][n][2]:.2f}]")
    for lab in ['ty', 'log10K']:
        print('   by', lab, ' '.join(f"[{x['bin'][0]},{x['bin'][1]}) fix {x['fixed_mean']:.1f} ({x['fixed_range'][0]:.1f}-{x['fixed_range'][1]:.1f}) cl {x['closed_mean']:.1f};" for x in r['by_' + lab]))
print('\nE2 seeds', avail)
for m in ['blind_all', 'oracle']:
    print(' ', m, {j: [round(v, 2) if not isinstance(v, list) else [round(x, 2) for x in v] for v in res['E2'][m][j]['adaptation_value_pp'][:3]] for j in NAMES})
