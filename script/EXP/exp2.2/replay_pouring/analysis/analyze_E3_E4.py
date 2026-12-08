"""Pre-registered analysis of E3 (transport partner replay, M0) and E4 (fixed M0 motions), see experiments_prereg.json."""
import numpy as np, csv, json
from pathlib import Path
O = (Path(__file__).resolve().parents[5]/'outputs/exp2.2/replay_fixed_motion_E0_E4'); U = (Path(__file__).resolve().parents[5]/'outputs/exp2.1/pouring_unified1792_5seed')
NAMES = ['K', 'rho', 'ty', 'n', 'lam']; rng = np.random.default_rng(5)
X = np.load(U / 'material_panel.npz')['parameters']
def q_eval(path):  # arrival-window mean retention (%) by panel index
    out = {}
    for r in csv.DictReader(open(path)):
        out[int(r['sample_id'])] = 100 * float(r['arrival_window_collection_mean']) if r['invalid_episode'] == 'False' else np.nan
    return np.array([out[i] for i in range(len(out))])
def closed(seed, model):
    Q = {}
    for r in csv.DictReader(open(U / 'analysis/paired_quality.csv')):
        if r['task'] == 'transport' and int(r['seed']) == seed: Q[int(r['row'])] = float(r[model])
    return np.array([Q[i] for i in range(1792)])
res = {'E3': {}, 'E4': {}}
# ---------- E3 ----------
V = {j: [] for j in NAMES}; N = {j: [] for j in NAMES}; fid = []
for s in range(42, 47):
    spec = np.load(O / f'E3/E3_transport_seed{s}_oracle_spec.npz')
    recv = spec['material_row']; src = spec['source_row']
    qrep = q_eval(O / f'E3/E3_transport_seed{s}/evaluation/oracle_episodes.csv')
    q6rep = q_eval(O / f'E3/E3_transport_seed{s}/evaluation/blind_all_episodes.csv')
    c0 = closed(s, 'oracle'); c6 = closed(s, 'blind_all')
    fid.append(np.abs(q6rep - c6[recv]))
    for k, j in enumerate(NAMES):
        sl = slice(k * 512, (k + 1) * 512)
        V[j].append(c0[recv[sl]] - qrep[sl])            # value of M0's own adaptation to the change in property j
        N[j].append(np.abs(qrep[sl] - c0[src[sl]]))      # outcome change when j changes but the motion does not
fid = np.concatenate(fid)
res['E3']['M6_self_replay_fidelity'] = dict(median_abs_dq=float(np.nanmedian(fid)), p95=float(np.nanpercentile(fid, 95)), max=float(np.nanmax(fid)))
def boot(arrs):  # arrs: list over seeds of (512,) ; mean over pairs, averaged over seeds; bootstrap pairs
    A = np.array(arrs); m = np.nanmean(A)
    b = [np.nanmean(A[:, rng.integers(0, A.shape[1], A.shape[1])]) for _ in range(2000)]
    return [float(m), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), [float(np.nanmean(a)) for a in A]]
for j in NAMES:
    res['E3'][j] = dict(adaptation_value_pp=boot(V[j]), fixed_motion_sensitivity_pp=boot(N[j]))
# direction: replay of a stiff-material motion onto a weak material (ty pairs where receiver ty < partner ty)
k = NAMES.index('ty'); d_weak = []; d_stiff = []
for s in range(42, 47):
    spec = np.load(O / f'E3/E3_transport_seed{s}_oracle_spec.npz'); recv = spec['material_row'][k*512:(k+1)*512]; src = spec['source_row'][k*512:(k+1)*512]
    qrep = q_eval(O / f'E3/E3_transport_seed{s}/evaluation/oracle_episodes.csv')[k*512:(k+1)*512]; c0 = closed(s, 'oracle')
    weak = (X[recv, 2] < X[src, 2]) & (X[recv, 2] < 40)
    d_weak.append(c0[recv][weak] - qrep[weak]); stiff = (X[recv, 2] > X[src, 2]) & (X[recv, 2] >= 40); d_stiff.append(c0[recv][stiff] - qrep[stiff])
res['E3']['ty_direction'] = dict(stiff_motion_on_weak_receiver_loss_pp=float(np.mean(np.concatenate(d_weak))), n_weak=int(sum(len(x) for x in d_weak)),
                                 weak_motion_on_stiff_receiver_loss_pp=float(np.mean(np.concatenate(d_stiff))), n_stiff=int(sum(len(x) for x in d_stiff)))
# ---------- E4 ----------
c0 = closed(42, 'oracle'); c6 = closed(42, 'blind_all')
for lab in ['slow', 'fast', 'centre']:
    q = q_eval(O / f'E4/E4_transport_seed42_{lab}/evaluation/oracle_episodes.csv')
    q6 = q_eval(O / f'E4/E4_transport_seed42_{lab}/evaluation/blind_all_episodes.csv')
    ep = list(csv.DictReader(open(O / f'E4/E4_transport_seed42_{lab}/evaluation/oracle_episodes.csv')))
    dur = np.nanmedian([float(r['evaluation_completion_time_s']) for r in ep]) if 'evaluation_completion_time_s' in ep[0] else np.nan
    bins = [0, 40, 80, 120, 160, 201]
    res['E4'][lab] = dict(median_duration_s=float(dur), mean_quality=float(np.nanmean(q)), frac_ge95=float(np.nanmean(q >= 95)),
        by_ty=[float(np.nanmean(q[(X[:, 2] >= a) & (X[:, 2] < b)])) for a, b in zip(bins[:-1], bins[1:])],
        lowty_lowK=float(np.nanmean(q[(X[:, 2] < 40) & (X[:, 0] < 10)])), M6_replay_vs_closed_maxdiff=float(np.nanmax(np.abs(q6 - c6))))
res['E4']['closed_loop_seed42'] = dict(M0_by_ty=[float(np.mean(c0[(X[:, 2] >= a) & (X[:, 2] < b)])) for a, b in zip([0, 40, 80, 120, 160], [40, 80, 120, 160, 201])],
                                         M6_by_ty=[float(np.mean(c6[(X[:, 2] >= a) & (X[:, 2] < b)])) for a, b in zip([0, 40, 80, 120, 160], [40, 80, 120, 160, 201])],
                                         M0_lowty_lowK=float(np.mean(c0[(X[:, 2] < 40) & (X[:, 0] < 10)])), M6_lowty_lowK=float(np.mean(c6[(X[:, 2] < 40) & (X[:, 0] < 10)])))
import os; OUT = Path(os.environ.get('RHEO_OUT', Path(__file__).resolve().parents[5] / 'outputs/analysis')); OUT.mkdir(parents=True, exist_ok=True)
json.dump(res, open(OUT / 'E3_E4_results.json', 'w'), indent=2)
print(json.dumps(res, indent=1)[:6000])
