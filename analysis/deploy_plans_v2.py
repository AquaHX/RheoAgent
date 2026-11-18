"""Calibration decisions from published ranges with the frozen maps, and the two comparison rules.

Usage: python deploy_plans_v2.py   (writes $RHEO_OUT/plans.json)
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from deploy_round import dm, D, LOOKUP_DECISIONS, PLANS_OUT  # noqa: E402

OUT = dm.OUT
RANGES = LOOKUP_DECISIONS   # published ranges (registered: prereg_lookup_ranges.json)
DOMAIN = dict(K=(1e-3, 100.), rho=(800., 1600.), tau_y=(0., 200.), n=(.25, 1.5), lam=(0., .1))
NAMES = list(DOMAIN)
N_QUERY, N_DRAW, N_BOX = 4096, 150, 256
PREC = dict(K=.10, rho=.01, tau_y=.10, tau_y_abs=.5, n=.03, lam=.005)
DOMINANT = dict(pouring='K', transporting='tau_y')


def sample(box, u):
    cols = []
    for j, k in enumerate(NAMES):
        lo, hi = box[k]
        cols.append(10 ** (np.log10(lo) + u[:, j] * (np.log10(hi) - np.log10(lo))) if k == 'K' else lo + u[:, j] * (hi - lo))
    return np.c_[tuple(cols)]


def clip(box):
    return {k: (max(box[k][0], DOMAIN[k][0]), min(box[k][1], DOMAIN[k][1])) for k in NAMES}


def narrow_rheology(box, t):
    K, rho, ty, n, _ = t
    b = dict(box); b.update(K=(K * (1 - PREC['K']), K * (1 + PREC['K'])), rho=(rho * (1 - PREC['rho']), rho * (1 + PREC['rho'])),
                            tau_y=(ty * (1 - PREC['tau_y']) - PREC['tau_y_abs'], ty * (1 + PREC['tau_y']) + PREC['tau_y_abs']),
                            n=(n - PREC['n'], n + PREC['n']))
    return clip(b)


def narrow_slip(box, t):
    b = dict(box); b['lam'] = (t[4] - PREC['lam'], t[4] + PREC['lam']); return clip(b)


class Map:
    def __init__(self, task, threshold=None):
        import joblib
        self.task = task; self.model = joblib.load(OUT / f'{task}_selected.joblib')['model']
        self.t = threshold if threshold is not None else json.loads((OUT / f'{task}_threshold.json').read_text())['threshold_pp']

    def tolerant(self, x):
        q = np.clip(self.model.predict(dm.normalize(np.asarray(x, float))), 0, 100)
        return dm.score(q) > self.t


def state(T):
    return 'omit' if T.all() else 'full' if not T.any() else 'mixed'


def plan(m, box):
    u = qmc.Sobol(5, scramble=True, seed=20261016).random(N_QUERY)
    T = m.tolerant(sample(box, u)); entry = dict(share_tolerant=float(T.mean()), published=state(T))
    if entry['published'] != 'mixed':
        entry.update(plan=entry['published'], expected_omit=float(T.all()), expected_measurements=0. if T.all() else 2.)
        return entry
    draws = sample(box, np.random.default_rng(20261027).random((N_DRAW, 5)))
    ub = qmc.Sobol(5, scramble=True, seed=11).random(N_BOX)
    boxes = {'R': [narrow_rheology(box, t) for t in draws], 'S': [narrow_slip(box, t) for t in draws]}
    boxes['RS'] = [narrow_slip(b, t) for b, t in zip(boxes['R'], draws)]
    pts = np.concatenate([sample(b, ub) for k in ('R', 'S', 'RS') for b in boxes[k]])
    T = m.tolerant(pts).reshape(3, N_DRAW, N_BOX)
    st = {k: np.array([state(t) for t in T[i]]) for i, k in enumerate(('R', 'S', 'RS'))}
    settled = {k: float(np.mean(st[k] != 'mixed')) for k in st}
    first = 'R' if settled['R'] >= settled['S'] else 'S'
    omit1 = st[first] == 'omit'; omit2 = ~omit1 & (st[first] == 'mixed') & (st['RS'] == 'omit')
    entry.update(plan='rheology_first' if first == 'R' else 'slip_first', settled_after_rheology=settled['R'],
                 settled_after_slip=settled['S'], settled_after_both=settled['RS'],
                 omit_after_first=float(omit1.mean()), omit_after_second=float(omit2.mean()),
                 full_after_first=float(np.mean(st[first] == 'full')), still_mixed=float(np.mean((st[first] == 'mixed') & (st['RS'] == 'mixed'))),
                 expected_omit=float(omit1.mean() + omit2.mean()), expected_measurements=float(1 + np.mean(~omit1)),
                 draws=draws.tolist(), state_rheology=st['R'].tolist(), state_slip=st['S'].tolist(), state_both=st['RS'].tolist())
    return entry


def dominant_threshold(task):
    """Least strict value of the dominant property with at most 5 % non-tolerant development conditions on its tolerant side."""
    d = np.load(OUT / f'{task}_development_data.npz'); x, s = d['materials'], dm.score(d['quality'])
    v = x[:, NAMES.index(DOMINANT[task])]; bad = s < 0
    cand = np.unique(v)
    if task == 'pouring':   # tolerant side: K <= c
        ok = [c for c in cand if bad[v <= c].mean() <= .05]; return float(max(ok))
    ok = [c for c in cand if bad[v >= c].mean() <= .05]; return float(min(ok))


def main(thresholds=None, tasks=dm.TASKS):
    ranges = {r['material']: clip({k: tuple(r['range'][k]) for k in NAMES}) for r in json.loads(RANGES.read_text())}
    maps = {t: Map(t, (thresholds or {}).get(t)) for t in tasks}
    plans = {mat: {t: plan(maps[t], box) for t in tasks} for mat, box in ranges.items()}
    thr = {t: dominant_threshold(t) for t in tasks}
    for mat, box in ranges.items():
        both = all(plans[mat][t]['published'] == 'omit' for t in tasks)
        for t in tasks:
            lo, hi = box[DOMINANT[t]]
            plans[mat][t]['one_decision_per_material'] = 'omit' if both else 'calibrate'
            plans[mat][t]['dominant_threshold'] = 'omit' if (hi <= thr['pouring'] if t == 'pouring' else lo >= thr['transporting']) else 'calibrate'
    summary = {}
    for t in tasks:
        P = [plans[m][t] for m in plans]
        summary[t] = dict(published_omit=sum(p['published'] == 'omit' for p in P), published_full=sum(p['published'] == 'full' for p in P),
                          rheology_first=sum(p['plan'] == 'rheology_first' for p in P), slip_first=sum(p['plan'] == 'slip_first' for p in P),
                          expected_omit=sum(p['expected_omit'] for p in P), expected_measurements=sum(p['expected_measurements'] for p in P),
                          one_decision_omit=sum(p['one_decision_per_material'] == 'omit' for p in P),
                          dominant_threshold_omit=sum(p['dominant_threshold'] == 'omit' for p in P),
                          dominant_threshold_omit_not_tolerant_throughout=sum(p['dominant_threshold'] == 'omit' and p['published'] != 'omit' for p in P),
                          dominant_threshold_value=thr[t], map_threshold_pp=maps[t].t)
    out = dict(plans=plans, summary=summary, precision=PREC, draws=N_DRAW, box_points=N_BOX, query_points=N_QUERY)
    return out


if __name__ == '__main__':
    provisional = '--provisional' in sys.argv
    result = main({'pouring': 0.0, 'transporting': 0.0}, ('pouring',)) if provisional else main()
    path = PLANS_OUT / ('plans_provisional.json' if provisional else 'plans.json')
    path.write_text(json.dumps(result, indent=2) + '\n'); print(json.dumps(result['summary'], indent=2))
