"""Numbers of Results 2.3 computed from the frozen maps and plans.

Usage: python report_2_3_numbers.py   (writes $RHEO_OUT/report_2_3_numbers.json)
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import qmc, beta
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from deploy_round import dm, PLANS_OUT  # noqa: E402
import joblib  # noqa: E402

D = dm.OUT; R = {}


def cp(k, n):
    """Exact (Clopper-Pearson) 95% interval for k of n."""
    lo = beta.ppf(.025, k, n - k + 1) if k else 0.; hi = beta.ppf(.975, k + 1, n - k) if k < n else 1.
    return [float(lo), float(hi)]


for t in dm.TASKS:
    r = R[t] = {}
    dev = json.loads((D / f'{t}_development.json').read_text()); r['selected'] = dev['selected']
    if (D / f'{t}_threshold.json').exists():
        th = json.loads((D / f'{t}_threshold.json').read_text()); r['threshold'] = th
        cal = np.load(D / f'{t}_calibration_outcomes.npz'); r['calibration_band_share'] = float(1 - cal['stable'].mean())
    dd = np.load(D / f'{t}_development_data.npz'); s = dm.score(dd['quality']); corner = ~dd['full_domain'] & (np.arange(len(s)) >= 1792)
    r['development_tolerant_share'] = float((s >= 0).mean()); r['corner_tolerant_share'] = float((s[corner] >= 0).mean())
    if (D / f'{t}_confirmation_results.json').exists():
        c = json.loads((D / f'{t}_confirmation_results.json').read_text())
        for k in ('all', 'stable', 'band'):
            b = c[k]; b['false_accept_ci'] = cp(b['false_accepts'], b['non_tolerant']); b['accuracy_ci'] = cp(round(b['accuracy'] * b['n']), b['n']) if b['n'] else None
        r['confirmation'] = {k: c[k] for k in ('all', 'stable', 'band')}; r['score_mae_pp'] = c['score_mae_pp']
        r['errors_outside_band'] = [e for e in c['errors'] if e['stable']]
        r['severe_false_accepts'] = [e for e in c['errors'] if e['kind'] == 'false_accept' and e['s_true'] < -2]
        oc = np.load(D / f'{t}_confirmation_outcomes.npz'); r['confirmation_band_share'] = float(1 - oc['stable'].mean())
        panel = np.load(D / 'panels/confirmation_all.npz'); X = panel['parameters'][panel['copy'] == 0]
        pred = np.load(D / f'{t}_frozen_confirmation.npz')['predicted_tolerant'][panel['copy'] == 0]
        if t == 'pouring':
            b = np.clip(np.digitize(np.log10(X[:, 0]), np.linspace(-3, 2, 9)) - 1, 0, 7)
        else:
            b = np.clip(np.digitize(X[:, 2], np.linspace(0, 200, 9)) - 1, 0, 7)
        r['labeled_tolerant_by_bin_pct'] = [float(100 * pred[b == i].mean()) for i in range(8)]
        r['observed_tolerant_by_bin_pct'] = [float(100 * oc['label'][b == i].mean()) for i in range(8)]
if all((D / f'{t}_threshold.json').exists() for t in dm.TASKS):
    u = qmc.Sobol(5, scramble=True, seed=20261009).random(16384)
    lo = np.array([1e-3, 800., 0., .25, 0.]); hi = np.array([100., 1600., 200., 1.5, .1])
    x = lo + u * (hi - lo); x[:, 0] = 10 ** (-3 + u[:, 0] * 5)
    nt = {}
    for t in dm.TASKS:
        m = joblib.load(D / f'{t}_selected.joblib')['model']; th = json.loads((D / f'{t}_threshold.json').read_text())['threshold_pp']
        nt[t] = dm.score(np.clip(m.predict(dm.normalize(x)), 0, 100)) <= th
    R['queries_not_tolerant_in_both'] = dict(n=int((nt['pouring'] & nt['transporting']).sum()), of=16384,
                                             pouring=int(nt['pouring'].sum()), transporting=int(nt['transporting'].sum()))
if (D / 'plans.json').exists():
    P = json.loads((D / 'plans.json').read_text())
    R['plans_summary'] = P['summary']
    R['plans'] = {m: {t: {k: v for k, v in p.items() if k not in ('draws', 'state_rheology', 'state_slip', 'state_both')} for t, p in v.items()} for m, v in P['plans'].items()}
(PLANS_OUT / 'report_2_3_numbers.json').write_text(json.dumps(R, indent=2, default=float) + '\n')
print(json.dumps({k: v for k, v in R.items() if k != 'plans'}, indent=1, default=float)[:6000])
