"""Single-property measurement plans from published ranges (Results 2.3).

Usage: python deploy_property_plans.py   (writes $RHEO_OUT/property_plans.json)
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import deploy_plans_v2 as dp  # noqa: E402
from deploy_round import dm, D, PLANS_OUT  # noqa: E402

NAMES = dp.NAMES   # K, rho, tau_y, n, lam
N_DRAW, N_BOX, N_BASE, N_SWEEP = 100, 128, 128, 16
SETTLED, MIN_GAIN, MIN_EFFECT = 0.95, 0.02, 1.0


def score(model, x):
    return dm.score(np.clip(model.model.predict(dm.normalize(np.asarray(x, float))), 0, 100)) - model.t


def narrow(box, prop, v):
    b = dict(box)
    if prop == 'K':
        b['K'] = (v * (1 - dp.PREC['K']), v * (1 + dp.PREC['K']))
    elif prop == 'rho':
        b['rho'] = (v * (1 - dp.PREC['rho']), v * (1 + dp.PREC['rho']))
    elif prop == 'tau_y':
        b['tau_y'] = (v * (1 - dp.PREC['tau_y']) - dp.PREC['tau_y_abs'], v * (1 + dp.PREC['tau_y']) + dp.PREC['tau_y_abs'])
    elif prop == 'n':
        b['n'] = (v - dp.PREC['n'], v + dp.PREC['n'])
    else:
        b['lam'] = (v - dp.PREC['lam'], v + dp.PREC['lam'])
    return dp.clip(b)


def effects(model, box):
    base = dp.sample(box, qmc.Sobol(5, scramble=True, seed=7).random(N_BASE)); out = {}
    for j, k in enumerate(NAMES):
        lo, hi = box[k]
        pos = np.logspace(np.log10(lo), np.log10(hi), N_SWEEP) if k == 'K' else np.linspace(lo, hi, N_SWEEP)
        x = np.repeat(base, N_SWEEP, 0); x[:, j] = np.tile(pos, N_BASE)
        s = score(model, x).reshape(N_BASE, N_SWEEP)
        out[k] = float(np.mean(s.max(1) - s.min(1)))
    return out


def sequence(model, box, candidates):
    draws = dp.sample(box, np.random.default_rng(20261027).random((N_DRAW, 5)))
    ub = qmc.Sobol(5, scramble=True, seed=11).random(N_BOX)

    def states(props):
        boxes = []
        for d in draws:
            b = box
            for k in props:
                b = narrow(b, k, d[NAMES.index(k)])
            boxes.append(b)
        T = (score(model, np.concatenate([dp.sample(b, ub) for b in boxes])) > 0).reshape(N_DRAW, N_BOX)
        return np.where(T.all(1), 'omit', np.where(~T.any(1), 'full', 'mixed'))

    chosen, steps, best, per_draw = [], [], 0., []
    while len(chosen) < len(candidates):
        trial = {k: states(chosen + [k]) for k in candidates if k not in chosen}
        k = max(trial, key=lambda c: np.mean(trial[c] != 'mixed'))
        st = trial[k]; settled = float(np.mean(st != 'mixed'))
        if settled - best < MIN_GAIN:
            break
        chosen.append(k); best = settled; per_draw.append(st)
        steps.append(dict(property=k, settled=settled, omit=float(np.mean(st == 'omit')), full=float(np.mean(st == 'full'))))
        if settled >= SETTLED:
            break
    return steps, per_draw


def expected(published, relevant, per_draw=()):
    """Expected omission, measurements and step of omission for one material and task (see the module docstring)."""
    if published == 'omit':
        return dict(expected_omit=1., expected_measurements=0., omit_at_step=[1.])
    if published == 'full' or not per_draw:
        return dict(expected_omit=0., expected_measurements=float(len(relevant)), omit_at_step=[0.])
    n_draw = len(per_draw[0]); omit_at = np.zeros(len(per_draw) + 1); meas = 0.
    for d in range(n_draw):
        stop = next((k for k, st in enumerate(per_draw) if st[d] != 'mixed'), None)
        if stop is not None and per_draw[stop][d] == 'omit':
            omit_at[stop + 1] += 1; meas += stop + 1
        else:
            meas += len(relevant)
    return dict(expected_omit=float(omit_at.sum() / n_draw), expected_measurements=float(meas / n_draw),
                omit_at_step=(omit_at / n_draw).tolist())


def main():
    ranges = {r['material']: dp.clip({k: tuple(r['range'][k]) for k in NAMES}) for r in json.loads(dp.RANGES.read_text())}
    plans = json.loads(((PLANS_OUT if (PLANS_OUT / 'plans.json').exists() else D) / 'plans.json').read_text())['plans']
    maps = {t: dp.Map(t) for t in dm.TASKS}; out = {}
    for m, box in ranges.items():
        out[m] = {}
        for t in dm.TASKS:
            e = dict(published=plans[m][t]['published'], effect_pp=effects(maps[t], box))
            e['relevant'] = [k for k in NAMES if e['effect_pp'][k] >= MIN_EFFECT]
            per_draw = ()
            if e['published'] == 'mixed' and e['relevant']:
                e['sequence'], per_draw = sequence(maps[t], box, e['relevant'])
            e.update(expected(e['published'], e['relevant'], per_draw))
            out[m][t] = e
        print(m, {t: (out[m][t]['published'], [s['property'] for s in out[m][t].get('sequence', [])]) for t in dm.TASKS}, flush=True)
    (PLANS_OUT / 'property_plans.json').write_text(json.dumps(dict(
        definition=__doc__, precision=dp.PREC, draws=N_DRAW, box_points=N_BOX, base_points=N_BASE, sweep_positions=N_SWEEP,
        settled_target=SETTLED, min_gain=MIN_GAIN, min_effect_pp=MIN_EFFECT, plans=out), indent=2) + '\n')


if __name__ == '__main__':
    main()
