"""Physical tests: labels, plan outcomes, decision rules and real-versus-simulated costs.

Labels: by the omission cost alone (cost within 2 pp plus its 95% confidence half-width); the 95% floor is reported
(below_floor) but not applied on the robot. Robustness check: the same label with the material left in the source cup
added to the collected fraction of each policy (residue_check).

Usage: python real_results_mstar.py grid128_lambda bracket_lambda_0 mayonnaise_grid96   (writes $RHEO_OUT/judgments/)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'source'))
from paths import TRIALS as TRIAL_DIR, M_STAR, OUT as OUT_ROOT  # noqa: E402
from rheo.calibrated_params import MEASURED_MATERIALS  # noqa: E402

TRIALS = TRIAL_DIR / 'trials_long.csv'
KIN = TRIAL_DIR / 'kinematics.csv'
MSTAR = M_STAR
OUT = OUT_ROOT / 'judgments'; OUT.mkdir(parents=True, exist_ok=True)
FLOOR, MARGIN = 95.0, 2.0
# key -> (lookup name, calibrated_params symbol); the ten reported materials
MATERIALS = {
    'water': ('Water', 'WATER'), 'glycerol_water_85': ('Glycerol-water 85 wt%', 'GLYCEROL_WATER_85'),
    'honey': ('Honey', 'HONEY'), 'glucose_syrup': ('Glucose syrup', 'GLUCOSE_SYRUP'),
    'xanthan_0p1': ('Xanthan 0.1 wt%', 'XANTHAN_0P1'), 'xanthan_0p5': ('Xanthan 0.5 wt%', 'XANTHAN_0P5'),
    'carbopol_0p1': ('Carbopol about 0.1 wt%', 'CARBOPOL_0P1'), 'hand_sanitizer_gel': ('Hand-sanitizer gel', 'HAND_SANITIZER_GEL'),
    'ketchup': ('Tomato ketchup', 'KETCHUP'), 'mayonnaise': ('Mayonnaise', 'MAYONNAISE'), 'wheat_starch_35': ('Wheat starch suspension 35 wt%', 'WHEAT_STARCH_35')}
TASK_SIM = dict(pouring='pouring', transporting='transport')


def summarize(q):
    q = np.asarray(q, float)
    return dict(n=len(q), trials=q.tolist(), mean=float(q.mean()) if len(q) else None,
                sd=float(q.std(ddof=1)) if len(q) > 1 else None)


def label(a, f):
    """Real label, cost statistics and whether omission was acceptable by cost (as extract_real_results.py)."""
    if a['n'] == 0 or f['n'] == 0:
        return dict(label=None, reason='policy missing', omission_ok=None)
    cost = f['mean'] - a['mean']
    out = dict(cost_pp=cost)
    half = None
    if a['n'] > 1 and f['n'] > 1:
        va, vf = a['sd'] ** 2 / a['n'], f['sd'] ** 2 / f['n']; se = np.sqrt(va + vf)
        df = (va + vf) ** 2 / (va ** 2 / (a['n'] - 1) + vf ** 2 / (f['n'] - 1)) if se > 0 else 1e9
        half = float(stats.t.ppf(0.975, df) * se) if se > 0 else 0.0
        out.update(se_pp=float(se), half_width_pp=half)
    cost_ok = cost - MARGIN <= (half if half is not None else 0.0)
    # On the robot the pair is judged by the omission cost alone. Material adhering to the source cup, which the simulated
    # wall (slip, no adhesion) does not contain, keeps the absolute quality of both policies in the same cup below the
    # simulated floor for several materials, so the floor is reported (below_floor) but not used for the label.
    out.update(below_floor=dict(agnostic=a['mean'] < FLOOR, full=f['mean'] < FLOOR))
    if half is None:
        out.update(label=None, reason='too few trials', omission_ok=None)
    else:
        out.update(label='tolerant' if cost_ok else 'not tolerant', omission_ok=bool(cost_ok))
    return out


def load_sim(tags):
    sim = {}
    for tag in tags:
        s = json.loads((MSTAR / tag / 'summary.json').read_text())
        for task, res in s['tasks'].items():
            for k, r in res.items():
                sim[task, k] = dict(r, tag=tag)
    return sim


def kinematics():
    """First-leg peak acceleration of the transporting trials (peak_acc_control), reported materials only."""
    rows = [r for r in csv.DictReader(open(KIN)) if r['leg'] == '1' and r['material'] in MATERIALS]
    out = {}
    for pol in ('omit', 'full'):
        sel = [r for r in rows if r['policy'] == pol]
        per = {}
        for r in sel:
            per.setdefault(r['material'], []).append(float(r['peak_acc_control_m_s2']))
        v = [x for xs in per.values() for x in xs]
        out[pol] = dict(trials=len(v), min=min(v), max=max(v), per_material_mean={k: float(np.mean(x)) for k, x in per.items()})
    return out


def main():
    tags = sys.argv[1:] or ['grid128_lambda']
    trials = [dict(r, quality_pct=float(r['quality_pct']), residue_pct=float(r['residue_pct']) if r['residue_pct'] else None)
              for r in csv.DictReader(open(TRIALS)) if r['material'] in MATERIALS]
    sim = load_sim(tags)
    import deploy_plans_v2 as dp
    from deploy_round import D
    from deploy_round import PLANS_OUT
    src = PLANS_OUT if (PLANS_OUT / 'property_plans.json').exists() else D
    P = json.loads((src / 'plans.json').read_text())['plans']; PP = json.loads((src / 'property_plans.json').read_text())['plans']
    maps = {t: dp.Map(t) for t in ('pouring', 'transporting')}
    res = {}
    for task in ('pouring', 'transporting'):
        for m, (lk, sym) in MATERIALS.items():
            sel = lambda pol: [t['quality_pct'] for t in trials if (t['task'], t['material'], t['policy']) == (task, m, pol)]
            a, f = summarize(sel('agnostic')), summarize(sel('full'))
            e = PP[lk][task]; plan = e['published']
            mm = MEASURED_MATERIALS[sym]
            x = dict(K=mm['K'], rho=mm['rho'], tau_y=mm['tau_y'], n=mm['n'], lam=mm['slip_length'])
            lo, hi = mm['slip_interval']
            clip = lambda v, k: min(max(v, dp.DOMAIN[k][0]), dp.DOMAIN[k][1])
            vec = np.array([[clip(x[k], k) for k in dp.NAMES]])
            map_tol = bool(maps[task].tolerant(vec)[0])
            lam = np.linspace(lo, hi, 201)
            vecs = np.repeat(vec, len(lam), 0); vecs[:, dp.NAMES.index('lam')] = lam
            share = float(maps[task].tolerant(vecs).mean())
            final = {'omit': 'omit', 'full': 'calibrate'}.get(plan, 'omit' if map_tol else 'calibrate')
            s = sim.get((TASK_SIM[task], m))
            r = dict(lookup=lk, agnostic=a, full=f, m_star=x, slip_interval=[lo, hi], map_label_at_m_star=map_tol,
                     tolerant_share_over_slip_interval=share, plan=plan, sequence=[q['property'] for q in e.get('sequence', [])],
                     final_decision=final, one_decision_per_material=P[lk][task]['one_decision_per_material'],
                     dominant_threshold=P[lk][task]['dominant_threshold'],
                     sim=None if s is None else dict(agnostic=s['agnostic_mean'], agnostic_sd=s['agnostic_sd'],
                                                       full=s['full_mean'], full_sd=s['full_sd'], tag=s['tag']))
            if task == 'pouring':
                ra = [t['residue_pct'] for t in trials if (t['task'], t['material'], t['policy']) == (task, m, 'agnostic') and t['residue_pct'] is not None]
                rf = [t['residue_pct'] for t in trials if (t['task'], t['material'], t['policy']) == (task, m, 'full') and t['residue_pct'] is not None]
                r['residue'] = dict(agnostic=float(np.mean(ra)) if ra else None, full=float(np.mean(rf)) if rf else None,
                                    n_agnostic=len(ra), n_full=len(rf))   # trials whose source cup was weighed
                r['_ra'], r['_rf'] = r['residue']['agnostic'], r['residue']['full']
            r.update(label(a, f))
            if r['sim'] is not None:
                r['sim_cost_pp'] = r['sim']['full'] - r['sim']['agnostic']
            r['correct'] = None if r['omission_ok'] is None else ((final == 'omit') == r['omission_ok'])
            if task == 'pouring':
                ra_, rf_ = r.pop('_ra'), r.pop('_rf')
                if ra_ is not None and rf_ is not None and r.get('half_width_pp') is not None:
                    c2 = (f['mean'] + rf_) - (a['mean'] + ra_); ok2 = c2 - MARGIN <= r['half_width_pp']
                    r['residue_check'] = dict(cost_pp=c2, omission_ok=bool(ok2), correct=(final == 'omit') == bool(ok2))
            res[f'{task}|{m}'] = r
    pairs = [k for k, r in res.items() if r['agnostic']['n'] and r['full']['n']]
    rules = {}
    for name, dec in [('calibrate_all', lambda r: 'calibrate'), ('never', lambda r: 'omit'), ('plans', lambda r: r['final_decision']),
                      ('one_decision_per_material', lambda r: 'omit' if r['one_decision_per_material'] == 'omit' else 'calibrate'),
                      ('dominant_threshold', lambda r: r['dominant_threshold'])]:
        q = [res[k]['agnostic']['mean'] if dec(res[k]) == 'omit' else res[k]['full']['mean'] for k in pairs]
        rules[name] = dict(calibrations=sum(dec(res[k]) == 'calibrate' for k in pairs), mean_quality_pct=float(np.mean(q)),
                           mean_lost_pct=float(100 - np.mean(q)), pairs=len(pairs),
                           failed_omissions=sum(dec(res[k]) == 'omit' and res[k]['omission_ok'] is False for k in pairs),
                           unnecessary_calibrations=sum(dec(res[k]) == 'calibrate' and res[k]['omission_ok'] is True for k in pairs))
    agreement = {}
    for task in ('pouring', 'transporting'):
        ks = [k for k in pairs if k.startswith(task) and res[k]['sim'] is not None]
        real = np.array([res[k]['cost_pp'] for k in ks]); simc = np.array([res[k]['sim_cost_pp'] for k in ks])
        agreement[task] = dict(materials=[k.split('|')[1] for k in ks], n=len(ks),
                               spearman=float(stats.spearmanr(real, simc)[0]) if len(ks) > 2 else None,
                               mean_abs_diff_pp=float(np.mean(abs(real - simc))) if ks else None)
    decided = [k for k in pairs if res[k]['correct'] is not None]
    numbers = dict(pairs_both_policies=len(pairs), decisions_judged=len(decided),
                   plans_correct=sum(res[k]['correct'] for k in decided),
                   by_task={t: dict(pairs=sum(k.startswith(t) for k in decided), correct=sum(res[k]['correct'] for k in decided if k.startswith(t)))
                            for t in ('pouring', 'transporting')},
                   residue_check=dict(pairs=[k for k in pairs if 'residue_check' in res[k]],
                                      changed=[k for k in pairs if 'residue_check' in res[k] and res[k]['residue_check']['correct'] != res[k]['correct']],
                                      plans_correct=sum((res[k]['residue_check']['correct'] if 'residue_check' in res[k] else res[k]['correct']) for k in decided)),
                   below_floor_full=[k for k in pairs if res[k].get('below_floor', {}).get('full')],
                   rules=rules, cost_agreement=agreement, transport_kinematics=kinematics(), sim_tags=tags)
    (OUT / 'real_results.json').write_text(json.dumps(dict(tested=[v[0] for v in MATERIALS.values()],
                                                           pairs=res, rules=rules, floor=FLOOR, margin=MARGIN), indent=1, ensure_ascii=False))
    (OUT / 'numbers.json').write_text(json.dumps(numbers, indent=1))
    for k, r in res.items():
        a, f = r['agnostic'], r['full']
        fm = lambda s: f"{s['mean']:.1f}(n{s['n']})" if s['n'] else '   --    '
        sm = f"{r['sim']['agnostic']:.1f}/{r['sim']['full']:.1f}" if r['sim'] else '  --  '
        print(f"{k:30s} agn {fm(a):>10s} full {fm(f):>10s} sim {sm:>11s} cost {r.get('cost_pp', float('nan')):6.1f} "
              f"simcost {r.get('sim_cost_pp', float('nan')):6.1f} -> {r['label']!s:21s} plan {r['plan']:5s} "
              f"map@m* {'T' if r['map_label_at_m_star'] else 'N'} ({r['tolerant_share_over_slip_interval']:.2f}) final {r['final_decision']:9s} correct {r['correct']}")
    print(json.dumps({k: v for k, v in numbers.items() if k != 'rules'}, indent=1))
    print(json.dumps(rules, indent=1))


if __name__ == '__main__':
    main()
