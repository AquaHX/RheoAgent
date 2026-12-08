"""Robot labels and plan outcomes under the single 2-pp criterion of the paper (Table 1).

A material-task pair is tolerant when its omission cost, full-description minus material-agnostic quality averaged over
the trials, is at most 2 pp; there is no quality floor. The precision of the cost is a 95% Welch t interval over the
trials of the two policies. The simulated label uses the closed-loop cost at the measured description m*.
A plan decision is confirmed when the interval lies entirely on the decided side of the 2-pp margin (below it for
omission, above it for calibration), contradicted when it lies entirely on the other side, and undetermined otherwise.

Input:  $RHEO_OUT/judgments/real_results.json from real_results_mstar.py (trials, simulated qualities at m*, plans).
Output: $RHEO_OUT/judgments/{judgments_2pp.csv, summary_2pp.json}, as in 05_robot_tests/judgments of the data package.

Usage: python robot_judgments_2pp.py
"""
import csv, json, math
from scipy import stats

from paths import OUT as OUT_ROOT

OUT = OUT_ROOT / 'judgments'; OUT.mkdir(parents=True, exist_ok=True)
RES = json.loads((OUT / 'real_results.json').read_text())['pairs']
MARGIN = 2.0


def welch(a, b):
    """Mean of a - b and the half-width of its 95% Welch interval."""
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1); vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    se2 = va / len(a) + vb / len(b)
    if se2 == 0:
        return ma - mb, 0.0
    df = se2 ** 2 / ((va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1))
    return ma - mb, float(stats.t.ppf(0.975, df) * math.sqrt(se2))


rows = []
for key, p in RES.items():
    task, mat = key.split('|')
    cost, hw = welch(p['full']['trials'], p['agnostic']['trials'])
    sim = p['sim']['full'] - p['sim']['agnostic']
    lo, hi = cost - hw, cost + hw
    decision = p['final_decision']
    if decision == 'omit':
        outcome = 'confirmed' if hi <= MARGIN else ('contradicted' if lo > MARGIN else 'undetermined')
    else:
        outcome = 'confirmed' if lo > MARGIN else ('contradicted' if hi <= MARGIN else 'undetermined')
    rows.append(dict(task=task, material=mat, decision=decision, plan=p['plan'],
                     agnostic_mean_pct=round(p['agnostic']['mean'], 2), full_mean_pct=round(p['full']['mean'], 2),
                     cost_pp=round(cost, 2), ci95_halfwidth_pp=round(hw, 2), ci95_low_pp=round(lo, 2), ci95_high_pp=round(hi, 2),
                     simulated_cost_pp=round(sim, 2),
                     robot_label='tolerant' if cost <= MARGIN else 'sensitive',
                     simulated_label='tolerant' if sim <= MARGIN else 'sensitive', plan_outcome=outcome))

with open(OUT / 'judgments_2pp.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def count(sel, key, val):
    return sum(r[key] == val for r in rows if sel(r))


summary = dict(criterion='tolerant when the mean omission cost is at most 2 pp; no quality floor', margin_pp=MARGIN)
for name, sel in (('both', lambda r: True), ('pouring', lambda r: r['task'] == 'pouring'),
                  ('transporting', lambda r: r['task'] == 'transporting')):
    n = sum(sel(r) for r in rows)
    summary[name] = dict(pairs=n,
                         labels_agree=sum(r['robot_label'] == r['simulated_label'] for r in rows if sel(r)),
                         confirmed=count(sel, 'plan_outcome', 'confirmed'), contradicted=count(sel, 'plan_outcome', 'contradicted'),
                         undetermined=count(sel, 'plan_outcome', 'undetermined'))
by_mat = {}
for r in rows:
    by_mat.setdefault(r['material'], {})[r['task']] = r['robot_label']
summary['materials_sensitive_in'] = {
    k: sorted(m for m, d in by_mat.items() if [d['pouring'], d['transporting']] == v)
    for k, v in (('pouring_only', ['sensitive', 'tolerant']), ('transporting_only', ['tolerant', 'sensitive']),
                 ('both', ['sensitive', 'sensitive']), ('neither', ['tolerant', 'tolerant']))}
(OUT / 'summary_2pp.json').write_text(json.dumps(summary, indent=1) + '\n')
print(json.dumps(summary, indent=1))
