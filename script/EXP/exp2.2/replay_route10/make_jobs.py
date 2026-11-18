"""Registered designs for the route-10 replays (written before any replay is run)."""
import json
from pathlib import Path
import numpy as np

R = (Path(__file__).resolve().parents[4]/'outputs/exp2.2/replay_route10')
F = (Path(__file__).resolve().parents[4]/'outputs/exp2.1/transport_route10_seeds42_43_45')
X = np.load(F / 'material_panel_reference.npz')['parameters']        # mu(K), rho, tau_y, n, lambda
Z = np.column_stack([(np.log10(X[:, 0]) + 3) / 5, (X[:, 1] - 800) / 800, X[:, 2] / 200, (X[:, 3] - .25) / 1.25, X[:, 4] / .1])


def q(seed, model):
    d = np.load(F / f'seed{seed}/evaluation/{model}_results.npz')
    return d['arrival_window_collection_mean'] * 100, d['agent_arrival_time_s']


qf43, t43 = q(43, 'oracle'); qa43, _ = q(43, 'blind_all')
both = (qf43 >= 95) & (qa43 >= 95)
central = int(np.flatnonzero(both)[np.argmin(np.linalg.norm(Z[both] - .5, axis=1))])
rng = np.random.default_rng(20261022)
fid_rows = sorted(rng.choice(1792, 64, replace=False).tolist()) + [central] * 4
ok = np.flatnonzero(qf43 >= 95)
slow = int(ok[np.lexsort((ok, -t43[ok]))][0]); fast = int(ok[np.lexsort((ok, t43[ok]))][0])
design = dict(
    created='2026-10-22', models='route-10 transporting family 10.21 (cg=8, reg=2, damp=100), seeds 42, 43, 45',
    single_model_seed=43,
    fidelity=dict(seed=43, rows=fid_rows, central_row=central, rule='64 rows drawn without replacement (numpy seed 20261022) plus the central condition four times; '
                  'central = condition nearest the centre of the normalized sampling domain among those where both seed-43 policies reach 95%.',
                  acceptance='status agreement at the 95% floor >= 95% and |dq| <= 1.5 pp in >= 95% of entries; replayed container trajectories identical to the recordings'),
    partner=dict(seeds=[42, 43, 45], model='oracle', rule='for every Saltelli group g and property j: row 7g receives the actions recorded on row 7g+j and vice versa'),
    fixed_motion=dict(seed=43, model='oracle', slow_row=slow, fast_row=fast, central_row=central,
                      rule='longest and shortest final-arrival time among conditions the seed-43 full-description policy retained to >= 95% '
                           '(ties broken by the smallest row), plus its episode on the central condition; each replayed on all 1,792 conditions'),
    nominal=dict(seed=43, rule='seed-43 full-description weights with the normalized description held at zero, all 1,792 conditions, closed loop'))
(R / 'design.json').write_text(json.dumps(design, indent=1))
jobs = []
for mode, model in [('closed_loop', 'oracle'), ('closed_loop', 'blind_all'), ('replay', 'oracle'), ('replay', 'blind_all')]:
    jobs.append(dict(name=f'fidelity_{mode}_{model}', mode=mode, seed=43, model=model, receivers=fid_rows,
                     sources=[[43, model, r] for r in fid_rows] if mode == 'replay' else None, keep_positions=True))
for s in (42, 43, 45):
    rec, src = [], []
    for g in range(256):
        for j in range(1, 6):
            a, p = 7 * g, 7 * g + j
            rec += [a, p]; src += [[s, 'oracle', p], [s, 'oracle', a]]
    jobs.append(dict(name=f'partner_seed{s}', mode='replay', seed=s, model='oracle', receivers=rec, sources=src))
for lab, r in [('slow', slow), ('central', central), ('fast', fast)]:
    jobs.append(dict(name=f'fixed_{lab}', mode='replay', seed=43, model='oracle', receivers=list(range(1792)), sources=[[43, 'oracle', r]] * 1792))
jobs.append(dict(name='nominal_seed43', mode='nominal', seed=43, model='oracle', receivers=list(range(1792)), sources=None))
(R / 'jobs').mkdir(exist_ok=True)
for j in jobs:
    j['output_dir'] = str(R / 'runs' / j['name'])
    (R / 'jobs' / f"{j['name']}.json").write_text(json.dumps(j))
print('central', central, 'slow', slow, t43[slow], 'fast', fast, t43[fast], 'jobs', [j['name'] for j in jobs])
