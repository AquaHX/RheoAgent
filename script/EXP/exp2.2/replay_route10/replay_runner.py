"""Replays and reruns for the route-10 transporting models (cg=8, reg=2, damp=100, grid 64, 1.0-m route).

Uses the formal evaluation code unchanged (collect_data.py of
transport_formal_route10_damp100_reg2_cg8_3seed_20261022) and patches only:
  * the material rows (a receiver panel instead of the Saltelli panel),
  * the policy call, which in replay mode returns the action recorded at the same
    decision index of a source episode (zero after the recording ends),
  * a read-only observer that keeps container positions for fidelity checks.

usage: replay_runner.py JOB.json
JOB keys: mode ('replay' | 'closed_loop' | 'nominal'), seed, model ('oracle' | 'blind_all'),
          receivers (list of panel rows), sources (list of [seed, model, row] or null),
          output_dir, keep_positions (bool)
"""
from pathlib import Path
import importlib.util, json, sys, time
import numpy as np

FORMAL = (Path(__file__).resolve().parents[4]/'outputs/exp2.1/transport_route10_seeds42_43_45')
job = json.loads(Path(sys.argv[1]).read_text())
out = Path(job['output_dir'])


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod); return mod


base = load('formal_transport_collector', Path(__file__).resolve().parents[2] / 'exp2.1/transport_route10/collect_data.py')
manifest = json.loads((FORMAL / 'manifest.json').read_text())
panel = np.load(FORMAL / 'material_panel_reference.npz')['parameters']
receivers = np.asarray(job['receivers'], dtype=np.int64)
n = len(receivers); pad = (-n) % 7
rows_all = np.r_[receivers, np.repeat(receivers[:1], pad)]
samples_panel = panel[rows_all]

# ---- source actions -------------------------------------------------------
_traj_cache = {}


def recorded_actions(seed, model, row):
    key = (seed, model)
    if key not in _traj_cache:
        d = np.load(FORMAL / f'seed{seed}/{model}/trajectories.npz')
        _traj_cache[key] = (d['episode_offsets'], d['row'], d['step'], d['raw_actions'])
    off, r, st, ra = _traj_cache[key]
    a, b = off[row], off[row + 1]
    assert np.all(r[a:b] == row) and np.array_equal(st[a:b], np.arange(b - a)), 'unexpected trajectory layout'
    return ra[a:b]                     # index k = action applied at decision k (index 0 is the initial state)


SRC = None
if job['mode'] == 'replay':
    sources = job['sources']; assert len(sources) == n
    SRC = [recorded_actions(*s) for s in sources]
    SRC += [SRC[0]] * pad


class ReplayPolicy:
    def __init__(self, device):
        import torch
        self.torch, self.device = torch, device
        self.lane_row = None; self.lane_step = None

    def assign(self, row_indices, lane_ids):
        if self.lane_row is None:
            self.lane_row = np.full(4096, -1, np.int64); self.lane_step = np.zeros(4096, np.int64)
        self.lane_row[lane_ids] = row_indices; self.lane_step[lane_ids] = 0

    def __call__(self, observations):
        num = observations['policy'].shape[0]
        act = np.zeros((num, 6), np.float32)
        for lane in range(num):
            row = self.lane_row[lane]
            if row < 0:
                continue
            seq = SRC[row]; k = self.lane_step[lane] + 1
            if k < len(seq):
                act[lane] = seq[k]
        self.lane_step[:num] += 1
        return self.torch.as_tensor(act, device=self.device)


replay_policy = None
original_generate = base.generate_sobol_samples


def generate(**kwargs):
    return samples_panel.copy()


base.generate_sobol_samples = generate
if job['mode'] == 'replay':
    original_select = base.select_eval_policy

    def select(runner, *, stochastic_eval, device):
        global replay_policy
        replay_policy = ReplayPolicy(device); return replay_policy
    base.select_eval_policy = select
    original_set = base._set_batch_state

    def assign(env, **kw):
        original_set(env, **kw)
        lane_ids = kw.get('lane_ids')
        if lane_ids is None:
            lane_ids = np.arange(len(kw['row_indices']))
        replay_policy.assign(np.asarray(kw['row_indices']), np.asarray(lane_ids))
    base._set_batch_state = assign

positions = {}
original_evaluate = base.evaluate_waypoint_parameter_rows


def evaluate(**kwargs):
    def observe(**kw):
        if job.get('keep_positions'):
            for lane in np.flatnonzero(kw['rows'] >= 0):
                positions.setdefault(int(kw['rows'][lane]), []).append(np.r_[kw['steps'][lane], kw['positions'][lane]])
    return original_evaluate(**kwargs, step_observer=observe)


base.evaluate_waypoint_parameter_rows = evaluate

seed = int(job['seed']); models = manifest['models'][str(seed)]
ck = models[job['model']]['path']
flag = {'replay': '--oracle', 'closed_loop': '--oracle' if job['model'] == 'oracle' else '--blind_all', 'nominal': '--blind_all'}[job['mode']]
if job['mode'] == 'nominal':
    ck = models['oracle']['path']          # full-description weights with the description input held at zero
args = [flag, ck, '--route-distance', '1.0', '--damping-rate', '100', '--redistribution-iterations', '2', '--cg-iterations', '8',
        '--num_samples', str(len(rows_all) // 7), '--num_envs', str(min(256, len(rows_all))), '--physics_mode', 'regularized_flip',
        '--mpm-grid-size', '64', '--num_waypoints', '5', '--horizon_seconds', '5', '--observation_seconds', '2', '--arrival_radius', '.03',
        '--seed', '42', '--headless', '--output_dir', str(out / 'evaluation')]
out.mkdir(parents=True, exist_ok=True)
(out / 'job.json').write_text(json.dumps(job, indent=1))
(out / 'argv.json').write_text(json.dumps(args, indent=1))
t0 = time.time()
base.main(args)
name = 'oracle' if flag == '--oracle' else 'blind_all'
d = np.load(out / f'evaluation/{name}_results.npz')
q = d['arrival_window_collection_mean'][:n] * 100
res = dict(receivers=receivers, quality_pct=q, invalid=d['invalid_episode'][:n], waypoint_mean=d['waypoint_collection_mean'][:n] * 100,
           arrival_step=d['waypoint_arrival_step'][:n], parameters=d['parameters'][:n])
if job.get('keep_positions'):
    res['positions'] = np.array([np.array(positions[i]) for i in range(n)], dtype=object)
np.savez_compressed(out / "replay_results.npz", **res)
(out / 'done.json').write_text(json.dumps(dict(elapsed_s=time.time() - t0, n=int(n), pad=int(pad))))
print('done', n, 'episodes in', round(time.time() - t0), 's')
