"""Evaluate the route-10 seed-43 transporting pair on a fixed material panel (Results 2.3 deployment maps).

Physics and route settings are those of transport_formal_route10_damp100_reg2_cg8_3seed_20261022.
The Saltelli generator of the formal collector is replaced by the panel rows (one row per group).
usage: run_transport_panel.py PANEL.npz OUTPUT_DIR SEED NUM_ENVS
"""
from pathlib import Path
import importlib.util, sys, json, hashlib, time
import numpy as np
def _find(root, tail):
    """Files under root ending in tail (a relative path); follows symbolic links, unlike Path.glob."""
    import os
    tail = Path(tail).parts
    return sorted(Path(d) / tail[-1] for d, _, files in os.walk(root, followlinks=True)
                  if tail[-1] in files and Path(d).parts[-(len(tail) - 1):] == tail[:-1])


HERE = Path(__file__).resolve().parent
FORMAL = (Path(__file__).resolve().parents[4]/'outputs/exp2.1/transport_route10_seeds42_43_45')
panel_path, out, seed, num_envs = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
models = json.loads((FORMAL / 'manifest.json').read_text())['models']['43']
LOGS = Path(__file__).resolve().parents[4] / 'logs/rsl_rl'
for item in models.values():
    path = Path(item['path'])
    if not path.is_file():   # 模型已移到 logs/rsl_rl/paper/...；按 <exp>/<run>/<file> 查找
        hits = _find(LOGS, Path(*path.parts[-3:]))
        assert len(hits) == 1, f'{path}: {len(hits)} candidates'
        item['path'] = str(hits[0])
    assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest() == item['sha256']
spec = importlib.util.spec_from_file_location('transport_collect_route10', HERE / 'transport_collect_route10.py')
base = importlib.util.module_from_spec(spec); sys.modules[spec.name] = base; spec.loader.exec_module(base)
panel = np.load(panel_path)['parameters'].astype(np.float64)
base.ROWS_PER_SALTELLI_GROUP = 1
base.generate_sobol_samples = lambda **kw: panel.copy()
out.mkdir(parents=True, exist_ok=True)
(out / 'invocation.json').write_text(json.dumps(dict(panel=str(panel_path), panel_sha256=hashlib.sha256(panel_path.read_bytes()).hexdigest(),
    rows=len(panel), seed=seed, num_envs=num_envs, models=models, started_unix=time.time()), indent=2) + '\n')
args = ['--oracle', models['oracle']['path'], '--blind_all', models['blind_all']['path'], '--route-distance', '1.0', '--damping-rate', '100',
        '--redistribution-iterations', '2', '--cg-iterations', '8', '--num_samples', str(len(panel)), '--num_envs', str(num_envs),
        '--physics_mode', 'regularized_flip', '--mpm-grid-size', '64', '--num_waypoints', '5', '--horizon_seconds', '5',
        '--observation_seconds', '2', '--arrival_radius', '.03', '--seed', str(seed), '--headless', '--output_dir', str(out / 'evaluation')]
base.main(args)
(out / 'COMPLETE').write_text(json.dumps(dict(finished_unix=time.time())) + '\n')
