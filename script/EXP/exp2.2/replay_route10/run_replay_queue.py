"""Run all registered jobs, three at a time; skip jobs that already finished.

Named run_replay_queue.py (not queue.py): a file called queue.py in this directory shadows the
standard-library queue module for replay_runner.py and turned every launch into a fork bomb."""
import subprocess, sys, time, json
from pathlib import Path
R = (Path(__file__).resolve().parents[4]/'outputs/exp2.2/replay_route10')
order = ['fidelity_closed_loop_oracle', 'fidelity_closed_loop_blind_all', 'fidelity_replay_oracle',
         'partner_seed43', 'partner_seed42', 'partner_seed45', 'nominal_seed43', 'fixed_slow', 'fixed_central', 'fixed_fast']
pending = [j for j in order if not (R / 'runs' / j / 'done.json').exists()]
running = {}
(R / 'logs').mkdir(parents=True, exist_ok=True)
status = {}
while pending or running:
    while pending and len(running) < 3:
        j = pending.pop(0)
        log = open(R / 'logs' / f'{j}.log', 'w')
        running[j] = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve().parent / 'replay_runner.py'), str(R / 'jobs' / f'{j}.json')],
                                      cwd=str(Path(__file__).resolve().parents[4]), stdout=log, stderr=subprocess.STDOUT)
        status[j] = 'running'
    for j, p in list(running.items()):
        if p.poll() is not None:
            status[j] = 'done' if p.returncode == 0 and (R / 'runs' / j / 'done.json').exists() else f'failed({p.returncode})'
            del running[j]
    (R / 'queue_status.json').write_text(json.dumps(dict(status=status, pending=pending, updated=time.time()), indent=1))
    time.sleep(20)
print(json.dumps(status, indent=1))
