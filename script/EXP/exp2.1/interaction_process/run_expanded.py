"""Run and monitor user-authorized quality and behavior collections."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from shared import ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--task',choices=['pouring','transport'],required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46])
    p.add_argument('--num-envs',type=int,default=64)
    p.add_argument('--timeout',type=float,default=2400)
    p.add_argument('--particle-stride',type=int,default=0)
    a=p.parse_args();a.root=a.root.resolve()
    logs=a.root/'logs';logs.mkdir(exist_ok=True)
    receipts=[];python=sys.executable
    for seed in a.seeds:
        output=a.root/f'seed{seed}'/a.task
        if output.exists():raise FileExistsError(output)
        log=logs/f'{a.task}_seed{seed}.log'
        entry='collect_dynamic_pouring.py' if a.task=='pouring' else 'collect.py'
        task_args=['--scheduler','dynamic'] if a.task=='pouring' else ['--task',a.task]
        cmd=[python,'-u',str(ROOT/'script/EXP/exp2.1/interaction_process'/entry),
             *task_args,'--panel',str(a.root/'material_panel.npz'),
             '--model-manifest',str(a.root/f'model_seed{seed}.json'),
             '--output-dir',str(output),'--num-envs',str(a.num_envs),
             '--seed','42','--no-scenes','--snapshot-stride','1000','--particle-stride',str(a.particle_stride)]
        started=time.time()
        with log.open('w') as f:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            print(json.dumps(dict(event='started',task=a.task,training_seed=seed,pid=proc.pid,log=str(log))),flush=True)
            while proc.poll() is None:
                elapsed=time.time()-started
                if elapsed>a.timeout:
                    print(json.dumps(dict(event='hard_timeout',pid=proc.pid,elapsed=elapsed)),flush=True)
                    proc.terminate()
                    try:proc.wait(15)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                    raise TimeoutError(cmd)
                time.sleep(10)
                print(json.dumps(dict(event='alive',task=a.task,training_seed=seed,pid=proc.pid,elapsed_s=round(time.time()-started),log_bytes=log.stat().st_size)),flush=True)
        receipt=dict(command=cmd,pid=proc.pid,returncode=proc.returncode,elapsed_s=time.time()-started,log=str(log))
        receipts.append(receipt)
        (a.root/f'{a.task}_run_receipt.json').write_text(json.dumps(receipts,indent=2)+'\n')
        if proc.returncode:raise RuntimeError(f'Run failed; retained log and partial output: {log}')
        print(json.dumps(dict(event='completed',task=a.task,training_seed=seed,elapsed_s=round(receipt['elapsed_s']))),flush=True)

if __name__=='__main__':main()
