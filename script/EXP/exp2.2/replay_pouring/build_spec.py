"""Build replay panels/specs from the unified recorded trajectories (2026-10-14)."""
import numpy as np, json, sys, argparse
from pathlib import Path
U=(Path(__file__).resolve().parents[4]/'outputs/exp2.1/pouring_unified1792_5seed')
MP=np.load(U/'material_panel.npz')
def sequences(task,seed,model):
    d=np.load(U/f'seed{seed}/{task}/{model}/trajectories.npz')
    row=d['row'];step=d['step']
    A=np.stack([d[f'requested_action_{j}'] for j in range(6)],1) if task=='pouring' else d['raw_actions']
    seqs={}
    order=np.lexsort((step,row))
    row,step,A=row[order],step[order],A[order]
    for r in np.unique(row):
        m=(row==r)&(step>=1); s=step[m]
        assert np.array_equal(s,np.arange(1,len(s)+1)), (r,s[:5])
        seqs[int(r)]=A[m].astype(np.float32)   # seq[k] = action applied at decision k (produced poststep k+1)
    return seqs
def write(out,name,material_rows,sources,note):
    """material_rows: panel rows of the unified panel to evaluate; sources: list of (task,seed,model,source_row)."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cache={};acts=[];offs=[0]
    for (t,s,m,r) in sources:
        if (t,s,m) not in cache:cache[(t,s,m)]=sequences(t,s,m)
        a=cache[(t,s,m)][int(r)];acts.append(a);offs.append(offs[-1]+len(a))
    rows=np.asarray(material_rows,dtype=np.int64)
    np.savez(out/f'{name}_panel.npz',parameters=MP['parameters'][rows],source_row_ids=MP['source_row_ids'][rows],cohort=np.array([f'replay:{name}']*len(rows)),material_row=rows)
    np.savez(out/f'{name}_spec.npz',offsets=np.asarray(offs,dtype=np.int64),actions=np.concatenate(acts),material_row=rows,
             source_task=np.array([x[0] for x in sources]),source_seed=np.array([x[1] for x in sources]),source_model=np.array([x[2] for x in sources]),source_row=np.array([x[3] for x in sources]))
    (out/f'{name}_note.json').write_text(json.dumps(dict(name=name,n=len(rows),note=note),indent=2))
    return out
