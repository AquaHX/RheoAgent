"""Exploratory C5 parameter interventions with particle-level read-only probes.

Run closed-loop first, then optionally replay each policy's C5 actions at the
same initial states for every intervened material. No original results change.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "source"))
from rheo.taichi_compat import ti


@ti.data_oriented
class ParticleProbe:
    def __init__(self, env):
        from rheo.meshes import Region
        from rheo.region_manager import RegionManager
        self.mesh = env.agent.effectors[0].mesh
        self.target = env.region_manager.region
        self.bowl = RegionManager.from_region(Region(
            num_envs=env.num_envs, file="bowl_close.obj", material="REGION",
            pos=(0.,0.,0.), scale=env.cfg.actions.mesh_scale,
            sdf_res=128, sdf_cell_size=.001, visual=False), env.num_envs)

    @ti.kernel
    def geometry(self, x: ti.types.ndarray(), used: ti.types.ndarray(),
                 result: ti.types.ndarray()):
        for e,p in ti.ndrange(x.shape[0],x.shape[1]):
            if used[e,p]>0:
                point=ti.Vector([x[e,p,0],x[e,p,1],x[e,p,2]])
                result[e,p,0]=self.target.sdf(e,point)
                result[e,p,1]=self.bowl.region.sdf(e,point)
                result[e,p,2]=self.mesh.sdf(e,point)


class Recorder:
    def __init__(self, env, out, label, total):
        self.out,self.label,self.total=out,label,total
        self.probe=ParticleProbe(env.unwrapped)
        self.records=[];self.snapshots=[];self.action_records=[]

    def __call__(self, *,env,rows,steps,waypoints,holding,hold_complete,
                 actions,positions,targets):
        import torch
        u=env.unwrapped
        state=u.taichi_env.simulator.get_rl_state(device="cuda")
        x,used=state["x"].contiguous(),state["used"].to(torch.int32).contiguous()
        v=state["v"]
        self.probe.bowl.set_positions(None,positions)
        geom=torch.full((*used.shape,3),float("nan"),device=x.device)
        self.probe.geometry(x,used,geom)
        active=used>0
        in_target=active&(geom[...,0]<=0)
        in_bowl=active&(geom[...,1]<=0)
        outside=active&~in_target
        spilled=active&(x[...,1]<float(u.cfg.task.spill_height_threshold))
        ckpt=u.agent.effectors[0].get_ckpt(env_ids=None,device="cuda")
        relative=torch.linalg.vector_norm(v-ckpt["v"][:,None,:],dim=-1)
        counts={"active":active.sum(1),"target":in_target.sum(1),
                "bowl":in_bowl.sum(1),"outside_target_in_bowl":(outside&in_bowl).sum(1),
                "outside_target_outside_bowl_below_spill":(outside&~in_bowl&spilled).sum(1),
                "outside_target_outside_bowl_above_spill":(outside&~in_bowl&~spilled).sum(1)}
        # Spatial association and instantaneous relative speed are proxies;
        # neither alone establishes adhesion or tracks material residence.
        for width in [.5,1.,1.5]:
            near=active&(geom[...,2].abs()<=width/64)
            counts[f"outside_target_nearwall_{width:g}dx"]=(outside&in_bowl&near).sum(1)
            counts[f"outside_target_nearwall_slow_{width:g}dx"]=(outside&in_bowl&near&(relative<.02)).sum(1)
        count_np={k:t.cpu().numpy() for k,t in counts.items()}
        action_np=actions.detach().cpu().numpy()
        for lane in np.flatnonzero(rows>=0):
            record=dict(row=int(rows[lane]),step=int(steps[lane]),waypoint=int(waypoints[lane]),
                        holding=bool(holding[lane]),hold_complete=bool(hold_complete[lane]),
                        **{k:int(a[lane]) for k,a in count_np.items()})
            for j,axis in enumerate("xyz"):
                record[f"bowl_{axis}"]=float(positions[lane,j])
                record[f"target_{axis}"]=float(targets[lane,j])
            self.records.append(record)
            self.action_records.append((int(rows[lane]),int(steps[lane])-1,action_np[lane].copy()))
        for lane in np.flatnonzero(hold_complete):
            self.snapshots.append(dict(row=int(rows[lane]),waypoint=int(waypoints[lane]),
                x=x[lane].cpu().numpy(),v=v[lane].cpu().numpy(),used=used[lane].cpu().numpy(),
                sdf=geom[lane].cpu().numpy(),bowl=positions[lane].copy()))

    def save(self):
        import pandas as pd
        pd.DataFrame(self.records).to_csv(self.out/f"{self.label}_particle_diagnostics.csv",index=False)
        nsteps=max(s for _,s,_ in self.action_records)+1
        actions=np.full((nsteps,self.total,6),np.nan,dtype=np.float32)
        for row,step,value in self.action_records:actions[step,row]=value
        np.savez_compressed(self.out/f"{self.label}_actions.npz",actions=actions)
        if self.snapshots:
            np.savez_compressed(self.out/f"{self.label}_particles.npz",
                                **{k:np.stack([r[k] for r in self.snapshots]) for k in self.snapshots[0]})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--repeats",type=int,default=8)
    p.add_argument("--replay-from",type=Path)
    args=p.parse_args()
    if args.output_dir.exists():raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    with np.load(ROOT/"outputs/exp2_1_initial_states/material_panel.npz") as d:
        c5=d["parameters"][4].copy();c7=d["parameters"][6].copy();names=d["parameter_names"]
    conditions=[];labels=[]
    # Baseline is index zero for paired action replay. The remaining grid is
    # fixed before running, including zero yield and the C7 slip coordinate.
    for slip in [c5[4],c7[4]]:
        for stress in [c5[2],100.,50.,0.]:
            row=c5.copy();row[2]=stress;row[4]=slip
            conditions.append(row);labels.append(f"yield={stress:.6g},slip={slip:.6g}")
    conditions.append(c7);labels.append("C7 reference (K and slip differ)")
    panel=args.output_dir/"intervention_panel.npz"
    np.savez_compressed(panel,parameters=conditions,parameter_names=names)
    (args.output_dir/"design.json").write_text(json.dumps(dict(
        labels=labels,repeats=args.repeats,initial_state_seed=31415,
        selection="exploratory follow-up to C5 failure; not prospective confirmation",
        mode="C5-action replay" if args.replay_from else "closed-loop matched description",
        hypotheses=["yield-dependent material response", "wall proximity with low relative speed",
                    "spillage", "target-region / moving-container geometric mismatch"],
        nearwall_bands_m=[.5/64,1/64,1.5/64],slow_relative_speed_mps=.02,
        caveat="Near-wall occupancy is not itself adhesion. Particle redistribution prevents Lagrangian residence inference."
    ),indent=2)+"\n")
    path=ROOT/"script/EXP/exp2.1/transport/snapshot21/collect_data.py"
    spec=importlib.util.spec_from_file_location("c5_base_collector",path)
    base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
    original=base.evaluate_waypoint_parameter_rows
    def evaluate(**kw):
        label=kw["description"]
        recorder=Recorder(kw["env"],args.output_dir,label,len(kw["samples"]))
        if args.replay_from:
            import torch
            with np.load(args.replay_from/f"{label}_actions.npz") as d:recorded=d["actions"]
            nconditions=len(conditions)
            # One lane per row; each state uses its own baseline C5 action tape.
            if kw["env"].unwrapped.num_envs!=len(kw["samples"]):raise ValueError("Replay requires one lane per row")
            state_id=np.arange(len(kw["samples"]))//nconditions
            source_rows=state_id*nconditions
            index=[0]
            def replay(obs):
                step=index[0];index[0]+=1
                a=recorded[step,source_rows] if step<len(recorded) else np.zeros((len(source_rows),6),np.float32)
                return torch.as_tensor(np.nan_to_num(a),device="cuda")
            kw["policy"]=replay
        result=original(**kw,step_observer=recorder)
        recorder.save()
        return result
    base.evaluate_waypoint_parameter_rows=evaluate
    collector_args=base.parse_args([
        "--oracle",str(ROOT/"logs/rsl_rl/transport_M0/2026-09-14_22-02-02/model_500.pt"),
        "--blind_all",str(ROOT/"logs/rsl_rl/transport_M6/2026-09-14_22-02-01/model_500.pt"),
        "--material-panel",str(panel),"--initial-state-repeats",str(args.repeats),
        "--num_envs",str(len(conditions)*args.repeats),"--mpm-grid-size","64",
        "--physics_mode","regularized_flip","--headless",
        "--output_dir",str(args.output_dir/"evaluation")])
    base.run_collection(collector_args)


if __name__=="__main__":main()
