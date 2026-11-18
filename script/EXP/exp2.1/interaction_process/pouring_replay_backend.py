"""Pouring replay backend (rewritten 2026-11-12; the 2026-10-14 file was lost, its rule is recorded in the metadata of
outputs/exp2.2/replay_fixed_motion_E0_E4).

Identical to pouring_dynamic_backend.py except for the action source: each panel row replays a recorded sequence of
normalized actions (the requested_action_0..5 of a unified 1,792-row run, built by script/EXP/exp2.2/replay_pouring/
build_spec.py) instead of policy(obs). Rule: action k of the row is applied at row-local decision k; after the sequence
ends the command is zero; native termination, reset, scheduling, initialization and recording are unchanged. The
checkpoint is still loaded so that the observation layout (and the zero material block of blind_all) is checked as in
the dynamic collector; its output is not used.
"""
"""Candidate dynamic-lane pouring collector, derived from the static backend.

Uses the exact native env.step/hooks/termination and selected-lane material
setters. Fresh-lane initialization explicitly restores zero cup v/w and syncs
latest_pos; native pose-only resets otherwise retain terminal velocity caches.
This initialization correction is declared, not claimed as historical replay.
Validate mixed-duration small cases before collecting a formal replacement.
Static source SHA256: 443fa35f2a5365da9537022869e03f33d8a24a0745168437bcd9259c815f00a8
"""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import torch
from shared import ROOT, resolve_models, SceneCapture, NoSceneCapture, sha256


def load_base():
    path = ROOT / 'script/EXP/exp2.1/pouring/trajectory_analysis/collect_trajectories.py'
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location('pour_trajectory_base',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


def load_native_scheduler():
    path=ROOT/'script/EXP/exp2.1/pouring/collect_data.py'
    spec=importlib.util.spec_from_file_location('pour_native_dynamic_helpers',path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def initialize_fresh_lanes(wrapped,lane_ids):
    """Explicit fixed cup velocities/caches; no dynamics step or other-lane edit."""
    env=wrapped.unwrapped
    lane_ids=np.asarray(lane_ids,dtype=np.int32)
    env.reset(env_ids=lane_ids.tolist())
    ids_t=torch.as_tensor(lane_ids,dtype=torch.long,device=env.device)
    wrapped.episode_length_buf[ids_t]=0
    wrapped._cur_reward_sums[ids_t]=0
    for accumulated in wrapped._cur_term_sums.values():
        accumulated[ids_t]=0
    effector=env.agent.effectors[0]
    ckpt=effector.get_ckpt(env_ids=lane_ids,device='cuda')
    ckpt['v']=torch.zeros_like(ckpt['v'])
    ckpt['w']=torch.zeros_like(ckpt['w'])
    effector.set_ckpt(ckpt,env_ids=lane_ids)
    if hasattr(effector,'update_latest_pos'):effector.update_latest_pos(lane_ids)
    else:effector._update_latest_pos_kernel(lane_ids)
    ids_t=torch.as_tensor(lane_ids,dtype=torch.long,device=env.device)
    assert torch.count_nonzero(env._env_step_counters[ids_t])==0
    assert torch.count_nonzero(wrapped.episode_length_buf[ids_t])==0
    if env._last_actions_tensor is not None:
        assert torch.count_nonzero(env._last_actions_tensor[ids_t])==0
    env._cached_rl_state=None


def capture_isolation_state(wrapped,lane_ids):
    """Small-test audit of the full evolving particle and cup state on peers."""
    env=wrapped.unwrapped
    lane_ids=np.asarray(lane_ids,dtype=np.int32)
    simulator=env.taichi_env.simulator
    effector=env.agent.effectors[0]
    state={f'particle_{key}':np.array(value,copy=True) for key,value in simulator.readframe(env_ids=lane_ids).items()}
    state.update({f'cup_{key}':value.detach().cpu().numpy().copy() for key,value in effector.get_ckpt(env_ids=lane_ids,device='cpu').items()})
    ids_t=torch.as_tensor(lane_ids,dtype=torch.long,device=env.device)
    state['latest_pos']=effector.get_latest_pos(device='cpu').numpy()[lane_ids].copy()
    state['env_clock']=env._env_step_counters[ids_t].detach().cpu().numpy().copy()
    state['wrapper_clock']=wrapped.episode_length_buf[ids_t].detach().cpu().numpy().copy()
    state['physics_observation']=env._get_physics_params()[ids_t].detach().cpu().numpy().copy()
    if env._last_actions_tensor is not None:state['last_actions']=env._last_actions_tensor[ids_t].detach().cpu().numpy().copy()
    if env._pour_over_counters_tensor is not None:state['pour_over_counters']=env._pour_over_counters_tensor[ids_t].detach().cpu().numpy().copy()
    for key in ['mu_per_env','mass_scale_per_env','yield_stress_per_env','flow_index_per_env','use_per_env_params','slip_length_per_env','implicit_solve_per_env']:
        if hasattr(simulator,key):state['physics_'+key]=getattr(simulator,key).to_numpy()[lane_ids].copy()
    return state


def assert_isolation(before,after):
    assert set(before)==set(after)
    for key in before:np.testing.assert_array_equal(before[key],after[key],err_msg=f'Fresh-lane assignment modified another active lane: {key}')


def particle_response_summary(x,v,active,pos,vel,omega,quat,target,inside_source,expected_count):
    """Keep native invalid/sanitized states observable until the done hook.

    A changed active count is not measured zero collection. Its ratios and
    material response remain unavailable; a valid native termination must
    subsequently reject this state. Integer raw partition counts are retained.
    """
    count=int(active.sum())
    receiver=target&active
    source=inside_source&active&~receiver
    other=active&~(inside_source|receiver)
    available=count==expected_count and count>0
    centroid=x[active].mean(0) if count else np.full(3,np.nan)
    if available:
        relative=v-vel-np.cross(omega,x-pos)
        rspeed=np.linalg.norm(relative[active],axis=1)
        response=dict(quality_pct=100*receiver.sum()/count,source_pct=100*source.sum()/count,
            other_pct=100*other.sum()/count,relative_speed_rms_mps=float(np.sqrt(np.mean(rspeed**2))),
            relative_speed_max_mps=float(rspeed.max()),particle_vertical_std_m=float(x[active,1].std()))
    else:
        response={key:float('nan') for key in ['quality_pct','source_pct','other_pct',
            'relative_speed_rms_mps','relative_speed_max_mps','particle_vertical_std_m']}
    return dict(active=count,target=int(receiver.sum()),source=int(source.sum()),other=int(other.sum()),
        particle_count_changed=count!=expected_count,**response),centroid


def run(args):
    # Freeze provenance before imports/collection: an end-of-run file digest
    # can falsely attribute already-loaded code to a later filesystem version.
    source_paths=[Path(__file__),Path(__file__).with_name('collect_replay.py'),Path(__file__).with_name('pouring_dynamic_backend.py'),
        ROOT/'script/EXP/exp2.1/pouring/collect_data.py',
        ROOT/'script/EXP/exp2.1/pouring/trajectory_analysis/collect_trajectories.py',
        ROOT/'source/rheo/env_base.py',ROOT/'source/rheo/effectors/effector.py']
    start_source_hashes={str(path.resolve()):sha256(path) for path in source_paths}
    start_panel_hash=sha256(Path(args.panel))
    base=load_base()
    scheduler_base=load_native_scheduler()
    import gymnasium as gym
    from rsl_rl.runners import OnPolicyRunner
    from rheo import init_taichi
    from rheo.taichi_compat import ti
    from rheo.utils.misc import set_headless_mode, set_random_seed
    from rheo.utils.geom import transform_by_quat_np
    import rheo_env
    from rheo_env.rsl_rl_wrapper import RslRlVecEnvWrapper
    from rheo_env.pouring.agents.rsl_rl_ppo_cfg import PouringPPORunnerCfg, RslRlPpoActorCriticCfg
    from rheo_env.pouring.models import VisualActorCritic
    from rheo_env.pouring.pouring_env_cfg import PouringEnvCfg

    # SDF probe is read-only; it uses precisely the task's existing target.
    @ti.data_oriented
    class TargetProbe:
        def __init__(self,env): self.region=env.region_manager.region
        @ti.kernel
        def classify(self,x:ti.types.ndarray(),used:ti.types.ndarray(),inside:ti.types.ndarray()):
            for e,p in ti.ndrange(x.shape[0],x.shape[1]):
                if used[e,p]>0:
                    point=ti.Vector([x[e,p,0],x[e,p,1],x[e,p,2]])
                    inside[e,p]=self.region.sdf(e,point)<=0

    with np.load(args.panel) as d:
        parameters=d['parameters'];ids=d['source_row_ids'];cohorts=d['cohort']
    if args.limit:
        parameters,ids,cohorts=parameters[:args.limit],ids[:args.limit],cohorts[:args.limit]
    spec_path=Path(args.replay_spec);spec_hash=sha256(spec_path)
    with np.load(spec_path) as d:
        spec_offsets=d['offsets'].astype(np.int64);spec_actions=d['actions'].astype(np.float32);spec_rows=d['material_row']
    with np.load(args.panel) as d:
        panel_rows=d['material_row'] if 'material_row' in d.files else None
    if args.limit:
        spec_offsets=spec_offsets[:args.limit+1];spec_rows=spec_rows[:args.limit]
        panel_rows=None if panel_rows is None else panel_rows[:args.limit]
    if len(spec_offsets)-1!=len(parameters):raise ValueError('replay spec and panel have different row counts')
    if panel_rows is not None and not np.array_equal(panel_rows,spec_rows):raise ValueError('replay spec rows differ from panel rows')
    if spec_actions.ndim!=2 or spec_actions.shape[1]!=6:raise ValueError('replay actions must be (n, 6)')
    num_envs=min(args.num_envs,len(parameters))
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    models=resolve_models('pouring',getattr(args,'model_manifest',None))
    if getattr(args,'model',None):models={args.model:models[args.model]}
    for label,checkpoint in models.items():
        if (out/label).exists(): raise FileExistsError(out/label)
        checkpoint_hash=sha256(checkpoint)
        set_random_seed(args.seed);set_headless_mode(True)
        # The project keeps a Python guard in addition to Taichi's runtime.
        # Reset both when constructing the second checkpoint environment.
        ti.reset()
        import rheo.taichi_env as taichi_env_module
        taichi_env_module._TAICHI_INITIALIZED=False
        init_taichi(num_envs=num_envs)
        cfg=PouringEnvCfg()
        cfg.domain_randomization.sampling_method='fixed'
        cfg.actions.randomize_agent_pos=False;cfg.scene.randomize_target_pos=False
        cfg.observations.policy.include_physics_params=label=='oracle'
        cfg.observations.policy.exclude_physics_params=[]
        wrapped=RslRlVecEnvWrapper(gym.make('Pouring-v0',num_envs=num_envs,seed=args.seed,
                                           device='cuda',material='WATER',render_mode=None,cfg=cfg))
        env=wrapped.unwrapped
        env._cache_done_collection_rates_enabled=True
        max_steps=cfg.max_episode_length//cfg.decimation
        control_dt=float(env.taichi_env.simulator.dt)*int(env.taichi_env.simulator.n_substeps)*cfg.decimation
        runner_cfg=PouringPPORunnerCfg(seed=args.seed,device='cuda',num_steps_per_env=max_steps)
        runner_cfg.policy=RslRlPpoActorCriticCfg(physics_dim=5,physics_feature_dim=64,use_film=False)
        training=runner_cfg.to_dict();training['policy']['class_name']=VisualActorCritic
        runner=OnPolicyRunner(wrapped,training,log_dir=None,device='cuda');runner.load(str(checkpoint))
        policy=runner.get_inference_policy(device='cuda')
        probe=TargetProbe(env)
        scene=(NoSceneCapture if getattr(args,'no_scenes',False) else SceneCapture)(wrapped,out,'pouring',label)
        records=[];episodes=[];initial=[];decision_records=[];particle_snapshots={}
        done=np.ones(num_envs,dtype=bool);lane_rows=np.full(num_envs,-1,dtype=int)
        last_records={};initial_count=np.zeros(num_envs,dtype=int)
        pending_count_change=np.zeros(num_envs,dtype=bool)

        def save_particles(lane,row,step,event,x,used,v,pos,quat):
            if not getattr(args,'particle_stride',0):return
            key=(int(row),int(step))
            if key in particle_snapshots:
                if event not in particle_snapshots[key]['event']:
                    particle_snapshots[key]['event']+='+'+event
                return
            particle_snapshots[key]=dict(row=int(row),source_row_id=int(ids[row]),step=int(step),
                time_s=step*control_dt,event=event,x=x[lane].copy(),v=v[lane].copy(),
                used=used[lane].astype(np.int32),bodypos=pos[lane].copy(),quat=quat[lane].copy())

        def observe(step_override=None,lane_subset=None):
            state=env._cached_rl_state or env.taichi_env.simulator.get_rl_state(device='cuda')
            x_t=state['x'].contiguous();used_t=state['used'].to(torch.int32).contiguous()
            inside=torch.zeros_like(used_t,dtype=torch.int32);probe.classify(x_t,used_t,inside)
            x=x_t.cpu().numpy();used=used_t.cpu().numpy()>0;v=state['v'].cpu().numpy()
            target=inside.cpu().numpy()>0
            pos,quat,vel,omega=base.capture_agent_state(wrapped)
            actions=env._last_actions_tensor.cpu().numpy() if step_override is None else np.zeros((num_envs,6))
            requested=current_actions if step_override is None else np.zeros((num_envs,6))
            active_lanes=np.flatnonzero((lane_rows>=0)&~done)
            if lane_subset is not None:
                active_lanes=np.intersect1d(active_lanes,np.asarray(lane_subset,dtype=np.int64))
            initial_frame=env.taichi_env.simulator.readframe(env_ids=active_lanes) if step_override==0 else None
            initial_latest=env.agent.effectors[0].get_latest_pos(device='cpu').numpy() if step_override==0 else None
            for subset_index,lane in enumerate(active_lanes):
                row=int(lane_rows[lane]);step=int(env._env_step_counters[lane]) if step_override is None else step_override
                active=used[lane];count=int(active.sum())
                if step==0:
                    if count<=0:raise RuntimeError(f'Fresh initialization has no active particles: row={row}')
                    initial_count[lane]=count
                pending_count_change[lane]|=count!=initial_count[lane]
                inverse=quat[lane].copy();inverse[1:]*=-1
                local=transform_by_quat_np(x[lane]-pos[lane],inverse)
                source=env.taichi_env.simulator.kinematic_boundary.inside_fitted_cavity_np(local)
                response,centroid=particle_response_summary(x[lane],v[lane],active,pos[lane],vel[lane],
                    omega[lane],quat[lane],target[lane],source,initial_count[lane])
                rec=dict(row=row,source_row_id=int(ids[row]),cohort=str(cohorts[row]),step=step,time_s=step*control_dt,
                         **response,terminal=False,terminated=False,truncated=False,invalid=False)
                for key,values in [('pos',pos[lane]),('vel',vel[lane]),('omega',omega[lane]),('centroid',centroid)]:
                    for j,axis in enumerate('xyz'):rec[f'{key}_{axis}']=float(values[j])
                for j,axis in enumerate('wxyz'):rec[f'quat_{axis}']=float(quat[lane,j])
                for j in range(6):
                    rec[f'action_{j}']=float(actions[lane,j]);rec[f'requested_action_{j}']=float(requested[lane,j])
                records.append(rec);last_records[lane]=rec
                if step>0 and getattr(args,'record_observations',False):
                    decision_records.append(dict(row=row,step=step,observation=current_observation[lane].copy()))
                if step==0 or step%args.snapshot_stride==0:
                    scene.capture(lane,row,step,step*control_dt,'initial' if step==0 else 'clock')
                if step==0:
                    particle_v=initial_frame['v'][subset_index].copy()
                    particle_C=initial_frame['C'][subset_index].copy()
                    particle_F=initial_frame['F'][subset_index].copy()
                    np.testing.assert_array_equal(particle_v[active],np.zeros_like(particle_v[active]))
                    np.testing.assert_array_equal(particle_C[active],np.zeros_like(particle_C[active]))
                    np.testing.assert_array_equal(particle_F[active],np.broadcast_to(np.eye(3,dtype=particle_F.dtype),particle_F[active].shape))
                    np.testing.assert_array_equal(vel[lane],np.zeros_like(vel[lane]))
                    np.testing.assert_array_equal(omega[lane],np.zeros_like(omega[lane]))
                    np.testing.assert_array_equal(initial_latest[lane],pos[lane])
                    initial.append(dict(row=row,x=x[lane].copy(),used=active.astype(np.int32),pos=pos[lane].copy(),quat=quat[lane].copy(),cup_vel=vel[lane].copy(),omega=omega[lane].copy(),latest_pos=initial_latest[lane].copy(),particle_v=particle_v,particle_C=particle_C,particle_F=particle_F))
                particle_stride=getattr(args,'particle_stride',0)
                if particle_stride and (step==0 or step%particle_stride==0):
                    save_particles(lane,row,step,'initial' if step==0 else 'periodic',x,used,v,pos,quat)

        original_update=env._on_step_update
        original_pre=env._on_step_pre_reset
        def update():
            original_update();observe()
        def pre_reset(done_env_ids,done_mask,invalid_env_mask=None):
            for lane in done_env_ids:
                if lane_rows[lane]<0 or done[lane]: continue
                rec=last_records[lane];rec['terminal']=True
                rec['terminated']=bool(env._terminated_buffer[lane]);rec['truncated']=bool(env._truncated_buffer[lane])
                rec['invalid']=bool(invalid_env_mask[lane]) if invalid_env_mask is not None else False
                if pending_count_change[lane] and not rec['invalid']:
                    raise RuntimeError(f'Native valid episode changed particle count: row={rec["row"]}')
                scene.capture(lane,int(lane_rows[lane]),rec['step'],rec['time_s'],'terminal')
                if getattr(args,'particle_stride',0):
                    state=env._cached_rl_state or env.taichi_env.simulator.get_rl_state(device='cuda')
                    pos,quat,_,_=base.capture_agent_state(wrapped)
                    save_particles(lane,int(lane_rows[lane]),rec['step'],'terminal',
                        state['x'].cpu().numpy(),state['used'].cpu().numpy()>0,
                        state['v'].cpu().numpy(),pos,quat)
                episodes.append(dict(row=rec['row'],source_row_id=rec['source_row_id'],cohort=rec['cohort'],
                                     quality_pct=rec['quality_pct'],steps=rec['step'],duration_s=rec['time_s'],
                                     source_pct=rec['source_pct'],other_pct=rec['other_pct'],
                                     terminated=rec['terminated'],truncated=rec['truncated'],invalid=rec['invalid']))
                done[lane]=True
            original_pre(done_env_ids,done_mask,invalid_env_mask)
        env._on_step_update=update;env._on_step_pre_reset=pre_reset
        current_actions=np.zeros((num_envs,6),dtype=np.float32)
        replay_lengths=np.diff(spec_offsets)
        def replay_actions(active_mask,device):
            """Recorded normalized action of each active lane at its row-local decision; zero after the sequence ends."""
            counters=env._env_step_counters.detach().cpu().numpy()
            chosen=np.zeros((num_envs,6),dtype=np.float32)
            for lane in np.flatnonzero(active_mask):
                row=int(lane_rows[lane]);k=int(counters[lane])
                if k<replay_lengths[row]:chosen[lane]=spec_actions[spec_offsets[row]+k]
            return torch.as_tensor(chosen,device=device)
        # Native env.step owns partial reset. The pre-reset hook captures the
        # old row and marks it complete; reassignment occurs only after step
        # has returned its newly reset lane observations.
        next_row=0
        completed_rows=0
        outer_steps=0
        assignment_log=[]
        isolation_log=[]
        def assign_waiting(candidate_lanes):
            nonlocal next_row
            candidates=np.asarray(candidate_lanes,dtype=np.int64)
            available=min(len(candidates),len(parameters)-next_row)
            if available<=0:return np.empty(0,dtype=np.int64)
            selected=candidates[:available]
            rows=np.arange(next_row,next_row+available,dtype=np.int64)
            assert np.all(done[selected])
            peers=np.flatnonzero((lane_rows>=0)&~done)
            isolation_before=capture_isolation_state(wrapped,peers) if getattr(args,'audit_lane_isolation',False) and len(peers) else None
            initialize_fresh_lanes(wrapped,selected)
            scheduler_base.set_physics_params_for_lanes(wrapped,selected,parameters[rows])
            if isolation_before is not None:
                isolation_after=capture_isolation_state(wrapped,peers)
                assert_isolation(isolation_before,isolation_after)
                isolation_log.append(dict(outer_step=outer_steps,assigned_rows=rows.tolist(),assigned_lanes=selected.tolist(),active_peer_lanes=peers.tolist(),checked_arrays=list(isolation_before),status='BITWISE_UNCHANGED'))
            for lane,row in zip(selected,rows):
                lane_rows[lane]=row
                done[lane]=False
                pending_count_change[lane]=False
                last_records.pop(int(lane),None)
                assignment_log.append(dict(row=int(row),source_row_id=int(ids[row]),lane=int(lane),outer_step=int(outer_steps)))
            next_row+=available
            return selected

        with torch.no_grad():
            wrapped.reset()
            first_lanes=assign_waiting(np.arange(num_envs,dtype=np.int64))
            obs=wrapped.get_observations()
            assert obs['policy'].shape[-1]==5018
            if label=='blind_all':assert torch.count_nonzero(obs['policy'][:,-5:])==0
            observe(step_override=0,lane_subset=first_lanes)
            while np.any((lane_rows>=0)&~done):
                active_before=(lane_rows>=0)&~done
                coordinate=getattr(args,'descriptor_coordinate',None)
                if coordinate:
                    clock=env._env_step_counters.detach().cpu().numpy()*control_dt
                    begin,end=args.descriptor_window
                    mask=active_before&(clock>=begin)&(clock<end)
                    if mask.any():
                        obs=obs.clone()
                        index=['rho','K','yield_stress','flow_index','slip_length'].index(coordinate)
                        obs['policy'][torch.as_tensor(mask,device=obs['policy'].device),-5+index]=args.descriptor_normalized_value
                if getattr(args,'record_observations',False):
                    current_observation=obs['policy'].detach().cpu().numpy().copy()
                actions=replay_actions(active_before,obs['policy'].device)
                actions[torch.as_tensor(~active_before,device=actions.device)]=0
                current_actions=actions.detach().cpu().numpy().copy()
                obs,reward,dones,extras=wrapped.step(actions)
                outer_steps+=1
                finished=np.flatnonzero(active_before&done)
                done_return=dones.detach().cpu().numpy().astype(bool)
                assert np.array_equal(done_return[active_before],done[active_before]), 'Native terminal return and pre-reset hook disagree'
                still_active=(lane_rows>=0)&~done
                counters=env._env_step_counters.detach().cpu().numpy()
                if np.any(still_active&(counters>=max_steps)):
                    raise RuntimeError('Native active lane exceeded its per-episode horizon without terminal capture')
                completed_rows+=len(finished)
                lane_rows[finished]=-1
                if getattr(args,'scheduler','dynamic')=='static':
                    candidates=np.flatnonzero((lane_rows<0)&done) if not np.any((lane_rows>=0)&~done) else np.empty(0,dtype=np.int64)
                else:candidates=finished
                new_lanes=assign_waiting(candidates)
                if len(new_lanes):
                    # Full refresh is necessary: the declared fixed initializer
                    # changes v/w and latest_pos, beyond the five physics tails.
                    refreshed=wrapped.get_observations()
                    selected_t=torch.as_tensor(new_lanes,dtype=torch.long,device=obs['policy'].device)
                    for key in refreshed.keys():
                        obs[key][selected_t]=refreshed[key][selected_t]
                    if label=='blind_all':assert torch.count_nonzero(obs['policy'][selected_t,-5:])==0
                    observe(step_override=0,lane_subset=new_lanes)
                if outer_steps%50==0 or completed_rows==len(parameters):
                    print(f'[pouring/{label}/replay] global_step={outer_steps} completed={completed_rows}/{len(parameters)} assigned={next_row} active={int(((lane_rows>=0)&~done).sum())}',flush=True)
            assert next_row==len(parameters) and completed_rows==len(parameters)
            assert len(episodes)==len(parameters)
            assert len({e['row'] for e in episodes})==len(parameters)
            assert len(initial)==len(parameters)
        initial.sort(key=lambda record:record['row'])
        import pandas as pd
        df=pd.DataFrame(records).sort_values(['row','step']);ep=pd.DataFrame(episodes).sort_values('row')
        df.to_csv(out/label/'process.csv',index=False);ep.to_csv(out/label/'episodes.csv',index=False)
        if decision_records:
            np.savez_compressed(out/label/'decision_observations.npz',
                **{key:np.asarray([r[key] for r in decision_records]) for key in decision_records[0]},
                timing='Predecision policy input; step labels the corresponding recorded poststep state.')
        arrays={name:df[name].to_numpy() for name in df if name!='cohort'}
        # Preserve old feature-array interface for the trajectory base utilities.
        lengths=df.groupby('row',sort=True).size().to_numpy();offsets=np.r_[0,np.cumsum(lengths)]
        np.savez_compressed(out/label/'trajectories.npz',episode_offsets=offsets,
            positions=df[[f'pos_{a}' for a in 'xyz']].to_numpy(),quaternions=df[[f'quat_{a}' for a in 'wxyz']].to_numpy(),
            linear_velocities=df[[f'vel_{a}' for a in 'xyz']].to_numpy(),angular_velocities=df[[f'omega_{a}' for a in 'xyz']].to_numpy(),
            actions=df[[f'action_{j}' for j in range(6)]].to_numpy(),collection_rates=df.quality_pct.to_numpy()/100,
            **arrays)
        np.savez_compressed(out/label/'initial_states.npz',**{key:np.stack([r[key] for r in initial]) for key in initial[0]})
        pd.DataFrame(assignment_log).sort_values('row').to_csv(out/label/'assignment_log.csv',index=False)
        (out/label/'initialization_summary.json').write_text(json.dumps(dict(rows=len(initial),explicit_initializer='Selected-lane native reset, zero cup linear/angular velocity, sync latest_pos; setter followed by complete fresh observation.',particle_state='Every active particle v=0, C=0, F=identity checked exactly; actual full arrays saved in initial_states.npz.',cup_state='Every fresh lane linear/angular velocity=0 checked exactly; actual fields saved.',cross_lane_safety='Only selected env IDs passed to reset, effector setters and material setters; no full reset after the queue begins.'),indent=2)+'\n')
        if particle_snapshots:
            snapshots=[particle_snapshots[key] for key in sorted(particle_snapshots)]
            np.savez_compressed(out/label/'snapshots.npz',**{key:np.stack([r[key] for r in snapshots]) for key in snapshots[0]})
        scene.save()
        (out/label/'lane_isolation_audit.json').write_text(json.dumps(dict(enabled=getattr(args,'audit_lane_isolation',False),assignment_checks=len(isolation_log),checks=isolation_log,scope='Direct before/after selected-lane native reset and parameter setters; no physics step is inserted. Future trajectories require actual static/dynamic comparison.'),indent=2)+'\n')
        metadata=dict(checkpoint=str(checkpoint),sha256=checkpoint_hash,control_dt=control_dt,
            seed=args.seed,num_envs=num_envs,max_steps=max_steps,action_scale_v=list(cfg.actions.action_scale_v),
            normalization_ranges=base.DEFAULT_RANGES,physics_block_dim=5,description_mask='all_zero' if label=='blind_all' else 'true_parameters',
            initial_state='Fixed native source/target/particle initialization; explicitly zero cup linear and angular velocity on every fresh assigned lane, synchronize latest_pos cache, no pose perturbation.',
            quality='Task receiver SDF fraction at original env termination, converted to percent.',
            sampling='Fixed supplied material panel; source_row_ids identify the declared material rows.',
            phase='Real control clock. pour_over termination is not automatically a quality success.',
            protocol='Native env.step; read-only poststep and pre-reset observers, no manual dynamics replacement.')
        metadata['descriptor_intervention']=dict(coordinate=getattr(args,'descriptor_coordinate',None),
            normalized_value=getattr(args,'descriptor_normalized_value',None),window_s=getattr(args,'descriptor_window',None),
            actual_physics='Original material coordinates held fixed; only actor input changed before inference.')
        metadata['scheduler']=getattr(args,'scheduler','dynamic')
        metadata['replay']=dict(spec=str(spec_path.resolve()),spec_sha256=spec_hash,
            rule='Per-row recorded normalized actions replace policy(obs); zero command after the sequence ends; native termination unchanged.')
        metadata['scheduler_rule']='Native env.step automatic partial reset; assign only idle lanes after step returns, original row order, row-local clocks. Dynamic refills immediately; static waits until the current batch is entirely complete. Both use identical selected-lane fresh-state initialization.'
        metadata['initialization_correction']='Native pose-only reset retains effector v/w and latest_pos cache. Explicit zero v/w and sync cache before fresh-lane observation; this is declared and requires matching initialization in scheduler-equivalence controls.'
        metadata['native_scheduler_helpers']=str(ROOT/'script/EXP/exp2.1/pouring/collect_data.py')
        metadata['native_scheduler_helpers_sha256']=start_source_hashes[str((ROOT/'script/EXP/exp2.1/pouring/collect_data.py').resolve())]
        metadata['dynamic_backend_sha256']=start_source_hashes[str(Path(__file__).resolve())]
        metadata['source_sha256_at_process_start']=start_source_hashes
        metadata['panel_sha256_at_process_start']=start_panel_hash
        metadata['provenance_timing']='Source and panel SHA256 frozen at run entry before imports/collection; not re-read to relabel already-loaded code at completion.'
        metadata['invalid_recording']='Native invalid episodes retain raw rows and counts; sanitized empty/changed particle states have NaN quality/response and remain excluded explicitly. Native valid episodes must conserve active particle count.'
        metadata['control_clock']='row-local env._env_step_counters; outer global counter records scheduling only.'
        metadata['scene_exports']=not getattr(args,'no_scenes',False)
        metadata['particle_snapshot_stride']=getattr(args,'particle_stride',0)
        (out/label/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        wrapped.close()
    if len(models)==2:
        with np.load(out/'oracle/initial_states.npz') as m0,np.load(out/'blind_all/initial_states.npz') as m6:
            for key in ('row','x','used','pos','quat','cup_vel','omega','latest_pos','particle_v','particle_C','particle_F'):np.testing.assert_array_equal(m0[key],m6[key])
        print('[pouring] initial states match exactly across policies',flush=True)
