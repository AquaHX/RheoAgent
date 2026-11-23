"""Run a declared controller pair, preserving native Saltelli evaluation.
The process recorder is read-only; initial-state capture only reads/asserts state.
"""
from pathlib import Path
import importlib.util,sys,json,hashlib,time,os,traceback
import numpy as np
def _find(root, tail):
    """Files under root ending in tail (a relative path); follows symbolic links, unlike Path.glob."""
    import os
    tail = Path(tail).parts
    return sorted(Path(d) / tail[-1] for d, _, files in os.walk(root, followlinks=True)
                  if tail[-1] in files and Path(d).parts[-(len(tail) - 1):] == tail[:-1])


R=Path(os.environ.get('RUN_DIR', str(Path(__file__).resolve().parents[4]/'outputs/exp2.1/transport_route10_seeds42_43_45')));P=Path(__file__).resolve().parents[4];seed=int(sys.argv[1]);folder=R/f'seed{seed}'
sys.path.insert(0,str(Path(__file__).resolve().parent))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,data):
 tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(data,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n');tmp.replace(path)
manifest=json.loads((R/'manifest.json').read_text());models=manifest['models'][str(seed)]
def relocate(path):
 # 模型已从 logs/rsl_rl/transporting/... 移到 logs/rsl_rl/paper/...；按 <exp>/<run>/<file> 在 logs/rsl_rl 下查找，哈希仍需一致
 path=Path(path)
 if path.is_file():return str(path)
 hits=_find(P/'logs/rsl_rl', Path(*path.parts[-3:]))
 if len(hits)!=1:raise FileNotFoundError(f'{path}: {len(hits)} candidates under logs/rsl_rl')
 return str(hits[0])
for item in models.values():item['path']=relocate(item['path'])
for label,item in models.items():
 assert digest(item['path'])==item['sha256'],f'Checkpoint changed: {label}'
base=load('formal_transport_collector',Path(__file__).resolve().parent/'collect_data.py');backend=load('formal_process_recorder',Path(__file__).resolve().parent/'process_recorder.py')
original_generate=base.generate_sobol_samples
material=None

def generate(**kwargs):
 global material
 material=original_generate(**kwargs)
 reference=np.load(R/'material_panel_reference.npz')
 np.testing.assert_array_equal(material.astype(reference['parameters'].dtype),reference['parameters'])
 assert len(material)==1792
 np.savez_compressed(folder/'material_panel.npz',parameters=material,parameter_names=np.array(base.PARAMETER_NAMES),source_row_ids=np.arange(len(material)),cohort=np.full(len(material),'formal_saltelli'),saltelli_group_id=np.repeat(np.arange(256),7),saltelli_row_in_group=np.tile(np.arange(7),256))
 return material
base.generate_sobol_samples=generate
original_evaluate=base.evaluate_waypoint_parameter_rows;original_set=base._set_batch_state
progress={'status':'STARTING','training_seed':seed,'sampling_seed':42,'pid':os.getpid(),'started_unix':time.time(),'completed_models':[],'expected_rows_per_model':1792}
write(folder/'progress.json',progress)

def evaluate(**kwargs):
 panel={'parameters':material,'source_row_ids':np.arange(len(material)),'cohort':np.full(len(material),'formal_saltelli')}
 label=kwargs['description'];progress.update(status='RUNNING',model=label,completed_rows=0,assigned_rows=0,model_started_unix=time.time())
 write(folder/'progress.json',progress)
 cfg=kwargs['env'].unwrapped.cfg
 assert cfg.task.wall_height==.25 and cfg.task.wall_thickness==.12
 write(folder/'effective_config.json',{'route_m':cfg.task.fixed_route_distance,'wall_height_m':cfg.task.wall_height,'wall_thickness_m':cfg.task.wall_thickness,'wall_depth_m':cfg.task.wall_depth,'cg':cfg.mpm_implicit_viscosity_iterations,'damp':cfg.mpm_flip_pic_damping_rate,'reg':cfg.mpm_particle_redistribution_iterations,'control_dt_s':kwargs['control_dt'],'action_interpolation_steps':cfg.action_interpolation_steps,'action_scale':cfg.actions.action_scale_v,'mpm_domain_min':cfg.mpm_domain_min,'mpm_domain_max':cfg.mpm_domain_max,'simulator_step_time':cfg.simulator_step_time})
 recorder=backend.ProcessRecorder(kwargs['env'],folder,label,panel,kwargs['control_dt'],kwargs['travel_steps'],len(kwargs['plan']['targets']),10,kwargs['plan'],no_scenes=True,particle_stride=10)
 finished=set();assigned=set();calls=0
 def assign(env,**state_kwargs):
  original_set(env,**state_kwargs)
  lane_ids=state_kwargs.get('lane_ids')
  if lane_ids is None:lane_ids=np.arange(len(state_kwargs['row_indices']))
  recorder.initial(state_kwargs['row_indices'],lane_ids)
  assigned.update(map(int,state_kwargs['row_indices']))
 def observe(**kw):
  nonlocal calls
  recorder(**kw);calls+=1
  final=kw['hold_complete']&(kw['waypoints']==4)&(kw['rows']>=0)
  finished.update(map(int,kw['rows'][final]))
  if calls%10==0 or np.any(final):
   live=kw['rows']>=0
   progress.update(completed_rows=len(finished),assigned_rows=len(assigned),active_lanes=int(live.sum()),observer_calls=calls,max_active_episode_step=int(kw['steps'][live].max()) if live.any() else 0,updated_unix=time.time())
   write(folder/'progress.json',progress)
 base._set_batch_state=assign
 try:
  traces=original_evaluate(**kwargs,step_observer=observe)
  progress['phase']='saving_process_data';write(folder/'progress.json',progress)
  recorder.save(traces)
  progress['completed_models'].append(label);progress.update(completed_rows=len(material),phase='native_output_analysis',updated_unix=time.time());write(folder/'progress.json',progress)
  return traces
 finally:base._set_batch_state=original_set
base.evaluate_waypoint_parameter_rows=evaluate
original_write=base._write_model_outputs

def write_outputs(**kwargs):
 metadata=dict(kwargs['model_metadata']);metadata.update(training_seed=seed,sampling_seed=42,formal_protocol_manifest=str(R/'manifest.json'),process_data=f'../{kwargs["model_name"]}',initial_state_validation='Saved for every row; exact M0/M6 equality; initial particle v/C zero and F identity asserted; effector v/w zero and latest_pos synchronized asserted',wall_height_m=.25,wall_thickness_m=.12,action_scale_v=[1.,1.,1.,0.,0.,0.],primary_floor_focus=.95,secondary_floor_for_manuscript_comparison=.90)
 kwargs['model_metadata']=metadata;return original_write(**kwargs)
base._write_model_outputs=write_outputs
args=['--oracle',models['oracle']['path'],'--blind_all',models['blind_all']['path'],'--route-distance','1.0','--damping-rate','100','--redistribution-iterations','2','--cg-iterations','8','--num_samples','256','--num_envs','256','--physics_mode','regularized_flip','--mpm-grid-size','64','--num_waypoints','5','--horizon_seconds','5','--observation_seconds','2','--arrival_radius','.03','--seed','42','--headless','--output_dir',str(folder/'evaluation')]
write(folder/'invocation.json',{'argv':args,'pid':os.getpid(),'cwd':str(P),'training_seed':seed,'sampling_seed':42})
try:
 base.main(args)
 progress.update(status='COMPLETE',phase='complete',updated_unix=time.time(),elapsed_seconds=time.time()-progress['started_unix']);write(folder/'progress.json',progress)
except BaseException as e:
 progress.update(status='FAILED',error=repr(e),traceback=traceback.format_exc(),updated_unix=time.time());write(folder/'progress.json',progress);raise
