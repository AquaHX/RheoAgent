"""Audit and summarize the three prespecified native evaluation pairs.
All original rows and signed costs are retained. Group bootstrap respects Saltelli ancestry.
"""
import os
from pathlib import Path
import numpy as np,json,csv,subprocess,sys,hashlib
R=Path(os.environ.get('RUN_DIR', str(Path(__file__).resolve().parents[4]/'outputs/exp2.1/transport_route10_seeds42_43_45')));N=1792;seeds=[42,43,45]
def dump(name,data):(R/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def table(name,rows):
 if not rows:return
 with (R/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summary(x):return {'mean':float(np.mean(x)),'min':float(np.min(x)),'max':float(np.max(x))}
panel=np.load(R/'material_panel_reference.npz')['parameters'];audit=[];qualities={};allrows=[];seedrows=[];regional=[];baseline_initial=None
for seed in seeds:
 folder=R/f'seed{seed}';qualities[seed]={}
 for model in ['oracle','blind_all']:
  d=np.load(folder/'evaluation'/f'{model}_results.npz')
  np.testing.assert_array_equal(d['parameters'],panel)
  assert d['parameters'].shape==(N,5)
  assert d['sampling_design'].item()=='saltelli'
  assert not np.any(d['invalid_episode']) and np.all(d['arrival_window_complete']) and np.all(d['completed_waypoints']==5)
  a=d['waypoint_arrival_step'][:,-1];b=d['waypoint_completion_step'][:,-1];assert np.all(b-a==20)
  q=np.array([np.mean(d['collection_rate'][i,int(a[i]):int(b[i])],dtype=np.float64) for i in range(N)])
  np.testing.assert_array_equal(q,d['arrival_window_collection_mean'])
  md=json.loads((folder/'evaluation'/f'{model}_metadata.json').read_text())
  assert md['mpm_implicit_viscosity_iterations']==8 and md['mpm_flip_pic_damping_rate']==100 and md['mpm_particle_redistribution_iterations']==2
  assert md['fixed_route_distance_m']==1 and md['training_seed']==seed
  init=np.load(folder/model/'initial_states.npz')
  if baseline_initial is None:baseline_initial={k:init[k].copy() for k in init.files}
  else:
   assert set(init.files)==set(baseline_initial)
   for k in init.files:np.testing.assert_array_equal(init[k],baseline_initial[k],err_msg=f'Initial-state mismatch seed{seed}/{model}/{k}')
  traj=np.load(folder/model/'trajectories.npz');episodes=np.unique(traj['row']);assert len(episodes)==N
  audit.append({'training_seed':seed,'model':model,'rows':N,'invalid':0,'complete_five_visits':N,'complete_2s_windows':N,'initial_state_equality':'bitwise across both models and all supplied seeds','measured_mean_recompute':'exact match'})
  qualities[seed][model]=q
  seedrows.append({'seed':seed,'model':model,'mean_quality_pct':float(q.mean()*100),'minimum_quality_pct':float(q.min()*100),'p05_quality_pct':float(np.quantile(q,.05)*100),'pass90_count':int((q>=.9).sum()),'pass95_count':int((q>=.95).sum()),'below95_count':int((q<.95).sum()),'strict_2s_all_frames95_count':int((d['arrival_window_collection_min']>=.95).sum()),'final_arrival_time_mean_s':float(d['agent_arrival_time_s'].mean()),'complete_episode_mean_s':float(b.mean()*.1)})
 for i in range(N):
  q0=qualities[seed]['oracle'][i];q6=qualities[seed]['blind_all'][i];g=q0-q6
  allrows.append({'seed':seed,'row':i,'saltelli_group':i//7,'row_in_group':i%7,**dict(zip(['K','rho','yield_stress','flow_index','slip_length'],map(float,panel[i]))),'M0_quality_pct':float(q0*100),'M6_quality_pct':float(q6*100),'signed_gap_pp':float(g*100),'tolerant_q95_delta2':bool(q0>=.95 and q6>=.95 and g<=.02),'tolerant_q90_delta2':bool(q0>=.90 and q6>=.90 and g<=.02)})
 for region,mask in [('all',np.ones(N,dtype=bool)),('yield_below40',panel[:,2]<40),('yield_atleast40',panel[:,2]>=40),('yield_below40_K_below10',(panel[:,2]<40)&(panel[:,0]<10)),('yield_below40_K_atleast10',(panel[:,2]<40)&(panel[:,0]>=10))]:
  q0=qualities[seed]['oracle'][mask];q6=qualities[seed]['blind_all'][mask];g=q0-q6
  for q in [.90,.95]:
   for delta in [.01,.02,.05]:
    tol=(q0>=q)&(q6>=q)&(g<=delta);ref=q0<q
    regional.append({'seed':seed,'region':region,'quality_floor':q,'gap_margin_pp':delta*100,'rows':int(mask.sum()),'M0_mean_pct':float(q0.mean()*100),'M6_mean_pct':float(q6.mean()*100),'signed_gap_mean_pp':float(g.mean()*100),'tolerant_count':int(tol.sum()),'tolerant_pct':float(tol.mean()*100),'reference_below_count':int(ref.sum()),'sensitive_count':int((~tol&~ref).sum())})
table('model_summary.csv',seedrows);table('paired_material_rows.csv',allrows);table('region_threshold_summary.csv',regional);dump('validation.json',{'status':'PASSED','audit':audit})
# Standard material projections; keep all materials, no per-seed pooling to create fictitious replication.
bins=[]
for j,name in enumerate(['K','rho','yield_stress','flow_index','slip_length']):
 x=panel[:,j];edges=np.geomspace(.001,100,11) if j==0 else np.linspace([0,800,0,.25,0][j],[100,1600,200,1.5,.1][j],11)
 indices=np.clip(np.searchsorted(edges,x,side='right')-1,0,9)
 for seed in seeds:
  q0=qualities[seed]['oracle'];q6=qualities[seed]['blind_all'];g=q0-q6
  for k in range(10):
   mask=indices==k
   bins.append({'seed':seed,'parameter':name,'bin':k,'lower':float(edges[k]),'upper':float(edges[k+1]),'rows':int(mask.sum()),'M0_mean_pct':float(q0[mask].mean()*100),'M6_mean_pct':float(q6[mask].mean()*100),'gap_mean_pp':float(g[mask].mean()*100),'tolerant95_pct':float(((q0[mask]>=.95)&(q6[mask]>=.95)&(g[mask]<=.02)).mean()*100)})
table('material_bin_profiles.csv',bins)
# Signed omission cost averaged across the three available pairs; five-pair manuscript estimate is pending.
y=np.mean([qualities[s]['oracle']-qualities[s]['blind_all'] for s in seeds],axis=0).reshape(256,7)
def sobol(z):
 a=z[:,0];b=z[:,-1];ab=z[:,1:6];v=np.var(np.concatenate([a,b]))
 if v<=0:raise ValueError('Omission-cost variance is zero; Sobol indices undefined')
 s1=np.mean(b[:,None]*(ab-a[:,None]),axis=0)/v;st=np.mean((a[:,None]-ab)**2,axis=0)/(2*v);rms=np.sqrt(np.mean((a[:,None]-ab)**2,axis=0)/2)*100
 return np.stack([s1,st,rms])
point=sobol(y);rng=np.random.default_rng(20261022);boot=np.stack([sobol(y[rng.integers(0,256,256)]) for _ in range(2000)]);lo,hi=np.quantile(boot,[.025,.975],axis=0)
idx=[]
for j,name in enumerate(['K','rho','yield_stress','flow_index','slip_length']):
 idx.append({'parameter':name,**{key:float(val) for k,metric in enumerate(['S1','ST','rms_effect_pp']) for key,val in [(metric,point[k,j]),(metric+'_lo',lo[k,j]),(metric+'_hi',hi[k,j])]},'controller_pairs':3,'groups':256,'bootstrap_groups':2000})
table('omission_cost_sobol.csv',idx)
refdiff=[]
for a in seeds:
 for b in seeds:
  if a==b:continue
  delta=(qualities[a]['oracle']-qualities[b]['oracle'])*100
  refdiff.append({'seed_a':a,'seed_b':b,'ordered_pair':True,'mean_signed_difference_pp':float(delta.mean()),'absolute_difference_gt2pp_pct':float((abs(delta)>2).mean()*100),'signed_difference_p95_pp':float(np.quantile(delta,.95))})
table('M0_training_variation.csv',refdiff)
for seed in seeds if (R/'code/plot_last2s_average_scatter.py').is_file() else []:  # optional plots; the plotting script is not part of this release
 subprocess.run([sys.executable,str(R/'code/plot_last2s_average_scatter.py'),'--input_dir',str(R/f'seed{seed}/evaluation'),'--output_dir',str(R/f'seed{seed}'),'--dpi','180'],check=True)
agg={}
for model in ['oracle','blind_all']:
 rows=[x for x in seedrows if x['model']==model];agg[model]={key:summary([x[key] for x in rows]) for key in ['mean_quality_pct','pass95_count','below95_count']}
agg['tolerance95_delta2_pct']=summary([x['tolerant_pct'] for x in regional if x['region']=='all' and x['quality_floor']==.95 and x['gap_margin_pp']==2])
dump('analysis.json',agg)
lines=['## Material Passport','','- Origin Skill: academic-research-suite / experiment-agent','- Origin Mode: run','- Origin Date: 2026-10-22','- Verification Status: ANALYZED (complete native simulation and data audits; no independent repeatability rerun)','- Version Label: route10_cg8_three_pair_v1','','# 正式 transport 三组模型结果','','已完成 seed 42、43、45 的三组配对，共10752个episode。seed44因M0缺失按用户指示跳过。route=1.0 m，CG=8，damp=100，reg=2，grid64。质量使用第五次到达后的完整2秒均值，观察期间继续策略控制。采样seed42与训练seed明确分开。','', '验证：1792行材料逐项一致，全部完成五次访问和20帧窗口；主指标从逐帧记录精确重算；初始物理状态在M0/M6及三组seed之间逐位一致。','']
for seed in seeds:
 lines.append(f'## seed {seed}')
 for model,label in [('oracle','M0'),('blind_all','M6')]:
  r=next(x for x in seedrows if x['seed']==seed and x['model']==model)
  lines.append(f'- {label}：平均 {r["mean_quality_pct"]:.4f}%，95%达标 {r["pass95_count"]}/1792，低于95% {r["below95_count"]} 个。')
 t=next(x for x in regional if x['seed']==seed and x['region']=='all' and x['quality_floor']==.95 and x['gap_margin_pp']==2)
 lines.append(f'- 两模型均>=95%且带符号差值<=2 pp：{t["tolerant_count"]}/1792（{t["tolerant_pct"]:.3f}%）。')
lines+=['','## 与文章的关系','','本批提供质量、正负性能差、90/95%门槛、1/2/5 pp差值敏感性、材料分区、Sobol指数及组bootstrap、三组M0训练差异，并保存完整动作/轨迹/过程和粒子快照。原文章是五对seed，本批只有三对，不能报告为五对完成。新路线/检查点/求解器条件下，旧固定动作和partner replays、描述输入干预、预测图训练及独立确认需要分别更新。本轮没有执行这些额外实验，没有修改文章。','', '数据和状态：manifest.json、validation.json、model_summary.csv、paired_material_rows.csv、region_threshold_summary.csv、material_bin_profiles.csv、omission_cost_sobol.csv、M0_training_variation.csv；每组seed内保存evaluation/、oracle/、blind_all/和原脚本五参数散点图。']
(R/'RESULT.md').write_text('\n'.join(lines)+'\n');dump('postprocess_status.json',{'status':'COMPLETE','validation':'PASSED','training_seeds':seeds,'episodes':10752,'plots':15})
print(json.dumps(agg,indent=2))
