"""Label of the frozen maps along the slip-length interval of each tested material, at its measured rheology.

Usage: python map_label_vs_lambda.py [grid=128]
"""
import sys, json, numpy as np, joblib
from pathlib import Path
REPO=Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO/'analysis'))
from tolerance_v2_models import normalize, BOUNDS
from paths import MAPS, DATA
sys.path.insert(0, str(REPO/'source'))
from rheo.calibrated_params import MEASURED_MATERIALS as M
GRID=int(sys.argv[1]) if len(sys.argv)>1 else 128
O=str(DATA/f'01_materials/slip_probe_simulation_grid{GRID}' if GRID==128 else DATA/f'01_materials/slip_probe_simulation_grid{GRID}_contrast')
import os
keys={'water':'WATER','glycerol_water_85':'GLYCEROL_WATER_85','xanthan_0p1':'XANTHAN_0P1','xanthan_0p5':'XANTHAN_0P5','wheat_starch_35':'WHEAT_STARCH_35','honey':'HONEY','glucose_syrup':'GLUCOSE_SYRUP','ketchup':'KETCHUP','mayonnaise':'MAYONNAISE','carbopol_0p1':'CARBOPOL_0P1','hand_sanitizer_gel':'HAND_SANITIZER_GEL'}
lam=np.linspace(0,.1,1001)
out={}
for task in ['pouring','transporting']:
    b=joblib.load(MAPS/f'{task}_selected.joblib')
    thr=json.load(open(MAPS/f'{task}_threshold.json'))['threshold_pp']
    print(f'== {task} (threshold {thr:.2f} pp)')
    for k,s in keys.items():
        m=M[s]; row=np.array([m['K'],m['rho'],m['tau_y'],m['n'],0.])
        clipped=[i for i in range(4) if not (BOUNDS[i,0]<=row[i]<=BOUNDS[i,1])]
        row[:4]=np.clip(row[:4],BOUNDS[:4,0],BOUNDS[:4,1])
        X=np.tile(row,(len(lam),1)); X[:,4]=lam
        q=np.clip(b['model'].predict(normalize(X)),0,100); sc=np.minimum.reduce([q[:,0]-95,q[:,1]-95,2-q[:,0]+q[:,1]])
        tol=sc>thr
        flips=lam[1:][tol[1:]!=tol[:-1]]
        out.setdefault(task,{})[k]=dict(tolerant_share_domain=float(tol.mean()),flips_m=flips.tolist(),clipped=clipped)
        fits=[f'{O}/{d}/{k}.json' for d in ('fit','fit_likelihood','fit_likelihood_early')]
        if not all(os.path.isfile(x) for x in fits):
            print(f"{k:19s} {'clip'+str(clipped) if clipped else '':8s} (no probe fit yet) whole domain {tol.mean():.2f} | flips at {np.round(flips,4).tolist()[:4]}"); continue
        a,f,e=(json.load(open(x)) for x in fits)
        def lab(v): return 'T' if tol[np.argmin(abs(lam-v))] else 'N'
        def frac(lo,hi):
            s=(lam>=lo)&(lam<=hi); return tol[s].mean()
        ci,ce=f['lambda_ci95_m'],e['lambda_ci95_m']
        print(f"{k:19s} {'clip'+str(clipped) if clipped else '':8s} half={a['lambda_m']:.4f}:{lab(a['lambda_m'])} full={f['lambda_median_m']:.3f}:{lab(f['lambda_median_m'])} early={e['lambda_median_m']:.3f}:{lab(e['lambda_median_m'])} | tolerant share over full-CI {frac(*ci):.2f}, early-CI {frac(*ce):.2f}, whole domain {tol.mean():.2f} | flips at {np.round(flips,4).tolist()[:4]}")
json.dump(out,open(f'{O}/map_label_vs_lambda.json','w'),indent=1)
