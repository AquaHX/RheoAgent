"""Five-coordinate paired-quality models; no observed output enters a query."""
import numpy as np
import sys
from pathlib import Path
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor,ExtraTreesClassifier,HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.base import BaseEstimator,RegressorMixin
from sklearn.svm import SVR
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.interpolate import RBFInterpolator

BOUNDS=np.array([[.001,100],[800,1600],[0,200],[.25,1.5],[0,.1]])
def normalize(material):
    m=np.asarray(material,float)
    if m.ndim!=2 or m.shape[1]!=5 or not np.isfinite(m).all() or np.any(m[:,0]<=0):raise ValueError('Finite N x 5 material array required')
    x=(m-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0]);x[:,0]=(np.log10(m[:,0])+3)/5
    if np.any((x < -1e-6)|(x > 1+1e-6)):raise ValueError('Out-of-domain query')
    return np.clip(x,0,1)
def margin(q):
    q=np.asarray(q,float)
    return np.minimum.reduce([q[:,0]-95,q[:,1]-95,2-q[:,0]+q[:,1]])
def reg(kind,params,seed):
    leaf=params.get('leaf',1)
    if kind in ['et','rf']:
        cls=ExtraTreesRegressor if kind=='et' else RandomForestRegressor
        return cls(n_estimators=256,min_samples_leaf=leaf,max_features=1.,n_jobs=4,random_state=seed)
    return HistGradientBoostingRegressor(max_iter=350,learning_rate=.05,max_leaf_nodes=params.get('nodes',31),
        min_samples_leaf=leaf,l2_regularization=1.,early_stopping=False,random_state=seed,loss=params.get('loss','squared_error'))

class ToleranceRegimeRegressor(RegressorMixin,BaseEstimator):
    """Hard gate learned from tolerance; paired regression within each state.

    The gate selects a regression expert, not the final tolerance decision.
    Final decisions always use the physical criterion on predicted qualities.
    """
    def __init__(self,gate='et',cut=.5,leaf=1,soft=False,random_state=0):
        self.gate=gate;self.cut=cut;self.leaf=leaf;self.soft=soft;self.random_state=random_state
    def fit(self,x,y):
        label=(margin(y)>=0).astype(int)
        if self.gate=='et':
            self.classifier_=ExtraTreesClassifier(n_estimators=256,min_samples_leaf=1,max_features=1.,n_jobs=4,random_state=self.random_state)
        elif self.gate=='hgb':
            self.classifier_=HistGradientBoostingClassifier(max_iter=350,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=7,l2_regularization=1.,early_stopping=False,random_state=self.random_state)
        elif self.gate=='catboost' or self.gate.startswith('catboost_'):
            from catboost import CatBoostClassifier
            depth=6 if self.gate=='catboost' else int(self.gate.split('_')[1])
            self.classifier_=CatBoostClassifier(iterations=800 if depth==6 else 1200,depth=depth,learning_rate=.05,loss_function='Logloss',thread_count=4,random_seed=self.random_state,verbose=False,allow_writing_files=False)
        elif self.gate.startswith('svc_'):
            gamma=float(self.gate.split('_')[1])
            self.classifier_=make_pipeline(StandardScaler(),SVC(C=10.,gamma=gamma,probability=True,random_state=self.random_state))
        elif self.gate.startswith('mlp_'):
            size=int(self.gate.split('_')[1])
            self.classifier_=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(size,size),alpha=.01,
                learning_rate_init=.001,max_iter=1000,early_stopping=False,random_state=self.random_state))
        else:raise ValueError('Unknown response-state classifier')
        self.classifier_.fit(x,label)
        self.experts_={}
        for state in [0,1]:
            keep=label==state
            if keep.sum()==0:raise ValueError('Both response states required')
            model=ExtraTreesRegressor(n_estimators=256,min_samples_leaf=self.leaf,max_features=1.,n_jobs=4,random_state=self.random_state+state+1)
            model.fit(x[keep],y[keep]);self.experts_[state]=model
        self.n_features_in_=x.shape[1]
        return self
    def predict(self,x):
        probability=self.classifier_.predict_proba(x)[:,list(self.classifier_.classes_).index(1)]
        if self.soft:
            good=self.experts_[1].predict(x);bad=self.experts_[0].predict(x)
            return np.clip(probability[:,None]*good+(1-probability[:,None])*bad,0,100)
        state=(probability>=self.cut).astype(int);out=np.empty((len(x),2),float)
        for group in [0,1]:
            keep=state==group
            if keep.any():out[keep]=self.experts_[group].predict(x[keep])
        return np.clip(out,0,100)

def make_model(config,seed):
    family=config['family'];params=config['params']
    if family.startswith('gravity_'):
        from tolerance_physics_features import GravityFeatureRegressor
        return GravityFeatureRegressor(config=dict(family=family[8:],params=params),random_state=seed)
    if family.startswith('response_'):
        from tolerance_physics_features import ResponseTransformRegressor
        _,transform,base=family.split('_',2)
        return ResponseTransformRegressor(config=dict(family=base,params=params),transform=transform,random_state=seed)
    if family.startswith('hb_'):
        return ConstitutiveFeatureRegressor(config=dict(family=family[3:],params=params),random_state=seed)
    if family=='regime':return ToleranceRegimeRegressor(random_state=seed,**params)
    if family=='svr_separate':return MultiOutputRegressor(SVR(C=100.,epsilon=.05,gamma=params['gamma']),n_jobs=1)
    if family=='rbf_local':return LocalRadialRegressor(**params)
    if family=='catboost_joint':
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=800,depth=params['depth'],learning_rate=.05,loss_function='MultiRMSE',thread_count=4,random_seed=seed,verbose=False,allow_writing_files=False)
    kind=family.split('_')[0];base=reg(kind,params,seed)
    return MultiOutputRegressor(base,n_jobs=1) if family.endswith('_separate') else base

class LocalRadialRegressor(RegressorMixin,BaseEstimator):
    def __init__(self,neighbors=64,smoothing=.01):
        self.neighbors=neighbors;self.smoothing=smoothing
    def fit(self,x,y):
        self.interpolator_=RBFInterpolator(x,y,neighbors=min(self.neighbors,len(x)),smoothing=self.smoothing,kernel='thin_plate_spline')
        self.n_features_in_=x.shape[1]
        return self
    def predict(self,x):return np.clip(self.interpolator_(x),0,100)

def constitutive_features(x):
    # Fixed reference rates, never measured episode velocities or outcomes.
    # HB stress features are deterministic transforms of the same five inputs.
    K=10**(5*x[:,0]-3);tau=200*x[:,2];n=.25+1.25*x[:,3]
    rates=np.array([.1,1.,10.,100.])
    stress=tau[:,None]+K[:,None]*rates[None,:]**n[:,None]
    viscosity=stress/rates[None,:]
    # Fixed wall-response proxies mirror the simulator's HB-WT dependence on
    # K,n,tau,rho,lambda. The reference half-cell distance and relative speeds
    # are predefined constants, not values extracted from held-out rollouts.
    rho=800+800*x[:,1];slip=.1*x[:,4]
    wall_rate=np.array([.01,.1,.5])[None,:]/(.5/64+slip[:,None])
    wall_eta=np.minimum(tau[:,None]*(1-np.exp(-100*wall_rate))/wall_rate+
        K[:,None]*wall_rate**(n[:,None]-1),200)
    wall_stress=wall_eta*wall_rate
    relaxation=wall_stress/(rho[:,None]*(1/64))
    return np.c_[x,np.log10(stress)/6,np.minimum(viscosity,200)/200,
                 wall_eta/200,np.log1p(relaxation)/6]

class ConstitutiveFeatureRegressor(RegressorMixin,BaseEstimator):
    def __init__(self,config=None,random_state=0):self.config=config;self.random_state=random_state
    def fit(self,x,y):
        self.model_=make_model(self.config,self.random_state)
        self.model_.fit(constitutive_features(x),y);self.n_features_in_=x.shape[1]
        return self
    def predict(self,x):return self.model_.predict(constitutive_features(x))

def candidates():
    result=[]
    for family in ['et_joint','et_separate','rf_separate']:
        for leaf in [1,2,4]:result.append(dict(family=family,params=dict(leaf=leaf)))
    for leaf in [7,15]:
        for nodes in [15,31]:result.append(dict(family='hgb_separate',params=dict(leaf=leaf,nodes=nodes)))
    for gate in ['et','hgb']:
        for cut in [.5,.75,.9]:result.append(dict(family='regime',params=dict(gate=gate,cut=cut,leaf=1)))
    for gamma in [5.,20.,80.]:result.append(dict(family='svr_separate',params=dict(gamma=gamma)))
    for neighbors in [32,64]:
        for smoothing in [.001,.1]:result.append(dict(family='rbf_local',params=dict(neighbors=neighbors,smoothing=smoothing)))
    for leaf in [1,4]:result.append(dict(family='hb_et_joint',params=dict(leaf=leaf)))
    for leaf in [7,15]:result.append(dict(family='hb_hgb_separate',params=dict(leaf=leaf,nodes=31)))
    for gate in ['et','hgb']:
        for cut in [.5,.75,.9]:result.append(dict(family='hb_regime',params=dict(gate=gate,cut=cut,leaf=1)))
    for depth in [4,6,8]:result.append(dict(family='hb_catboost_joint',params=dict(depth=depth)))
    for cut in [.5,.8,.95]:result.append(dict(family='hb_regime',params=dict(gate='catboost',cut=cut,leaf=1)))
    for gate in ['et','hgb','catboost']:result.append(dict(family='hb_regime',params=dict(gate=gate,cut=.5,leaf=1,soft=True)))
    for gate in ['svc_0.05','svc_0.2','svc_1.0','mlp_32','mlp_64']:
        for cut in [.5,.8]:result.append(dict(family='hb_regime',params=dict(gate=gate,cut=cut,leaf=1)))
    for mode in ['sqrt','log']:
        for family,params in [('hb_et_joint',dict(leaf=1)),('hb_hgb_separate',dict(leaf=7,nodes=31)),('hb_catboost_joint',dict(depth=6))]:
            result.append(dict(family='response_'+mode+'_'+family,params=params))
    for leaf in [1,4]:result.append(dict(family='gravity_et_joint',params=dict(leaf=leaf)))
    for depth in [4,6]:result.append(dict(family='gravity_catboost_joint',params=dict(depth=depth)))
    for gate in ['hgb','catboost']:
        for cut in [.5,.8]:result.append(dict(family='gravity_regime',params=dict(gate=gate,cut=cut,leaf=1)))
    for depth in [8,10]:
        for cut in [.5,.8,.95]:result.append(dict(family='hb_regime',params=dict(gate=f'catboost_{depth}',cut=cut,leaf=1)))
    return result

def metrics(quality,predicted,threshold=0):
    s=margin(quality);p=margin(predicted);y=s>=0;accepted=p>=threshold
    tp=int((y&accepted).sum());fp=int((~y&accepted).sum());tn=int((~y&~accepted).sum());fn=int((y&~accepted).sum())
    error=np.abs(p-s);severe=(~y)&accepted&(s < -2)
    gap=quality[:,0]-quality[:,1];predicted_gap=predicted[:,0]-predicted[:,1]
    return dict(n=len(y),tp=tp,fp=fp,tn=tn,fn=fn,accepted=tp+fp,accuracy=(tp+tn)/len(y),
        recall=tp/int(y.sum()),specificity=tn/int((~y).sum()),balanced_accuracy=.5*(tp/int(y.sum())+tn/int((~y).sum())),
        coverage=(tp+fp)/len(y),false_accept_fraction=fp/(tp+fp) if tp+fp else None,
        severe_false_accept=int(severe.sum()),severe_false_accept_fraction=int(severe.sum())/(tp+fp) if tp+fp else None,
        false_accept_max_deficit_pp=float((-s[accepted&~y]).max()) if fp else 0.,
        margin_mae_pp=float(error.mean()),margin_p95_pp=float(np.quantile(error,.95)),
        gap_mae_pp=float(np.abs(predicted_gap-gap).mean()),gap_p95_pp=float(np.quantile(np.abs(predicted_gap-gap),.95)),
        cond_mae_pp=float(np.abs(predicted[:,0]-quality[:,0]).mean()),free_mae_pp=float(np.abs(predicted[:,1]-quality[:,1]).mean()),threshold_pp=float(threshold))

def choose_threshold(quality,predicted,budget=.01,severe_budget=.002):
    # Exact cumulative evaluation of the same distinct nonnegative scores.
    # Avoid recomputing continuous-error quantiles for every possible cut.
    score=margin(predicted);truth=margin(quality);order=np.argsort(-score,kind='stable')
    sorted_score=score[order];labels=(truth[order]>=0);severe=(truth[order]<-2)
    ends=np.r_[np.flatnonzero(np.diff(sorted_score)!=0),len(score)-1]
    ends=ends[sorted_score[ends]>=0]
    tp=np.cumsum(labels)[ends];fp=ends+1-tp;sf=np.cumsum(severe)[ends]
    good=(fp/(ends+1)<=budget)
    if severe_budget is not None:good&=(sf/(ends+1)<=severe_budget)
    choices=ends[good]
    if not len(choices):return metrics(quality,predicted,np.nextafter(max(0,score.max()),np.inf))
    total_negative=int((truth<0).sum());lookup={int(e):i for i,e in enumerate(ends)}
    def rank(end):
        i=lookup[int(end)];cut=float(sorted_score[end])
        if end==ends[-1]:cut=0.
        return (int(tp[i])+total_negative-int(fp[i]),int(tp[i]),-int(fp[i]),-cut)
    best=max(choices,key=rank);cut=float(sorted_score[best])
    if best==ends[-1]:cut=0.
    return metrics(quality,predicted,cut)
