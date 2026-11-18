"""Deterministic material transforms and reversible response transforms."""
import numpy as np
from sklearn.base import BaseEstimator,RegressorMixin

def gravity_features(x):
    from tolerance_v2_models import constitutive_features
    K=10**(5*x[:,0]-3);rho=800+800*x[:,1];tau=200*x[:,2]
    n=.25+1.25*x[:,3];slip=.1*x[:,4]
    # Prespecified reference depths, not measured held-out trajectories.
    depths=np.array([.005,.02,.05]);stress=rho[:,None]*9.81*depths[None,:]
    available=np.maximum(stress-tau[:,None],1e-6)
    log_rate=(np.log10(available)-np.log10(K[:,None]))/n[:,None]
    rate_feature=np.clip(log_rate,-8,8)/8
    velocity_feature=np.clip(log_rate+np.log10(depths[None,:]+slip[:,None]),-8,8)/8
    yield_feature=np.log1p(tau[:,None]/stress)/2
    capped_viscosity=np.minimum(np.exp(np.clip(np.log(stress)-log_rate*np.log(10),-20,20)),200)/200
    return np.c_[constitutive_features(x),rate_feature,velocity_feature,yield_feature,capped_viscosity]

class GravityFeatureRegressor(RegressorMixin,BaseEstimator):
    def __init__(self,config=None,random_state=0):self.config=config;self.random_state=random_state
    def fit(self,x,y):
        from tolerance_v2_models import make_model
        self.model_=make_model(self.config,self.random_state).fit(gravity_features(x),y)
        self.n_features_in_=x.shape[1];return self
    def predict(self,x):return self.model_.predict(gravity_features(x))

class ResponseTransformRegressor(RegressorMixin,BaseEstimator):
    def __init__(self,config=None,transform='log',random_state=0):
        self.config=config;self.transform=transform;self.random_state=random_state
    def fit(self,x,y):
        from tolerance_v2_models import make_model
        deficit=np.maximum(100-y,0)
        target=np.log1p(deficit/2) if self.transform=='log' else np.sqrt(deficit)
        self.model_=make_model(self.config,self.random_state).fit(x,target)
        self.n_features_in_=x.shape[1];return self
    def predict(self,x):
        target=np.maximum(self.model_.predict(x),0)
        deficit=2*np.expm1(np.minimum(target,10)) if self.transform=='log' else target**2
        return np.clip(100-deficit,0,100)
