"""Original six prolactin model families; preprocessing lives in preprocessing.py."""
from pathlib import Path
import os, sys, json, hashlib
RUN = Path(__file__).resolve().parent
BUNDLE = RUN.parents[1]
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

SEED = 20261026
FAMILIES = ['Logistic Regression','SVM','TabPFN','XGBoost','CatBoost','KNN']
ARMS = {'patient': '按患者划分／患者等权'}
TABPATH = BUNDLE / 'weights'

def save(path, value):
    def default(v):
        if isinstance(v, np.generic): return v.item()
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, Path): return str(v)
        raise TypeError(type(v).__name__)
    p=Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    t=p.with_suffix(p.suffix+f'.{os.getpid()}.tmp')
    t.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=default));t.replace(p)

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def weights(groups, kind):
    if kind=='record': return np.ones(len(groups))
    _, inv, counts=np.unique(groups,return_inverse=True,return_counts=True)
    w=1./counts[inv]
    np.testing.assert_allclose(np.bincount(inv,weights=w),1.)
    return w

def load_data():
    X=pd.read_csv(RUN/'inputs/features.csv',index_col='record_id')
    r=pd.read_csv(RUN/'inputs/records.csv').set_index('record_id').loc[X.index]
    assert X.shape==(368,49) and r.patient_id.nunique()==272
    assert not any('泌乳素' in c or c in ['条码','病人ID','执行日期','报告时间','诊断信息（1=抑郁；2=其他）'] for c in X)
    return X,r.target.to_numpy(dtype=int),r.patient_id.to_numpy()

class PatientKNN(ClassifierMixin, BaseEstimator):
    def __init__(self,n_neighbors=5,weights='uniform',p=2):
        self.n_neighbors=n_neighbors;self.weights=weights;self.p=p
    def fit(self,X,y,sample_weight=None):
        self.nn_=NearestNeighbors(n_neighbors=self.n_neighbors,metric='minkowski',p=self.p,n_jobs=1).fit(X)
        self.y_=np.asarray(y);self.w_=np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)
        self.classes_=np.array([0,1]);return self
    def predict_proba(self,X):
        d,idx=self.nn_.kneighbors(X)
        if self.weights=='distance':
            with np.errstate(divide='ignore'): a=1./d
            zero=d==0;has=zero.any(axis=1);a[has]=zero[has].astype(float)
        else: a=np.ones_like(d)
        a*=self.w_[idx]
        p=(a*self.y_[idx]).sum(axis=1)/a.sum(axis=1)
        return np.column_stack([1-p,p])
    def predict(self,X):return self.classes_[np.argmax(self.predict_proba(X),axis=1)]

class LegacyTabPFN(ClassifierMixin, BaseEstimator):
    def __init__(self,N_ensemble_configurations=4,batch_size_inference=16):
        self.N_ensemble_configurations=N_ensemble_configurations;self.batch_size_inference=batch_size_inference
    def fit(self,X,y):
        import torch
        from tabpfn import TabPFNClassifier
        torch.set_num_threads(1)
        assert (TABPATH/'models_diff/prior_diff_real_checkpoint_n_0_epoch_100.cpkt').exists()
        self.model_=TabPFNClassifier(device='cpu',base_path=str(TABPATH),seed=0,
            N_ensemble_configurations=self.N_ensemble_configurations,batch_size_inference=self.batch_size_inference)
        self.X_=np.asarray(X).copy();self.y_=np.asarray(y).copy()
        self.model_.fit(X,y);self.classes_=np.array([0,1]);return self
    def __getstate__(self):
        state=self.__dict__.copy();state.pop('model_',None);return state
    def predict_proba(self,X):
        if not hasattr(self,'model_'):self.fit(self.X_,self.y_)
        return self.model_.predict_proba(X)
    def predict(self,X):return np.argmax(self.predict_proba(X),axis=1)

def estimator(name,p):
    if name=='Logistic Regression':return LogisticRegression(max_iter=10000,random_state=42,**p)
    if name=='SVM':return SVC(cache_size=128,**p)
    if name=='TabPFN':return LegacyTabPFN(**p)
    if name=='XGBoost':return XGBClassifier(eval_metric='logloss',random_state=42,n_jobs=1,**p)
    if name=='CatBoost':return CatBoostClassifier(verbose=False,random_state=42,thread_count=1,allow_writing_files=False,**p)
    if name=='KNN':return PatientKNN(**p)
    raise ValueError(name)

def fit_model(name,p,X,y,w):
    m=estimator(name,p)
    if name=='TabPFN':m.fit(X,y) # The legacy estimator has no sample_weight argument.
    else:m.fit(X,y,sample_weight=w)
    return m

def metrics(y,p,w):
    return {'Accuracy':accuracy_score(y,p,sample_weight=w),
            'Precision_weighted':precision_score(y,p,average='weighted',sample_weight=w,zero_division=0),
            'Recall_macro':recall_score(y,p,average='macro',sample_weight=w,zero_division=0),
            'F1_weighted':f1_score(y,p,average='weighted',sample_weight=w,zero_division=0)}
