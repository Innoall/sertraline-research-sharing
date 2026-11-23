"""Patient-grouped, patient-weighted model comparison with fold-local preprocessing."""
from components import *
import argparse, hashlib, json, time, warnings, platform
import joblib
from sklearn.model_selection import ParameterSampler, GroupKFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, GradientBoostingRegressor
from lightgbm import LGBMRegressor
from sklearn.exceptions import ConvergenceWarning
from xgboost import XGBRegressor

SEED = 20261026
FAMILIES = ['LinearRegression','Ridge','Lasso','KNN','SVR','XGBoost','LightGBM','RandomForest','GradientBoosting','HistGradientBoosting']
NEW_FAMILIES = ['LinearRegression','KNN','LightGBM','RandomForest','GradientBoosting']
TRANSFORMS = ['minmax','standard','quantile','power','skew']
ARMS = {
 'D_patient_patient_full': {'split':'patient','weight':'patient','label':'按患者划分／患者等权'},
}

def save(p, value):
    def default(v):
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,np.ndarray):return v.tolist()
        raise TypeError(type(v).__name__)
    Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=default))

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def weights(g, kind):return patient_weights(g) if kind=='patient' else np.ones(len(g))

def load_data():
    X=pd.read_csv(RUN/'inputs/features.csv',index_col='record_id')
    r=pd.read_csv(RUN/'inputs/records.csv').set_index('record_id').loc[X.index]
    assert X.shape==(455,20) and list(X)==NUM_FULL+CAT and r.patient_id.nunique()==324
    return X,r.observed.to_numpy(),r.patient_id.to_numpy()

def estimator(name,p):
    models={
     'LinearRegression':LinearRegression(n_jobs=1),
     'KNN':PatientWeightedKNNRegressor(),
     'LightGBM':LGBMRegressor(random_state=SEED,n_jobs=1,verbosity=-1,deterministic=True,force_col_wise=True,subsample_freq=1),
     'RandomForest':RandomForestRegressor(random_state=SEED,n_jobs=1),
     'GradientBoosting':GradientBoostingRegressor(random_state=SEED,loss='squared_error'),
     'Ridge':Ridge(),
     'Lasso':Lasso(max_iter=100000,tol=1e-5,random_state=SEED),
     'SVR':SVR(cache_size=128,max_iter=100000),
     'XGBoost':XGBRegressor(objective='reg:squarederror',tree_method='hist',random_state=SEED,n_jobs=1),
     'HistGradientBoosting':HistGradientBoostingRegressor(loss='squared_error',early_stopping=False,random_state=SEED),
    }
    return models[name].set_params(**p)


def check():
    p=json.loads((RUN/'protocol.lock.json').read_text())
    for n,h in {**p['input_hashes'],**p['code_hashes']}.items():assert digest(RUN/n)==h,n
    assert digest(RUN/'candidate_bank.json')==p['candidate_hash']
    assert digest(RUN/'fold_assignments.json')==p['fold_hash']
    return p

def inner_cache(X,y,g,inner,kind):
    cache={t:[] for t in TRANSFORMS+['tree','poly']};audits=[]
    for f,pair in enumerate(inner,1):
        a=np.array(pair['train']);b=np.array(pair['validation'])
        pp=PaperImputer().fit(X.iloc[a]);at,ac=pp.transform(X.iloc[a]);bt,bc=pp.transform(X.iloc[b])
        assert not set(pp.fit_indices_)&set(X.index[b])
        w=weights(g[a],kind);yy=training_target(y[a])
        for t in cache:
            nt=NumericTransform(t).fit(at)
            cache[t].append((np.column_stack([nt.transform(at),ac]),np.column_stack([nt.transform(bt),bc]),yy,w,b))
        audits.append({'inner_fold':f,'train_ids':list(X.index[a]),'validation_ids':list(X.index[b]),
          'patient_overlap':len(set(g[a])&set(g[b])),'training_weight_sum':float(w.sum()),
          'max_patient_weight_sum':float(pd.Series(w).groupby(g[a]).sum().max()),
          'imputer':pp.audit(),'target_MAD_changes':int(np.count_nonzero(yy!=np.log1p(y[a])))})
    return cache,audits

def evaluate(name,candidate,cache,target,score_w):
    predictions=np.empty(len(target));warning_count=0
    try:
        for a,b,y,w,ix in cache[candidate['transform']]:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning)
                m=estimator(name,candidate['params']).fit(a,y,sample_weight=w)
            warning_count+=sum(issubclass(v.category,ConvergenceWarning) for v in caught)
            predictions[ix]=m.predict(b)
        if warning_count or not np.isfinite(predictions).all():
            return None, f'nonconverged={warning_count}, finite={bool(np.isfinite(predictions).all())}'
        return float(np.average((predictions-target)**2,weights=score_w)),None
    except (ValueError,FloatingPointError) as e:
        return None,str(e)

def fit_job(arm,fold):
    check();X,y,g=load_data();spec=ARMS[arm]
    final=fold is None
    tag='final_'+arm if final else f'{arm}_r{fold["repeat"]}_f{fold["fold"]}'
    folder=RUN/'audit/folds'/tag;folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():return tag
    if final:
        tr=np.arange(len(y));te=np.array([],dtype=int)
        inner=[{'train':a.tolist(),'validation':b.tolist()} for a,b in GroupKFold(n_splits=5,shuffle=True,random_state=SEED+999).split(X,y,g)]
    else:
        tr=np.array(fold['train']);te=np.array(fold['test']);inner=fold['inner']
    xt=X.iloc[tr];yt=y[tr];gt=g[tr]
    cache,audit=inner_cache(xt,yt,gt,inner,spec['weight'])
    save(folder/'inner_audit.json',audit)
    bank=json.loads((RUN/'candidate_bank.json').read_text());selections=[]
    for name in FAMILIES:
        path=RUN/'models'/f'{tag}_{name}.joblib'
        if path.exists() and (folder/(name+'_search.json')).exists() and (final or (folder/(name+'_OOF.csv')).exists()):continue
        started=time.time()
        scores=[];errors=[]
        for c in bank[name]:
            score,error=evaluate(name,c,cache,np.log1p(yt),weights(gt,spec['weight']))
            scores.append(score);errors.append(error)
        valid=[i for i,s in enumerate(scores) if s is not None]
        assert valid,(tag,name)
        ix=min(valid,key=lambda i:scores[i]);selected=bank[name][ix]
        model=PaperModel(estimator(name,selected['params']),selected['transform']).fit(xt,yt,weights(gt,spec['weight']))
        model.training_weights_=weights(gt,spec['weight']).copy()
        joblib.dump(model,path,compress=3)
        restored=joblib.load(path)
        test=X.iloc[te] if len(te) else X.iloc[:15]
        np.testing.assert_allclose(restored.predict(test),model.predict(test),atol=1e-10)
        if not final:
            log=model.predict_log(test);raw=np.expm1(log)
            assert np.isfinite(raw).all() and (raw>-1).all()
            pd.DataFrame({'record_id':test.index,'patient_id':g[te],'observed':y[te],
              'prediction':raw,'prediction_log':log,'repeat':fold['repeat'],'fold':fold['fold'],
              'patient_seen_in_training':[p in set(gt) for p in g[te]]}).to_csv(folder/(name+'_OOF.csv'),index=False,float_format='%.17g')
        choice={'family':name,'candidates':bank[name],'inner_log_MSE':scores,'errors':errors,'best_index':ix,
          'selected':selected,'best_log_MSE':scores[ix],'target_MAD_changes':model.training_target_changes_,
          'fit_indices':model.fit_indices_,'train_weight_sum':float(weights(gt,spec['weight']).sum())}
        save(folder/(name+'_search.json'),choice);selections.append(choice['selected'])
        print('DONE',tag,name,round(time.time()-started,1),'s',flush=True)
    save(folder/'complete.json',{'complete':True,'arm':arm,'final':final})
    return tag

def train(workers):
    for subdir in ['models','audit/folds','results']:
        (RUN/subdir).mkdir(parents=True,exist_ok=True)
    check();folds=json.loads((RUN/'fold_assignments.json').read_text())
    # Primary grouped arm is scheduled first; all predeclared arms run regardless of results.
    jobs=[(arm,f) for arm in reversed(ARMS) for f in folds if f['kind']==ARMS[arm]['split']]
    jobs.append(('D_patient_patient_full',None))
    with joblib.parallel_backend('loky',inner_max_num_threads=1):
        done=joblib.Parallel(n_jobs=workers)(joblib.delayed(fit_job)(a,f) for a,f in jobs)
    save(RUN/'audit/training_complete.json',{'jobs':done,'complete':True})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['train']);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    train(a.workers)
