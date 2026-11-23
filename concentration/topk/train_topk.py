"""Patient-grouped, patient-weighted nested Lasso comparisons for fixed Top K."""
from topk_components import *
import argparse, hashlib, json, shutil, time
import joblib
from sklearn.model_selection import GroupKFold

ARM='D_patient_patient_full'

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,value):
    def default(v):
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,Path):return str(v)
        raise TypeError(type(v).__name__)
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=default));temp.replace(p)

def load_data():
    X=pd.read_csv(RUN/'inputs/features.csv',index_col='record_id')
    r=pd.read_csv(RUN/'inputs/records.csv').set_index('record_id').loc[X.index]
    assert X.shape==(455,49) and list(X)==FEATURES and r.patient_id.nunique()==324
    return X,r.observed.to_numpy(),r.patient_id.to_numpy()

def check():
    p=json.loads((RUN/'protocol.lock.json').read_text())
    for n,h in {**p['input_hashes'],**p['code_hashes']}.items():assert digest(RUN/n)==h,n
    assert digest(RUN/'candidate_bank.json')==p['candidate_hash']
    assert digest(RUN/'fold_assignments.json')==p['fold_hash']
    return p

def evaluate(candidate,cache,logtarget,w):
    pred=np.full(len(logtarget),np.nan)
    try:
        for entry in cache[candidate['transform']]:
            m=fit_lasso(candidate['params']['alpha'],entry['train_X'],entry['train_y'],entry['train_w'])
            pred[entry['validation']]=m.predict(entry['validation_X'])
        assert np.isfinite(pred).all()
        return float(np.average((pred-logtarget)**2,weights=w)),None
    except (ValueError,FloatingPointError) as e:return None,str(e)

def fit_job(f):
    check();folder=RUN/'audit/folds'/f['name'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return f['name']+' cached'
    X,y,g=load_data();tr=np.array(f['train']);te=np.array(f['test'],dtype=int)
    xt=X.iloc[tr];yt=y[tr];gt=g[tr];w=patient_weights(gt)
    started=time.time();outer_rank,rank_model=rank_features(xt,yt,w)
    inner_ranks=[];inner_meta=[]
    for pair in f['inner']:
        a=np.array(pair['train']);b=np.array(pair['validation']);ww=patient_weights(gt[a])
        rank,_=rank_features(xt.iloc[a],yt[a],ww)
        assert not set(rank['training_ids'])&(set(xt.index[b])|set(X.index[te]))
        inner_ranks.append(rank)
        inner_meta.append({'train_ids':list(xt.index[a]),'validation_ids':list(xt.index[b]),
            'patient_overlap':len(set(gt[a])&set(gt[b])),'train_weight_sum':float(ww.sum()),
            'train_patients':len(set(gt[a]))})
    save(folder/'rankings.json',{'outer':outer_rank,'inner':inner_ranks,'inner_audit':inner_meta})
    joblib.dump(rank_model,RUN/'audit/ranking_models'/f"{f['name']}.joblib",compress=3)
    bank=json.loads((RUN/'candidate_bank.json').read_text());searches=[]
    for k in KS:
        path=folder/f'K{k}_search.json';modelpath=RUN/'models'/f"{f['name']}_K{k}.joblib"
        if path.exists() and modelpath.exists() and (not len(te) or (folder/f'K{k}_OOF.csv').exists()):
            searches.append(json.loads(path.read_text()));continue
        cache={t:[] for t in TRANSFORMS};preprocessing_audit=[]
        for pair,rank in zip(f['inner'],inner_ranks):
            a=np.array(pair['train']);b=np.array(pair['validation']);selected=rank['ranking'][:k]
            cols=ordered_features(selected)
            pp=SubsetImputer(selected).fit(xt.iloc[a][cols])
            assert pp.fit_indices_==list(xt.index[a]) and len(pp.features_)==k
            for method in TRANSFORMS:
                design=SubsetTransform(pp,method).fit(xt.iloc[a][cols])
                cache[method].append({'train_X':design.transform(xt.iloc[a][cols]),
                    'validation_X':design.transform(xt.iloc[b][cols]),'train_y':training_target(yt[a]),
                    'train_w':patient_weights(gt[a]),'validation':b})
            preprocessing_audit.append({'training_ids':pp.fit_indices_,'selected_features':selected,
                'numeric_imputation_inputs':pp.numeric_,'categorical_imputation_inputs':pp.categorical_cols_,
                'encoded_columns':pp.encoded_count_,
                'mice':imputer_audit(pp.mice_) if pp.numeric_ else None})
        scores=[];errors=[]
        for candidate in bank:
            score,error=evaluate(candidate,cache,np.log1p(yt),w);scores.append(score);errors.append(error)
        valid=[i for i,s in enumerate(scores) if s is not None];assert valid,(f['name'],k)
        best=min(valid,key=lambda i:scores[i]);selected=bank[best]
        model=TopKLassoModel(outer_rank['ranking'][:k],selected['params']['alpha'],selected['transform']).fit(xt,yt,w)
        joblib.dump(model,modelpath,compress=3)
        if len(te):
            pred=model.predict_log(X.iloc[te]);raw=np.expm1(pred)
            assert np.isfinite(raw).all() and (raw>-1).all()
            pd.DataFrame({'record_id':X.index[te],'patient_id':g[te],'observed':y[te],
                'prediction':raw,'prediction_log':pred,'K':k,'repeat':f['repeat'],'fold':f['fold']}).to_csv(
                    folder/f'K{k}_OOF.csv',index=False,float_format='%.17g')
        result={'K':k,'inner_log_MSE':scores,'errors':errors,'best_index':best,'selected':selected,
            'best_log_MSE':scores[best],'selected_features':model.selected_features_,'fit_indices':model.fit_indices_,
            'training_weight_sum':float(w.sum()),'target_MAD_changes':model.training_target_changes_,
            'inner_preprocessing':preprocessing_audit,
            'outer_mice':imputer_audit(model.imputer_.mice_) if model.imputer_.numeric_ else None}
        save(path,result);searches.append(result)
        print('DONE',f['name'],'K',k,round(time.time()-started,1),'s',flush=True)
    auto=min([s for s in searches if s['K'] in REQUESTED_K],key=lambda s:(s['best_log_MSE'],s['K']))
    save(folder/'selection.json',{'inner_selected_K':auto['K'],'inner_log_MSE':auto['best_log_MSE'],
        'selected':auto['selected'],'choice_pool':REQUESTED_K,'uses_outer_test':False})
    save(folder/'complete.json',{'complete':True,'fold':f['name'],'K':KS})
    return f['name']+' done'

def train(workers):
    for subdir in ['models','audit/ranking_models','audit/folds']:
        (RUN/subdir).mkdir(parents=True,exist_ok=True)
    check();folds=json.loads((RUN/'fold_assignments.json').read_text())
    with joblib.parallel_config(backend='loky',inner_max_num_threads=1):
        for result in joblib.Parallel(n_jobs=workers,return_as='generator_unordered')(
            joblib.delayed(fit_job)(f) for f in folds):print(result,flush=True)
    save(RUN/'audit/training_complete.json',{'complete':True,'jobs':16,'fixed_K_models':160,'ranking_models':16})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['train']);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    train(a.workers)
