"""Exact grouped interventional SHAP of the frozen fixed-five patient TabPFN.

Enumerate all 32 original-feature coalitions against ALL 368 completed
development records, weighted 1/n within patient. Deduplication caches model
queries; it does not approximate the coalition game or subsample backgrounds.
Explanations concern the fitted classifier on completed inputs, not the MICE
imputation mechanism. Categorical one-hot columns always move together.
"""
from pathlib import Path
import sys, os, time, warnings, math, types
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
RUN = Path(__file__).resolve().parent
TRAIN = RUN.parent / "p_MICE"
sys.path.insert(0, str(TRAIN))
from prl_components import np, pd, joblib, save, digest, weights, load_data

MODEL = TRAIN/'models/fixed5_patient_final_TabPFN.joblib'
SEED = 20261030
ENGLISH = ['Age','Albumin','Sex','Risperidone','Aripiprazole']

def reject_fit(*args, **kwargs):
    raise RuntimeError('Frozen model: refitting or changing preprocessing is forbidden')

def load_frozen():
    d = joblib.load(MODEL)
    assert d['kind']=='patient' and d['feature_set']=='fixed5' and d['name']=='TabPFN'
    assert d['params']=={'N_ensemble_configurations':32,'batch_size_inference':16}
    assert d['training_weight_exception'] and np.all(d['training_weights']==1)
    pre, model = d['preprocessor'], d['model']
    # Serialization omits the pretrained network instance. Restore only the
    # identical saved X/y context; the legacy fit method never trains its NN.
    old_X, old_y = model.X_.copy(), model.y_.copy()
    model.predict_proba(model.X_[:1])
    np.testing.assert_array_equal(old_X, model.X_)
    np.testing.assert_array_equal(old_y, model.y_)
    model.fit = types.MethodType(reject_fit, model)
    for obj in [pre, pre.mice_, pre.mode_, pre.scale_, pre.encoder_]:
        obj.fit = types.MethodType(reject_fit, obj)
    return d

def completed_inputs(pre, X):
    return np.column_stack([pre.mice_.transform(X[pre.numeric_]),
                            pre.mode_.transform(X[pre.categorical_])])

def encode_completed(pre, x):
    return np.column_stack([pre.scale_.transform(np.log1p(x[:,:len(pre.numeric_)])),
                            pre.encoder_.transform(x[:,len(pre.numeric_):])])

def worker_init():
    global _model, _queries
    # The legacy predictor resets warning filters internally, hence filter at
    # the presentation boundary as well. All arithmetic/configuration unchanged.
    warnings.showwarning = lambda *a, **k: None
    _model = load_frozen()['model']
    _queries = np.load(RUN/'audit/unique_encoded_queries.npy', mmap_mode='r')

def worker_chunk(bounds):
    start, end = bounds
    out=RUN/'audit/chunks'/f'{start:07d}_{end:07d}.npy'
    if out.exists():
        a=np.load(out); assert a.shape==(end-start,) and np.isfinite(a).all()
        return start,end,True
    p=_model.predict_proba(np.asarray(_queries[start:end]))[:,1]
    assert p.shape==(end-start,) and np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    tmp=out.with_suffix('.tmp.npy'); np.save(tmp,p); tmp.replace(out)
    return start,end,False

def main():
    import json
    warnings.showwarning = lambda *a, **k: None
    started=time.monotonic()
    for folder in ["audit/chunks", "results"]:
        (RUN / folder).mkdir(parents=True, exist_ok=True)
    # A change in fitted model invalidates intermediate evaluation batches.
    key = digest(MODEL)
    marker = RUN / "audit/model.sha256"
    if not marker.exists() or marker.read_text() != key:
        for part in (RUN / "audit/chunks").glob("*.npy"):
            part.unlink()
        marker.write_text(key)
    d=load_frozen(); pre=d['preprocessor']; model=d['model']
    X,y,g=load_data(); w=weights(g,'patient'); wnorm=w/w.sum()
    features=pre.numeric_+pre.categorical_
    assert features==['年龄','白蛋白','性别','利培酮','阿立哌唑']
    assert list(X.index)==d['train_ids']==pre.fit_ids_
    a=completed_inputs(pre,X); z=pre.transform(X)
    np.testing.assert_array_equal(encode_completed(pre,a),z)
    np.testing.assert_array_equal(z,model.X_)
    np.testing.assert_array_equal(y,model.y_)
    pred=model.predict_proba(z)[:,1].astype(float)
    short=model.predict_proba(z[:17])[:,1].astype(float)
    batch_error=float(np.max(abs(short-pred[:17])))
    assert batch_error < 1e-6

    # Mixed-radix integer keys exactly identify hybrids without rounding.
    n,m=a.shape; codes=[]; values=[]; radices=[]; radix=1
    for j in range(m):
        v,inv=np.unique(a[:,j],return_inverse=True)
        values.append(v);radices.append(radix);codes.append(inv*radix);radix*=len(v)
    assert radix < np.iinfo(np.int64).max
    codes=np.array(codes,dtype=np.int64).T
    def hybrid_keys(mask):
        keep=np.array([(mask>>j)&1 for j in range(m)],bool)
        return codes[:,keep].sum(axis=1)[:,None]+codes[:,~keep].sum(axis=1)[None,:]
    keys=np.unique(np.concatenate([hybrid_keys(mask).ravel() for mask in range(1<<m)]))
    unique_values=np.column_stack([v[(keys//radices[j])%len(v)] for j,v in enumerate(values)])
    queries=encode_completed(pre,unique_values)
    np.save(RUN/'audit/unique_query_keys.npy',keys)
    np.save(RUN/'audit/unique_encoded_queries.npy',queries)
    save(RUN/'audit/preflight.json',{
        'passed':True,'model_sha256':digest(MODEL),'records':n,'patients':len(np.unique(g)),
        'features':features,'encoded_columns':pre.encoded_features_, 'params':d['params'],
        'train_context_equal':True,'preprocessing_equal':True,'post_restore_fit_guard':True,
        'training_unweighted_exception':True,'batch_invariance_max_error':batch_error,
        'background_records':n,'background_sampling':False,'coalitions':1<<m,
        'uncompressed_hybrid_queries':(1<<m)*n*n,'unique_queries':len(keys),
        'score_scale':'P(high prolactin), class 1; identity link',
        'background_weights':'(1/n_patient)/272','importance_weights':'1/n_patient',
        'completed_input_game':True,'grouped_categorical_one_hot':True})
    print(f'Exact SHAP: {n} records, {1<<m} coalitions, {len(keys)} unique queries',flush=True)
    bounds=[(i,min(i+768,len(keys))) for i in range(0,len(keys),768)]
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn'),initializer=worker_init) as pool:
        futures=[pool.submit(worker_chunk,b) for b in bounds]
        for count,f in enumerate(as_completed(futures),1):
            f.result()
            if count%12==0 or count==len(bounds):
                print(f'Queries {count}/{len(bounds)} chunks; elapsed {time.monotonic()-started:.0f}s',flush=True)
    predictions=np.concatenate([np.load(RUN/'audit/chunks'/f'{s:07d}_{e:07d}.npy') for s,e in bounds]).astype(float)
    coalition=np.empty((n,1<<m))
    for mask in range(1<<m):
        k=hybrid_keys(mask); ix=np.searchsorted(keys,k)
        np.testing.assert_array_equal(keys[ix],k)
        coalition[:,mask]=predictions[ix]@wnorm
    base=float(np.average(pred,weights=w))
    np.testing.assert_allclose(coalition[:,0],base,atol=1e-6,rtol=0)
    np.testing.assert_allclose(coalition[:,-1],pred,atol=1e-6,rtol=0)
    phi=np.zeros((n,m))
    for j in range(m):
        for mask in range(1<<m):
            if mask&(1<<j):continue
            size=mask.bit_count()
            coefficient=1/(m*math.comb(m-1,size))
            phi[:,j]+=coefficient*(coalition[:,mask|(1<<j)]-coalition[:,mask])
    additive_error=float(np.max(abs(base+phi.sum(axis=1)-pred)))
    assert additive_error<2e-6
    importance=np.average(abs(phi),axis=0,weights=w)
    order=np.argsort(-importance,kind='stable')
    np.savez_compressed(RUN/'audit/shap_arrays.npz',values=phi,base=base,
        prediction=pred,importance=importance,order=order,feature_values=a,
        weights=w,coalition_values=coalition,unique_predictions=predictions,
        record_ids=X.index.to_numpy(str),patient_ids=np.asarray(g,dtype=str))
    result=pd.DataFrame({'rank':np.arange(1,m+1),'feature':np.asarray(features)[order],
        'feature_English':np.asarray(ENGLISH)[order],'mean_abs_SHAP_patient_weighted':importance[order],
        'mean_abs_SHAP_percentage_points':100*importance[order]})
    result.to_csv(RUN/'results/SHAP重要性排序.csv',index=False,encoding='utf-8-sig')
    records=pd.DataFrame({'record_id':X.index,'patient_id':g,'patient_weight':w,
        'observed_class':y,'predicted_high_prolactin_probability':pred,'SHAP_base':base,
        'SHAP_sum':phi.sum(axis=1)})
    for j,name in enumerate(features):
        records['SHAP_'+name]=phi[:,j];records['completed_'+name]=a[:,j]
    records.to_csv(RUN/'results/逐记录SHAP值.csv',index=False,encoding='utf-8-sig')
    save(RUN/'audit/SHAP_metadata.json',{'features':features,'English':ENGLISH,'order':order,'model_sha256':digest(MODEL),'source_model':MODEL.name,'params':d['params'],
        'base_probability':base,'max_additive_error':additive_error,'seconds':time.monotonic()-started,
        'method':'Exact grouped interventional Shapley enumeration; all 32 coalitions; full patient-weighted empirical background',
        'background_records':n,'patients':len(np.unique(g)),'all_predictions_descriptive_development_only':True,
        'retrained':False,'retuned':False,'changed_preprocessing':False,
        'beeswarm':'one dot per record; dot density is not patient weighted; ranking and background are patient weighted',
        'scope':'Manuscript Figure 3A importance bar and Figure 3B positive-class beeswarm; separate PDFs; no dependence figures'})
    print(result.to_string(index=False),flush=True)
    print(f'Complete; additivity error {additive_error:.3g}',flush=True)

if __name__=='__main__': main()
