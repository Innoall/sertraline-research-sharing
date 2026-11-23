from prl_components import *
from preprocessing import FixedMICEPreprocessor
import argparse, warnings, time
from sklearn.exceptions import ConvergenceWarning

def check():
    p=json.loads((RUN/'protocol.lock.json').read_text())
    for n,h in {**p['input_hashes'],**p['code_hashes']}.items():assert digest(RUN/n)==h,n
    assert digest(RUN/'candidate_bank.json')==p['candidate_hash']
    assert digest(RUN/'fold_assignments.json')==p['fold_hash']
    return p

def cache_one(f):
    path=RUN/'audit/cache'/f"{f['name']}.joblib"
    if path.exists():return f['name']+' cached'
    X,y,g=load_data();tr=np.array(f['train']);te=np.array(f['test'],dtype=int)
    cache=[];audits=[]
    for pair in f['inner']:
        a=tr[pair['train']];b=tr[pair['validation']]
        pp=FixedMICEPreprocessor(f["kind"],f["feature_set"]).fit(X.iloc[a],y[a],g[a])
        assert not set(pp.fit_ids_)&(set(X.index[b])|set(X.index[te]))
        cache.append({'train_X':pp.transform(X.iloc[a]),'validation_X':pp.transform(X.iloc[b]),
            'train_y':y[a],'train_w':weights(g[a],f['kind']),'validation':pair['validation']})
        audits.append(pp.audit())
    pp=FixedMICEPreprocessor(f["kind"],f["feature_set"]).fit(X.iloc[tr],y[tr],g[tr])
    outer={'preprocessor':pp,'train_X':pp.transform(X.iloc[tr]),'test_X':pp.transform(X.iloc[te]) if len(te) else None,
           'train_y':y[tr],'train_w':weights(g[tr],f['kind'])}
    joblib.dump({'inner':cache,'outer':outer},path,compress=3)
    save(RUN/'audit/cache'/f"{f['name']}.json",{'fold':f,'inner':audits,'outer':pp.audit()})
    return f['name']+' prepared'

def train_one(f,name):
    slug=name.replace(' ','_');dest=RUN/'audit/fits'/f"{f['name']}_{slug}.json"
    if dest.exists():return f['name']+' '+name+' cached'
    t=time.time();X,y,g=load_data();tr=np.array(f['train']);te=np.array(f['test'],dtype=int)
    cache=joblib.load(RUN/'audit/cache'/f"{f['name']}.joblib")
    candidates=json.loads((RUN/'candidate_bank.json').read_text())[name]
    rows=[];best=-np.inf;chosen=0;warns=[]
    for j,p in enumerate(candidates):
        pred=np.full(len(tr),-1,dtype=int)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            for c in cache['inner']:
                model=fit_model(name,p,c['train_X'],c['train_y'],c['train_w'])
                pred[c['validation']]=model.predict(c['validation_X'])
        assert (pred>=0).all()
        score=accuracy_score(y[tr],pred,sample_weight=weights(g[tr],f['kind']))
        conv=sum(issubclass(w.category,ConvergenceWarning) for w in caught)
        rows.append({'candidate':j,'inner_accuracy':float(score),'convergence_warnings':conv})
        if score>best+1e-12:best=score;chosen=j
    o=cache['outer'];p=candidates[chosen]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model=fit_model(name,p,o['train_X'],o['train_y'],o['train_w'])
        pred=model.predict(o['test_X']).astype(int) if len(te) else np.array([],dtype=int)
    modelpath=RUN/'models'/f"{f['name']}_{slug}.joblib"
    joblib.dump({'preprocessor':o['preprocessor'],'model':model,'params':p,'name':name,'feature_set':f['feature_set'],
        'kind':f['kind'],'train_ids':list(X.index[tr]),'training_weights':o['train_w'] if name!='TabPFN' else np.ones(len(tr)),
        'training_weight_exception':name=='TabPFN' and f['kind']=='patient'},modelpath,compress=3)
    save(dest,{'fold_name':f['name'],'kind':f['kind'],'repeat':f['repeat'],'fold':f['fold'],'model':name,'feature_set':f['feature_set'],
        'candidate_results':rows,'selected':chosen,'params':p,'inner_accuracy':best,
        'test_ids':list(X.index[te]),'test_predictions':pred,'outer_fit_convergence_warnings':sum(issubclass(w.category,ConvergenceWarning) for w in caught),
        'model_file':str(modelpath.relative_to(RUN)),'elapsed_seconds':time.time()-t})
    return f"{f['name']} {name} done {time.time()-t:.1f}s"

def run(action,workers,family):
    for folder in ['audit/cache', 'audit/fits', 'models', 'results']:
        (RUN / folder).mkdir(parents=True, exist_ok=True)
    check();folds=json.loads((RUN/'fold_assignments.json').read_text())
    if action=='cache':tasks=[joblib.delayed(cache_one)(f) for f in folds]
    else:
        names=['TabPFN'] if family=='tab' else [n for n in FAMILIES if n!='TabPFN'] if family=='regular' else FAMILIES
        tasks=[joblib.delayed(train_one)(f,n) for f in folds for n in names]
    with joblib.parallel_config(backend='loky',inner_max_num_threads=1):
        for msg in joblib.Parallel(n_jobs=workers,return_as='generator_unordered')(tasks):print(msg,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['cache','train']);p.add_argument('--workers',type=int,default=8);p.add_argument('--family',choices=['all','regular','tab'],default='all');a=p.parse_args()
    run(a.action,a.workers,a.family)
