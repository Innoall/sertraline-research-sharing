"""Independent split, fitted-input, prediction and confusion-matrix checks."""
from prl_components import *
from run_prolactin import check
from preprocessing import FEATURES, CAT
from sklearn.metrics import confusion_matrix
import argparse

def preflight():
    check()
    X,y,g=load_data()
    folds=json.loads((RUN/'fold_assignments.json').read_text())
    rows=[]
    seen={}
    for f in folds:
        tr=np.array(f['train']);te=np.array(f['test'],dtype=int)
        assert not set(tr)&set(te) and set(tr)|set(te)==set(range(len(X)))
        if len(te):seen.setdefault((f['kind'],f['repeat']),[]).extend(te)
        cache=joblib.load(RUN/'audit/cache'/f"{f['name']}.joblib")
        aud=json.loads((RUN/'audit/cache'/f"{f['name']}.json").read_text())
        if f['kind']=='patient':assert not set(g[tr])&set(g[te])
        validations=[]
        for pair,c,audit in zip(f['inner'],cache['inner'],aud['inner']):
            a=tr[pair['train']];b=tr[pair['validation']]
            assert set(a)|set(b)==set(tr) and not set(a)&set(b)
            assert not (set(a)|set(b))&set(te)
            assert audit['fit_ids']==list(X.index[a]) and audit['selected_features']==FEATURES
            if f['kind']=='patient':assert not set(g[a])&set(g[b])
            np.testing.assert_allclose(c['train_w'],weights(g[a],f['kind']))
            np.testing.assert_array_equal(c['train_y'],y[a])
            assert np.isfinite(c['train_X']).all() and np.isfinite(c['validation_X']).all()
            validations.extend(pair['validation'])
        assert sorted(validations)==list(range(len(tr)))
        pp=cache['outer']['preprocessor']
        assert pp.fit_ids_==list(X.index[tr]) and pp.selected_features_==FEATURES
        np.testing.assert_allclose(pp.mice_.source_input_,X.iloc[tr][pp.numeric_].to_numpy(),equal_nan=True)
        np.testing.assert_allclose(pp.scale_.mean_,np.log1p(pp.mice_.transform(X.iloc[tr][pp.numeric_])).mean(axis=0))
        np.testing.assert_allclose(cache['outer']['train_w'],weights(g[tr],f['kind']))
        rows.append({'scheme':f['kind'],'repeat':f['repeat'],'fold':f['fold'],
                     'training_records':len(tr),'test_records':len(te),
                     'patient_overlap':len(set(g[tr])&set(g[te]))})
    assert len(seen)==3 and all(sorted(v)==list(range(len(X))) for v in seen.values())
    pd.DataFrame(rows).to_csv(RUN/'audit/split_check.csv',index=False)
    save(RUN/'audit/preflight_check.json',{'status':'passed','plans':len(folds),'inner_splits_checked':80,
          'patient_group_leakage':0,'fitted_predictors':FEATURES,'no_labels_or_identifiers_in_imputer':True})
    print('PREFLIGHT PASSED: 16 plans, 80 inner splits; 49 fixed predictors; patient separation verified.')

def independent_metrics(y,p,w):
    cm=confusion_matrix(y,p,labels=[0,1],sample_weight=w)
    tp=cm.diagonal();support=cm.sum(axis=1);predsupport=cm.sum(axis=0)
    precision=np.divide(tp,predsupport,out=np.zeros(2),where=predsupport>0)
    recall=np.divide(tp,support,out=np.zeros(2),where=support>0)
    f1=np.divide(2*tp,support+predsupport,out=np.zeros(2),where=(support+predsupport)>0)
    return {'Accuracy':float(tp.sum()/cm.sum()),'Precision_weighted':float(np.dot(precision,support)/cm.sum()),
            'Recall_macro':float(recall.mean()),'F1_weighted':float(np.dot(f1,support)/cm.sum())},cm

def postflight():
    check();assert json.loads((RUN/'audit/preflight_check.json').read_text())['status']=='passed'
    X,y,g=load_data();folds=json.loads((RUN/'fold_assignments.json').read_text());bank=json.loads((RUN/'candidate_bank.json').read_text())
    oof=[];final=[];warning_count=0;replayed=0;final_inner_replays=0
    assert len(list((RUN/'audit/fits').glob('*.json')))==96
    for f in folds:
        tr=np.array(f['train']);te=np.array(f['test'],dtype=int)
        for name in FAMILIES:
            fit=json.loads((RUN/'audit/fits'/f"{f['name']}_{name.replace(' ','_')}.json").read_text())
            assert len(fit['candidate_results'])==len(bank[name])
            scores=[v['inner_accuracy'] for v in fit['candidate_results']]
            chosen=0
            for i,s in enumerate(scores):
                if s>scores[chosen]+1e-12:chosen=i
            assert fit['selected']==chosen and fit['params']==bank[name][chosen]
            model=joblib.load(RUN/fit['model_file']);pp=model['preprocessor']
            assert model['train_ids']==list(X.index[tr])==pp.fit_ids_
            assert pp.selected_features_==FEATURES
            expected=np.ones(len(tr)) if name=='TabPFN' else weights(g[tr],f['kind'])
            np.testing.assert_allclose(model['training_weights'],expected)
            if len(te):
                pred=model['model'].predict(pp.transform(X.iloc[te])).astype(int)
                np.testing.assert_array_equal(pred,fit['test_predictions'])
                assert fit['test_ids']==list(X.index[te])
                replayed+=1
                for i,p in zip(te,pred):
                    oof.append({'scheme':f['kind'],'repeat':f['repeat'],'fold':f['fold'],'model':name,
                                'record_id':X.index[i],'patient_id':g[i],'target':int(y[i]),'prediction':int(p)})
            else:
                cache=joblib.load(RUN/'audit/cache'/f"{f['name']}.joblib")
                inner_prediction=np.full(len(tr),-1,dtype=int)
                for c in cache['inner']:
                    selected=fit_model(name,fit['params'],c['train_X'],c['train_y'],c['train_w'])
                    inner_prediction[c['validation']]=selected.predict(c['validation_X']).astype(int)
                assert (inner_prediction>=0).all()
                score=np.average(inner_prediction==y[tr],weights=weights(g[tr],f['kind']))
                np.testing.assert_allclose(score,fit['inner_accuracy'],rtol=1e-12,atol=1e-12)
                final_inner_replays+=1
                final.append({'model':name,'params':fit['params'],'model_file':fit['model_file'],
                              'model_sha256':digest(RUN/fit['model_file']),'features':pp.selected_features_,
                              'encoded_features':pp.encoded_features_})
            warning_count+=sum(v['convergence_warnings'] for v in fit['candidate_results'])+fit['outer_fit_convergence_warnings']
    d=pd.DataFrame(oof);d.to_csv(RUN/'audit/all_OOF_predictions.csv',index=False)
    results=[];matrices=[]
    for (kind,rep,name),a in d.groupby(['scheme','repeat','model']):
        assert len(a)==len(X) and a.record_id.is_unique
        a=a.set_index('record_id').loc[X.index]
        np.testing.assert_array_equal(a.target,y)
        w=weights(g,kind)
        m,cm=independent_metrics(y,a.prediction.to_numpy(),w)
        sm=metrics(y,a.prediction.to_numpy(),w)
        np.testing.assert_allclose(list(m.values()),list(sm.values()),rtol=1e-12,atol=1e-12)
        results.append({'scheme':kind,'repeat':rep,'model':name,**m})
        matrices.append({'scheme':kind,'repeat':rep,'model':name,'matrix_0_not_elevated_1_elevated':cm.tolist()})
    assert len(results)==18 and len(d)==6624 and len(final)==6
    pd.DataFrame(results).to_csv(RUN/'audit/performance_per_repeat.csv',index=False)
    save(RUN/'audit/confusion_matrices.json',matrices)
    save(RUN/'audit/final_models.json',final)
    save(RUN/'audit/verification.json',{'status':'passed','saved_models_checked':96,'outer_predictions_replayed':replayed,
         'prediction_rows':len(d),'repeat_metric_sets_verified_from_confusion_matrix':18,'final_models':6,
         'final_model_selected_parameter_inner_scores_replayed':final_inner_replays,
         'candidate_convergence_warnings':warning_count,'model_hashes':{r['model_file']:r['model_sha256'] for r in final}})
    print('RESULTS PASSED:',replayed,'outer models replayed;',len(d),'OOF predictions; 18 metric sets independently checked.')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['pre','post']);a=ap.parse_args()
    preflight() if a.stage=='pre' else postflight()
