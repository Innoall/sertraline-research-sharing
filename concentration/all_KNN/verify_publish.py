"""Replay saved fits, verify weights/selection and publish patient-only results."""
from train_compare import *

LABELS={'R2_log':'R²（ln）','R2_raw':'R²（原始）','MAE_log':'MAE（ln）','MAE_raw':'MAE（原始，ng/mL）',
        'MRE_log':'MRE（ln）','MRE_raw':'MRE（原始）','RMSE_log':'RMSE（ln）','RMSE_raw':'RMSE（原始，ng/mL）',
        'agreement_log':'IR（ln，一致性指数）','agreement_raw':'IR（原始，一致性指数）'}

def main():
    protocol=check();X,y,g=load_data();folds=json.loads((RUN/'fold_assignments.json').read_text())
    assert (RUN/'audit/training_complete.json').exists()
    assert len(list((RUN/'models').glob('*.joblib')))==160
    bank=json.loads((RUN/'candidate_bank.json').read_text());allp=[];split=[];finals=[];parameters=[]
    invalid=0;fits=0;max_error=0.;mad_changes=0
    plans=[(f'D_patient_patient_full_r{f["repeat"]}_f{f["fold"]}',f) for f in folds]+[('final_D_patient_patient_full',None)]
    for tag,f in plans:
        folder=RUN/'audit/folds'/tag;assert (folder/'complete.json').exists()
        tr=np.array(f['train']) if f else np.arange(len(X));te=np.array(f['test']) if f else np.array([],int)
        assert not set(g[tr])&set(g[te])
        inner=json.loads((folder/'inner_audit.json').read_text())
        assert len(inner)==5
        for a in inner:
            assert a['patient_overlap']==0
            np.testing.assert_allclose(a['max_patient_weight_sum'],1.)
            assert not set(a['train_ids'])&set(a['validation_ids'])
            assert (set(a['train_ids'])|set(a['validation_ids']))==set(X.index[tr])
            mad_changes+=a['target_MAD_changes']
        split.append({'plan':tag,'train_records':len(tr),'validation_records':len(te),'patient_overlap':0})
        for name in FAMILIES:
            path=RUN/'models'/f'{tag}_{name}.joblib';m=joblib.load(path)
            assert m.fit_indices_==list(X.index[tr])==m.imputer_.fit_indices_
            assert m.feature_names_in_==list(X) and m.n_features_in_==49
            np.testing.assert_allclose(m.imputer_.knn_._fit_X,m.imputer_.scaler_.transform(X.iloc[tr][NUM_FULL]),equal_nan=True)
            np.testing.assert_array_equal(m.training_weights_,weights(g[tr],'patient'))
            if name=='KNN':np.testing.assert_array_equal(m.estimator_.sample_weight_,weights(g[tr],'patient'))
            s=json.loads((folder/(name+'_search.json')).read_text())
            assert s['candidates']==bank[name]
            good=[i for i,v in enumerate(s['inner_log_MSE']) if v is not None]
            best=min(good,key=lambda i:s['inner_log_MSE'][i])
            assert s['best_index']==best and s['selected']==bank[name][best]
            assert s['fit_indices']==list(X.index[tr])
            np.testing.assert_allclose(s['train_weight_sum'],len(np.unique(g[tr])))
            fits+=5*len(bank[name]);invalid+=sum(e is not None for e in s['errors'])
            selected={'plan':tag,'model':name,'transform':s['selected']['transform'],'parameters':s['selected']['params'],
                      'inner_log_MSE':s['best_log_MSE'],'training_target_changes':s['target_MAD_changes']}
            parameters.append(selected)
            if len(te):
                a=pd.read_csv(folder/(name+'_OOF.csv')).set_index('record_id').loc[X.index[te]]
                # OOF CSV retains the prior %.17g serialization; parsing it can
                # differ from the source CSV by one floating-point unit.
                np.testing.assert_allclose(a.observed,y[te],rtol=1e-14,atol=1e-12)
                np.testing.assert_array_equal(a.patient_id,g[te])
                assert not a.patient_seen_in_training.any()
                p=m.predict(X.iloc[te]);z=m.predict_log(X.iloc[te])
                np.testing.assert_allclose(p,a.prediction,rtol=1e-12,atol=1e-10)
                np.testing.assert_allclose(z,a.prediction_log,rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose(np.expm1(z),p,rtol=1e-12,atol=1e-12)
                max_error=max(max_error,float(max(abs(p-a.prediction))))
                a=a.reset_index();a['model']=name;allp.append(a)
            else:
                finals.append(selected|{'model_file':str(path.relative_to(RUN)),'sha256':digest(path),'features':list(X)})
    assert fits==protocol['planned_new_inner_fits']
    predictions=pd.concat(allp,ignore_index=True);repeat=[];w=weights(g,'patient')
    for (name,rep),a in predictions.groupby(['model','repeat']):
        assert len(a)==455 and a.record_id.is_unique
        a=a.set_index('record_id').loc[X.index];p=a.prediction.to_numpy();z=a.prediction_log.to_numpy()
        scores=metrics(y,p,w)
        for suffix,true,pred in [('raw',y,p),('log',np.log1p(y),z)]:
            mse=np.average((true-pred)**2,weights=w);center=np.average(true,weights=w)
            reference={'R2':1-mse/np.average((true-center)**2,weights=w),
                       'MAE':np.average(abs(true-pred),weights=w),'MRE':np.average(abs(true-pred)/true,weights=w),
                       'RMSE':np.sqrt(mse),'agreement':1-mse/np.average((abs(pred-center)+abs(true-center))**2,weights=w)}
            for k,v in reference.items():np.testing.assert_allclose(scores[k+'_'+suffix],v,rtol=1e-11,atol=1e-11)
        repeat.append({'model':name,'repeat':rep,**scores})
    perf=pd.DataFrame(repeat);assert len(perf)==30 and len(predictions)==13650
    visible=[];numeric=[]
    for name in FAMILIES:
        a=perf[perf.model==name];assert len(a)==3 and set(a.repeat)=={1,2,3}
        mean=a[list(LABELS)].mean();sd=a[list(LABELS)].std(ddof=0)
        visible.append({'方案':'按患者划分／患者等权','模型':name,**{label:f'{mean[k]:.4f} ± {sd[k]:.4f}' for k,label in LABELS.items()}})
        numeric.append({'model':name,**{k:float(mean[k]) for k in LABELS},**{k+'_SD':float(sd[k]) for k in LABELS}})
    pd.DataFrame(visible).to_csv(RUN/'results/method_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(numeric).to_csv(RUN/'audit/summary_mean_and_SD.csv',index=False)
    perf.to_csv(RUN/'audit/performance_per_repeat.csv',index=False)
    predictions.to_csv(RUN/'audit/all_OOF_predictions.csv',index=False)
    pd.DataFrame(split).to_csv(RUN/'audit/split_check.csv',index=False)
    save(RUN/'audit/final_models.json',finals);save(RUN/'audit/all_selected_parameters.json',parameters)
    save(RUN/'audit/verification.json',{'status':'passed','saved_models_checked':160,'outer_models_replayed':150,
         'prediction_rows':len(predictions),'patient_overlap':0,'inner_candidate_fits':fits,'invalid_candidates':invalid,
         'metric_sets_independently_checked':30,'saved_prediction_max_error':max_error,'inner_training_MAD_changes':mad_changes,
         'external_data_used':False})
    print(pd.DataFrame(visible)[['模型','R²（ln）','R²（原始）']].to_string(index=False))

if __name__=='__main__':main()
