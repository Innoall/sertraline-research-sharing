"""Explain the unchanged Top30 model, with nine named features plus Others."""
from pathlib import Path
import sys
TOPK = Path(__file__).resolve().parents[2] / "topk"
sys.path.insert(0, str(TOPK))
from topk_components import *
RUN = Path(__file__).resolve().parent
import hashlib,json,platform,pickle
from contextlib import ExitStack
from unittest.mock import patch
import joblib,shap,sklearn
from mice_support import IterativeImputer,BayesianRidge,imputer_audit

LABELS={'尿素':'Urea','阿托伐他汀钙':'Atorvastatin','喹硫平':'Quetiapine','氯氮平':'Clozapine','性别':'Sex','日剂量':'Daily dose','身高':'Height','直接胆红素':'Direct bilirubin','AST(天)':'AST',
 '肌酐':'Creatinine','HDL':'HDL','血糖':'Blood glucose','LDL':'LDL','AST/ALT':'AST/ALT',
 '鲁拉西酮':'Lurasidone','尿酸':'Uric acid','加巴喷丁':'Gabapentin','年龄':'Age','球蛋白':'Globulin',
 '总胆固醇':'Total cholesterol','给药频次':'Dosing frequency','丙戊酸':'Valproate','阿普唑仑':'Alprazolam',
 '普萘洛尔':'Propranolol','苯海索':'Trihexyphenidyl','总蛋白':'Total protein',
 '阿立哌唑':'Aripiprazole','吸烟（0=不吸烟，1=吸烟）':'Smoking','谷维素':'Oryzanol','利培酮':'Risperidone'}
def save_json(path,v):Path(path).write_text(json.dumps(v,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()))
def csv(frame,path):frame.to_csv(path,index=False,encoding='utf-8-sig')
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    for subdirectory in ['audit','results']:
        (RUN/subdirectory).mkdir(parents=True,exist_ok=True)
    model_path = TOPK/'reference/models/patient_final_K30.joblib'
    lock = {'model_sha256': digest(model_path)}
    model = joblib.load(model_path)
    x=pd.read_csv(TOPK/'inputs/features.csv',index_col='record_id');features=model.feature_names_in_
    r=pd.read_csv(TOPK/'inputs/records.csv').set_index('record_id').loc[x.index]
    y=r.observed.to_numpy();g=r.patient_id.to_numpy();w=patient_weights(g)
    assert len(x)==455 and len(set(g))==324 and model.n_features_in_==len(features)==30
    assert set(features)<=set(LABELS) and model.fit_indices_==list(x.index)
    np.testing.assert_array_equal(w,model.training_weights_)
    search=json.loads((RUN/'inputs/training_search_K30.json').read_text());bank=json.loads((TOPK/'candidate_bank.json').read_text())
    best=min((i for i,v in enumerate(search['inner_log_MSE']) if v is not None),key=lambda i:search['inner_log_MSE'][i])
    assert best==search['best_index'] and bank[best]==search['selected']
    assert model.alpha==search['selected']['params']['alpha']
    assert model.transform==search['selected']['transform']=='power'
    assert model.selected_features_==search['selected_features']
    np.testing.assert_allclose(model.imputer_.mice_.source_input_,x[model.imputer_.numeric_],equal_nan=True,atol=1e-12,rtol=0)
    assert model.imputer_.fit_indices_==model.design_.fit_indices_==list(x.index)
    before=hashlib.sha256(pickle.dumps(model)).hexdigest()
    guards=ExitStack()
    for cls in [TopKLassoModel,SubsetImputer,SubsetTransform,NumericTransform,Lasso,StandardScaler,IterativeImputer,BayesianRidge,SimpleImputer,OneHotEncoder,PowerTransformer]:
        guards.enter_context(patch.object(cls,'fit',side_effect=AssertionError('No fitting during SHAP')))
    z=model.design_.transform(x[features]);pred=model.predict_log(x[features])
    mu=np.average(z,axis=0,weights=w);cov=np.cov(z,rowvar=False,aweights=w)
    explainer=shap.LinearExplainer(model.estimator_,(mu,cov))
    assert explainer.feature_perturbation=='interventional'
    ex=explainer(z);base=float(explainer.expected_value)
    np.testing.assert_allclose(ex.values,(z-mu)*model.estimator_.coef_,atol=1e-12,rtol=0)
    phi=np.column_stack([ex.values[:,model.imputer_.blocks_[f]].sum(1) for f in features])
    imp=np.average(abs(phi),axis=0,weights=w);order=np.argsort(-imp,kind='stable');top=order[:9];other=order[9:]
    top_names=[features[j] for j in top]
    assert len(other)==21 and (imp[top]>0).all()
    display=np.column_stack([phi[:,top],phi[:,other].sum(1)])
    np.testing.assert_allclose(base+phi.sum(1),pred,atol=1e-12,rtol=0)
    np.testing.assert_allclose(base+display.sum(1),pred,atol=1e-12,rtol=0)
    np.testing.assert_allclose(np.average(phi,axis=0,weights=w),0,atol=1e-12)
    np.testing.assert_allclose(base,np.average(pred,weights=w),atol=1e-12)
    a,_=model.imputer_.transform(x[features]);filled=pd.DataFrame(a,columns=model.imputer_.numeric_,index=x.index)
    cats=model.imputer_.categorical_.transform(x[model.imputer_.categorical_cols_])
    for j,f in enumerate(model.imputer_.categorical_cols_):filled[f]=cats[:,j]
    filled=filled[features].astype(float);v=filled[top_names].to_numpy()
    ids=pd.DataFrame({'record_label':x.index,'patient_label':g,'patient_weight':w})
    ranking=pd.DataFrame([{'rank':rank+1,'feature':features[j],'English':LABELS[features[j]],'mean_abs_SHAP_patient_weighted':imp[j],
                          'displayed_individually':rank<9} for rank,j in enumerate(order)])
    csv(ranking,RUN/'results/SHAP_importance_all30.csv')
    csv(pd.DataFrame({'feature':top_names+['Others'],'English':[LABELS[f] for f in top_names]+['Others'],
                      'mean_abs_SHAP_patient_weighted':np.average(abs(display),axis=0,weights=w)}),RUN/'results/SHAP_importance_top9_plus_Others.csv')
    csv(pd.concat([ids,pd.DataFrame(phi,columns=features)],axis=1),RUN/'results/SHAP_values_all30_log1p.csv')
    csv(pd.concat([ids,pd.DataFrame(display,columns=top_names+['Others'])],axis=1),RUN/'results/SHAP_values_top9_plus_Others.csv')
    csv(pd.concat([ids,filled.reset_index(drop=True)],axis=1),RUN/'results/imputed_values_all30.csv')
    predictions=ids.copy();predictions['observed_ng_mL']=y;predictions['predicted_log1p']=pred;predictions['predicted_ng_mL']=np.expm1(pred);predictions['baseline_log1p']=base
    csv(predictions,RUN/'results/final_model_predictions_descriptive.csv')
    sorted_idx=np.argsort(pred,kind='stable');cumulative=np.cumsum(w[sorted_idx])/w.sum();codes,_=pd.factorize(g,sort=True)
    cases=[];used=set()
    for tag,q in [('low',.1),('middle',.5),('high',.9)]:
        target=pred[sorted_idx[min(np.searchsorted(cumulative,q),len(x)-1)]]
        i=next(i for i in np.argsort(abs(pred-target),kind='stable') if codes[i] not in used)
        used.add(codes[i]);cases.append({'case':tag,'row_index':int(i),'record_label':x.index[i],'patient_label':g[i],
            'selection_quantile':q,'predicted_log1p':pred[i],'predicted_ng_mL':np.expm1(pred[i]),'observed_ng_mL':y[i]})
    csv(pd.DataFrame(cases),RUN/'results/individual_cases.csv')
    representatives=[]
    for group in np.unique(codes):
        ix=np.flatnonzero(codes==group);ix=ix[np.argsort(pred[ix],kind='stable')];representatives.append(int(ix[len(ix)//2]))
    representatives=np.array(sorted(representatives,key=lambda i:pred[i]))
    decision=representatives[np.linspace(0,len(representatives)-1,30).round().astype(int)]
    assert len(set(g[decision]))==30
    csv(predictions.iloc[decision],RUN/'results/decision_cases.csv')
    np.savez_compressed(RUN/'audit/shap_arrays.npz',values=phi,encoded_values=ex.values,display_values=display,top_feature_values=v,
        imputed_all30=filled.to_numpy(),design=z,background_mean=mu,weights=w,base=base,prediction_log=pred,observed=y,
        importance=imp,order=order,top_indices=top,other_indices=other,decision_indices=decision,patient_codes=codes)
    oof=pd.read_csv(TOPK/'reference/all_OOF_predictions.csv');oof=oof[oof.K==30].copy()
    assert len(oof)==1365;oof['patient_weight']=oof.record_id.map(pd.Series(w,index=x.index))
    csv(oof,RUN/'results/K30_nested_CV_predictions.csv')
    scores=pd.read_csv(TOPK/'reference/performance_per_repeat.csv');csv(scores[scores.K==30],RUN/'results/K30_performance_per_repeat.csv')
    guards.close()
    assert hashlib.sha256(pickle.dumps(model)).hexdigest()==before
    save_json(RUN/'audit/SHAP_metadata.json',{'status':'passed','input_variables':30,'displayed_individual_variables':9,'aggregate_remaining_variables':21,
        'encoded_columns':z.shape[1],'n_records':455,'n_patients':324,'alpha':model.alpha,'transform':model.transform,
        'fit_guards':11,'no_model_refitting':True,'no_new_tuning':True,'model_sha256':lock['model_sha256'],'base_log1p':base,
        'source_variable_order':features,'top9':top_names,'Others_features':[features[j] for j in other],
        'display_English':[LABELS[f] for f in top_names]+['Others'],'nonzero_source_variables':int((imp>0).sum()),
        'SHAP_additivity_error':float(abs(base+phi.sum(1)-pred).max()),'grouping_additivity_error':float(abs(base+display.sum(1)-pred).max()),
        'Others_bar_definition':'Patient-weighted mean absolute value of the signed sum of 21 remaining SHAP contributions',
        'Others_beeswarm_color':'Grey: no single feature value exists for this aggregated contribution',
        'scope':'Interventional SHAP for processed linear model inputs; does not decompose cross-variable MICE mechanics or imply causation',
        'imputer':imputer_audit(model.imputer_.mice_),'explanation_cohort':'development','external_data_used':False,
        'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'shap':shap.__version__}})
    print('Top9:',', '.join(top_names),'Others: 21 variables',flush=True)
    print('Exact stored Top30 model; patient-weighted SHAP additivity verified.',flush=True)
if __name__=='__main__':main()
