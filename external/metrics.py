"""Original patient-weighted functions used for both external analyses."""
import numpy as np

def regression_metrics(y,p,w):
    result={}
    for suffix,a,b in [('raw',y,p),('log',np.log1p(y),np.log1p(p))]:
        center=np.average(a,weights=w);mse=np.average((a-b)**2,weights=w)
        variance=np.average((a-center)**2,weights=w)
        agreement_den=np.average((np.abs(b-center)+np.abs(a-center))**2,weights=w)
        result.update({f'R2_{suffix}':float(1-mse/variance),
            f'MAE_{suffix}':float(np.average(np.abs(a-b),weights=w)),
            f'MRE_{suffix}':float(np.average(np.abs(a-b)/a,weights=w)),
            f'RMSE_{suffix}':float(np.sqrt(mse)),f'agreement_{suffix}':float(1-mse/agreement_den)})
    return result

def classification_metrics(y,p,w):
    cm=np.bincount(2*y+p,weights=w,minlength=4).reshape(2,2)
    support=cm.sum(axis=1);predicted=cm.sum(axis=0);tp=np.diag(cm)
    precision=np.divide(tp,predicted,out=np.zeros(2),where=predicted>0)
    recall=np.divide(tp,support,out=np.zeros(2),where=support>0)
    f1=np.divide(2*tp,predicted+support,out=np.zeros(2),where=(predicted+support)>0)
    return {'Accuracy':float(tp.sum()/cm.sum()),'Precision_weighted':float(np.dot(precision,support)/cm.sum()),
            'Recall_macro':float(recall.mean()),'F1_weighted':float(np.dot(f1,support)/cm.sum())}
