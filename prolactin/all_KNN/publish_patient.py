from prl_components import *
from run_prolactin import check

def main():
    check();assert json.loads((RUN/'audit/verification.json').read_text())['status']=='passed'
    p=pd.read_csv(RUN/'audit/performance_per_repeat.csv');assert set(p.scheme)=={'patient'}
    keys=['Accuracy','Precision_weighted','Recall_macro','F1_weighted'];visible=[];numeric=[]
    for name in FAMILIES:
        a=p[p.model==name];assert len(a)==3 and set(a.repeat)=={1,2,3}
        mean=a[keys].mean();sd=a[keys].std(ddof=0)
        visible.append({'方案':'按患者划分／患者等权','模型':name,**{k:f'{mean[k]:.4f} ± {sd[k]:.4f}' for k in keys},
                        '说明':'训练不加权；按患者1/n评价' if name=='TabPFN' else ''})
        numeric.append({'model':name,**{k:float(mean[k]) for k in keys},**{k+'_SD':float(sd[k]) for k in keys}})
    pd.DataFrame(visible).to_csv(RUN/'results/method_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(numeric).to_csv(RUN/'audit/summary_mean_and_SD.csv',index=False)
    print(pd.DataFrame(visible).to_string(index=False))

if __name__=='__main__':main()
