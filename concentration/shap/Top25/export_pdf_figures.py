"""One standalone PDF per chart; all derive from the saved 25-input model."""
from explain_trained_model import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.text import Text

import os
FONT_PATH = os.environ.get('TIMES_NEW_ROMAN_TTF') or font_manager.findfont('Times New Roman', fallback_to_default=False)
font_manager.fontManager.addfont(FONT_PATH)
assert font_manager.FontProperties(fname=FONT_PATH).get_name()=='Times New Roman'
# Match the latest prolactin PDFs by text role, rather than adding five
# points to this older export's different starting sizes.
plt.rcParams.update({'font.family':'Times New Roman','font.size':16,'axes.titlesize':19,
    'axes.labelsize':16,'xtick.labelsize':15,'ytick.labelsize':17,
    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
    'ps.fonttype':42,'savefig.facecolor':'white'})
BLUE='#1f77b4';RED='#ef1763';NEG='#168ed0';INK='#243746'
SCALE='SHAP value'

def footer(fig,text):fig.text(.02,.025,text,ha='left',va='bottom',fontsize=14,color='#4b5563',linespacing=1.5)
def clean(ax):ax.spines[['top','right']].set_visible(False);ax.tick_params(length=3,color='#9ca3af')

def match_prolactin_typography(fig,name):
    """Restore matched sizes even where SHAP internally overrides rcParams."""
    fig.canvas.draw()
    for text in fig.findobj(match=Text):
        text.set_fontfamily('Times New Roman');text.set_fontsize(16)
    for text in fig.texts:
        text.set_fontsize(14 if text.get_position()[1]<.10 else 19 if text is fig._suptitle else 16)
    for index,ax in enumerate(fig.axes):
        is_beeswarm=name.startswith('02_') and index==0
        is_colorbar=getattr(ax,'_colorbar',None) is not None
        ax.title.set_fontsize(19)
        ax.xaxis.label.set_fontsize(18 if is_beeswarm else 16)
        ax.yaxis.label.set_fontsize(17 if is_colorbar else 16)
        for text in ax.get_xticklabels():text.set_fontsize(16 if is_beeswarm else 15)
        feature_axis=any(word in name for word in ['SHAP重要性','SHAP蜂群','SHAP决策','SHAP贡献热图','SHAP瀑布','SHAP个体'])
        for text in ax.get_yticklabels():text.set_fontsize(16 if is_colorbar else 18 if is_beeswarm else 17 if feature_axis else 15)
        legend=ax.get_legend()
        if legend:
            for text in legend.get_texts():text.set_fontsize(16)
    fig.canvas.draw()
    if 'SHAP瀑布图' in name:
        # Recheck arrow labels at their final size. SHAP initially positions
        # these at 12 pt, so a short arrow may no longer hold a 16 pt label.
        main=fig.axes[0];renderer=fig.canvas.get_renderer()
        for text in main.texts:
            y=text.get_position()[1]
            if not (y==int(y) and 0<=y<10):continue
            if colors.to_rgba(text.get_color())[:3]!=(1.,1.,1.):continue
            for patch in main.patches:
                if type(patch).__name__!='FancyArrow':continue
                xy=patch.get_xy();centre=(xy[:,1].min()+xy[:,1].max())/2
                if abs(centre-y)>1e-9:continue
                arrow_box=patch.get_window_extent(renderer)
                if text.get_window_extent(renderer).width+12>arrow_box.width:
                    positive=text.get_text().startswith('+')
                    edge=xy[:,0].max() if positive else xy[:,0].min()
                    display=main.transData.transform((edge,y))
                    display[0]+=8 if positive else -8
                    x=main.transData.inverted().transform(display)[0]
                    text.set_position((x,y));text.set_ha('left' if positive else 'right')
                    text.set_color(RED if positive else NEG)
                break
        fig.canvas.draw()
    return [{'text':t.get_text(),'size_pt':float(t.get_fontsize()),'family':t.get_fontfamily()}
            for t in fig.findobj(match=Text) if t.get_text()]

def main(importance_only=False):
    for subdirectory in ['PDF单图_不含依赖图','audit/previews']:
        (RUN/subdirectory).mkdir(parents=True,exist_ok=True)
    d=np.load(RUN/'audit/shap_arrays.npz');meta=json.loads((RUN/'audit/SHAP_metadata.json').read_text())
    allphi=d['values'];phi=d['display_values'];v=d['top_feature_values'];top=d['top_indices']
    imp=np.average(abs(phi),axis=0,weights=d['weights']);names=meta['display_English'];base=float(d['base'])
    pred=d['prediction_log'];n=len(pred);order=np.argsort(pred,kind='stable')
    manifest=[]
    def output(fig,name,caption):
        text_styles=match_prolactin_typography(fig,name)
        pdf=RUN/'PDF单图_不含依赖图'/f'{name}.pdf';preview=RUN/'audit/previews'/f'{name}.png'
        fig.savefig(pdf,bbox_inches='tight',metadata={'Title':name,'Subject':caption,
            'Keywords':'MICE;Lasso;25 predictors;patient weighted;SHAP;log1p'})
        fig.savefig(preview,dpi=150,bbox_inches='tight')
        plt.close(fig)
        manifest.append({'pdf':str(pdf.relative_to(RUN)),'preview':str(preview.relative_to(RUN)),
            'caption':caption,'scientific_panels':1,'model_variables':25,
            'font_family':'Times New Roman','typography_reference':'21_TabPFN latest PDF style',
            'title_pt':19,'body_pt':16,'footer_pt':14,'text_styles':text_styles})
        print('Saved',name,flush=True)

    fig,ax=plt.subplots(figsize=(10.8,8.5));fig.subplots_adjust(left=.30,right=.95,bottom=.25,top=.88)
    ax.barh(range(10),imp,color=BLUE,height=.72);ax.set_yticks(range(10),names);ax.set_ylim(9.65,-.65)
    ax.set_xlim(0,imp.max()*1.22)
    for j,num in enumerate(imp):ax.text(num+imp.max()*.017,j,f'{num:.3f}',va='center',fontsize=10,color=INK)
    ax.set_xlabel('Patient-weighted mean |SHAP|')
    ax.set_title('25-variable Lasso: top 9 SHAP features + Others',pad=18);clean(ax)
    footer(fig,'Model inputs: all 25 variables. Nine named features plus Others (the signed sum of the remaining 16).\nBars show patient-weighted mean absolute contributions; each patient has total weight 1.')
    output(fig,'01_SHAP重要性_前9及Others','Patient-weighted mean absolute grouped SHAP; top9 plus signed sum of other16.')
    if importance_only:
        previous=json.loads((RUN/'audit/figure_manifest.json').read_text())
        updated={item['pdf']:item for item in manifest}
        save_json(RUN/'audit/figure_manifest.json',[updated.get(item['pdf'],item) for item in previous])
        return

    # Explicitly subset only the visualized explanation. All25 contributions
    # have already been computed and saved. No feature selection or refit.
    ex10=shap.Explanation(values=phi[:,:10],base_values=np.full(n,base),data=np.column_stack([v,np.full(n,np.nan)]),feature_names=names)
    fig,ax=plt.subplots(figsize=(11.5,8.5));fig.subplots_adjust(left=.29,right=.92,bottom=.25,top=.88)
    np.random.seed(20261029)
    shap.plots.beeswarm(ex10,max_display=10,order=np.arange(10),clustering=False,
        show=False,ax=ax,plot_size=None,s=13,alpha=.85,color_bar=True,group_remaining_features=False)
    ax.set_xlabel(SCALE);ax.set_title('25-variable Lasso: SHAP summary (top 9 + Others)',pad=18)
    footer(fig,'Each dot is one measurement (455 records / 324 patients); dot density is not patient-weighted.\nSHAP background/ranking use 1/n weights. Colors: imputed named features; grey: Others.')
    output(fig,'02_SHAP蜂群图_前9及Others','Top nine global features plus Others; one dot per measurement; weighted background and ordering; Others shown in grey.')

    ids=d['decision_indices'];fig=plt.figure(figsize=(11.5,9.5))
    # Ordered smallest-to-largest from baseline upward; other16 is explicitly
    # retained as the first increment so endpoints remain model predictions.
    shap.decision_plot(base,phi[ids],feature_names=names,feature_order=np.arange(9,-1,-1),
        show=False,auto_size_plot=False,alpha=.6,title='25-variable Lasso: decision paths')
    fig=plt.gcf();fig.subplots_adjust(left=.29,right=.94,bottom=.25,top=.82)
    plt.gca().set_xlabel('Cumulative model output')
    footer(fig,'Thirty measurements from different patients, selected across the prediction distribution.\nNine named features plus the signed sum of the other 16 contributions reconstruct each prediction.')
    output(fig,'03_SHAP决策图_前9及Others','30 distinct patients; top9 plus other16 contributions; complete additive paths.')

    fig,ax=plt.subplots(figsize=(12.4,8.5));fig.subplots_adjust(left=.27,right=.83,bottom=.25,top=.88)
    lim=float(abs(phi).max());cmap=colors.LinearSegmentedColormap.from_list('signed_SHAP',[NEG,'white',RED])
    im=ax.imshow(phi[order].T,aspect='auto',cmap=cmap,vmin=-lim,vmax=lim,
        interpolation='nearest',extent=(-.5,n-.5,9.5,-.5))
    ax.set_yticks(range(10),names);ax.set_xlabel('Measurements ordered by model prediction')
    ax.set_title('25-variable Lasso: SHAP contribution heatmap',pad=18)
    cax=fig.add_axes([.86,.25,.018,.63]);fig.colorbar(im,cax=cax).set_label(SCALE)
    footer(fig,'Each column is one measurement. Others is their signed contribution sum.\nRed increases and blue decreases the log prediction; white indicates zero contribution.')
    output(fig,'04_SHAP贡献热图_前9及Others','Contributions across all455 measurements; other16 signed aggregate; not an interaction heatmap.')

    fig,ax=plt.subplots(figsize=(10.2,6.7));fig.subplots_adjust(left=.15,right=.96,bottom=.29,top=.86)
    ax.plot(np.arange(n),pred[order],color=INK,lw=1.6,label='Model prediction')
    ax.axhline(base,color='#7b8794',ls='--',lw=1.2,label='Patient-weighted SHAP baseline')
    ax.set_xlim(-.5,n-.5);ax.set_xlabel('Measurements ordered by model prediction')
    ax.set_ylabel('Model prediction');ax.set_title('25-variable Lasso: ordered predictions',pad=15)
    ax.legend(frameon=False,loc='upper left',fontsize=10);clean(ax)
    footer(fig,'All 455 final-model predictions in the development cohort.\nThis descriptive curve is not an independent validation result.')
    output(fig,'05_25变量模型预测值排序曲线','Descriptive development-cohort predictions, shown separately from the heatmap.')

    cases=pd.read_csv(RUN/'results/individual_cases.csv')
    for count,row in enumerate(cases.to_dict('records')):
        i=int(row['row_index']);case=row['case'];record=row['record_label']
        cn={'low':'低','middle':'中','high':'高'}[case];stem=f'{6+2*count:02d}_{cn}预测水平_SHAP瀑布图'
        # Show the same nine global features in every example. Remaining16 is
        # aggregated before plotting, not silently dropped. Names include the
        # original-scale imputed values; no fabricated value for the aggregate.
        labels=[f'{v[i,j]:.4g} = {names[j]}' for j in range(9)]+['Others']
        ex=shap.Explanation(values=phi[i],base_values=base,feature_names=labels)
        shap.plots.waterfall(ex,max_display=10,show=False)
        fig=plt.gcf();fig.set_size_inches(12.8,9.5);fig.subplots_adjust(left=.40,right=.95,bottom=.22,top=.70)
        main=fig.axes[0];local_order=np.argsort(-abs(phi[i]));zero_rows={9-k for k,j in enumerate(local_order) if phi[i,j]==0}
        # SHAP's split top labels use fixed offsets that overlap with larger
        # type. Keep the same values as single, vertically separated labels.
        for extra in list(fig.axes[1:]):fig.delaxes(extra)
        main.text(base,1.025,f'E[f(X)] = {base:.3f}',transform=main.get_xaxis_transform(),
            ha='center',va='bottom',color='#6b7280')
        main.text(pred[i],1.105,f'f(x) = {pred[i]:.3f}',transform=main.get_xaxis_transform(),
            ha='center',va='bottom',color=INK)
        for patch in list(main.patches):
            if type(patch).__name__=='FancyArrow':
                xy=patch.get_xy();yy=(xy[:,1].min()+xy[:,1].max())/2
                if any(abs(yy-r)<1e-9 for r in zero_rows):patch.remove()
        for text in main.texts:
            yy=text.get_position()[1]
            if yy==int(yy) and 0<=yy<10:
                j=local_order[9-int(yy)];num=phi[i,j]
                text.set_text(f'{num:+.3f}' if abs(num)>=.0005 else f'{num:+.2g}' if num!=0 else '0.000')
                if num==0:text.set_color('#6b7280')
        fig.suptitle(f'25-variable Lasso: waterfall / {record} ({case} prediction)',y=.96,fontsize=14)
        fig.text(.40,.89,f"Predicted C = {row['predicted_ng_mL']:.2f} ng/mL; observed C = {row['observed_ng_mL']:.2f} ng/mL",fontsize=16,color=INK)
        fig.text(.40,.83,'Model output and contributions',fontsize=16,color=INK)
        footer(fig,'Nine global top features plus the signed sum for the other 16 variables.\nDevelopment example chosen by predicted percentile, without selecting on outcomes or errors.')
        output(fig,stem,f'{case} prediction example; fixed global top9 + sum of other16; exact prediction reconstruction.')

        local_order=np.argsort(-abs(phi[i]),kind='stable');values=phi[i,local_order]
        fig,ax=plt.subplots(figsize=(11.8,9));fig.subplots_adjust(left=.30,right=.94,bottom=.25,top=.79)
        ax.barh(range(10),values,color=[RED if v>0 else NEG if v<0 else '#aeb5bc' for v in values],height=.7)
        ax.set_yticks(range(10),[names[j] for j in local_order]);ax.invert_yaxis();ax.axvline(0,color='#9ca3af',lw=.8)
        maximum=max(abs(values).max(),.01);ax.set_xlim(min(values.min(),0)-maximum*.25,max(values.max(),0)+maximum*.25)
        for k,num in enumerate(values):
            label=f'{num:+.3f}' if abs(num)>=.0005 else f'{num:+.2g}' if num!=0 else '0.000'
            ax.text(num+(.02*maximum if num>=0 else -.02*maximum),k,label,va='center',ha='left' if num>=0 else 'right',fontsize=10)
        ax.set_xlabel(SCALE);ax.set_title(f'25-variable Lasso: contributions / {record} ({case})',pad=15);clean(ax)
        fig.text(.30,.89,f'Base {base:.4f} + contributions {phi[i].sum():+.4f} = prediction {pred[i]:.4f}',fontsize=16,color=INK)
        footer(fig,'Red increases and blue decreases the log prediction. Others is a signed sum.\nThis is an individual contribution bar chart, not an interaction-effect plot.')
        output(fig,f'{7+2*count:02d}_{cn}预测水平_SHAP个体贡献图',f'Signed contributions: top9 global features plus other16, {case} prediction example.')

    # Reuse the same model family's saved honest validation, never K10 scores.
    oof=pd.read_csv(RUN/'results/K25_nested_CV_predictions.csv');one=oof[oof['repeat']==1]
    performance=pd.read_csv(RUN/'results/K25_performance_per_repeat.csv');assert len(one)==455
    for num,scale,cn in [(12,'log','ln尺度'),(13,'raw','原始尺度')]:
        actual=np.log1p(one.observed.to_numpy()) if scale=='log' else one.observed.to_numpy()
        predicted=one.prediction_log.to_numpy() if scale=='log' else one.prediction.to_numpy()
        label='value' if scale=='log' else 'C (ng/mL)';w=one.patient_weight.to_numpy()
        scores=performance[f'R2_{scale}'];r1=float(performance.loc[performance['repeat']==1,f'R2_{scale}'].iloc[0])
        recomputed=1-np.average((actual-predicted)**2,weights=w)/np.average((actual-np.average(actual,weights=w))**2,weights=w)
        np.testing.assert_allclose(recomputed,r1,atol=1e-12,rtol=0)
        lo=min(actual.min(),predicted.min());hi=max(actual.max(),predicted.max());pad=.04*(hi-lo)
        fig,ax=plt.subplots(figsize=(10.2,9.5));fig.subplots_adjust(left=.16,right=.94,bottom=.30,top=.87)
        points=ax.scatter(actual,predicted,s=24*w,alpha=.55,color=BLUE,edgecolors='none');assert len(points.get_offsets())==455
        ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],ls='--',lw=1,color=RED)
        ax.set_xlim(lo-pad,hi+pad);ax.set_ylim(lo-pad,hi+pad);ax.set_aspect('equal')
        ax.set_xlabel(f'Observed {label}');ax.set_ylabel(f'Predicted {label}');clean(ax)
        ax.set_title(f"25-variable Lasso: nested CV / {'log1p' if scale=='log' else 'original'} scale",pad=17)
        ax.text(.04,.96,f'Repeat 1: weighted R² = {r1:.4f}\nAcross 3 repeats: R² = {scores.mean():.4f} ± {scores.std(ddof=0):.4f}',
            transform=ax.transAxes,va='top',fontsize=10,bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'})
        footer(fig,'All 455 out-of-fold predictions from repeat 1; point area is proportional to 1/n.\nMean ± SD uses 3 complete repetitions (population SD). No outliers are removed.\nTop 25 selection, preprocessing and tuning are fitted separately inside each training fold.')
        output(fig,f'{num:02d}_25变量患者分组验证_{cn}预测散点图','K25 patient-grouped nested CV; repeat1 scatter and complete three-repeat R2 summary.')

    assert len(manifest)==13
    save_json(RUN/'audit/figure_manifest.json',manifest)
    print('Complete: 13 separate PDFs; no combined or dependence figures.',flush=True)

if __name__=='__main__':main()
