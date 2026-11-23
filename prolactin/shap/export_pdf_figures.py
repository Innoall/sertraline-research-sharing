"""The two SHAP figure types in manuscript Figure 3, exported separately."""
from explain_trained_model import RUN, np, save, ENGLISH
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
import shap

from pathlib import Path
import argparse
FONT_PATH = font_manager.findfont('Times New Roman', fallback_to_default=False)
plt.rcParams.update({'font.family':'Times New Roman','font.size':11,
    'axes.titlesize':14,'axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':12,
    'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white',
    'axes.spines.top':False,'axes.spines.right':False})

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', action='store_true', help='Draw the stored SHAP values')
    args = parser.parse_args()
    (RUN / 'PDF单图_不含依赖图').mkdir(exist_ok=True)
    (RUN / 'audit/previews').mkdir(exist_ok=True, parents=True)
    d=np.load(RUN / ('reference' if args.reference else 'audit') / 'shap_arrays.npz'); order=d['order']; phi=d['values'][:,order]
    names=np.asarray(ENGLISH)[order].tolist(); importance=d['importance'][order]
    manifest=[]
    def output(fig,stem,caption):
        # SHAP sets some text sizes internally. Enlarge every actual text
        # object by 5 pt from the original (3 pt above the previous export),
        # including its color bar.
        fig.canvas.draw()
        text_styles=[]
        for text in fig.findobj(match=Text):
            old_size=float(text.get_fontsize())
            text.set_fontfamily('Times New Roman')
            text.set_fontsize(old_size+5)
            if text.get_text():
                text_styles.append({'text':text.get_text(),'before_pt':old_size,
                    'after_pt':float(text.get_fontsize()),'family':text.get_fontfamily()})
        fig.canvas.draw()
        pdf=RUN/'PDF单图_不含依赖图'/f'{stem}.pdf'
        png=RUN/'audit/previews'/f'{stem}.png'
        fig.savefig(pdf,bbox_inches='tight',metadata={'Title':stem,'Subject':caption,
            'Keywords':'TabPFN;prolactin;SHAP;patient weights;p<0.05'})
        fig.savefig(png,dpi=160,bbox_inches='tight')
        plt.close(fig)
        manifest.append({'pdf':str(pdf.relative_to(RUN)),'preview':str(png.relative_to(RUN)),
            'caption':caption,'scientific_panels':1,'features':5,
            'font_family':'Times New Roman','font_size_increase_pt':5,
            'increase_from_previous_pt':3,'text_styles':text_styles})

    fig,ax=plt.subplots(figsize=(8.8,5.9))
    fig.subplots_adjust(left=.24,right=.95,top=.86,bottom=.29)
    ax.barh(np.arange(5),importance,color='#2879b3',height=.68)
    ax.set_yticks(np.arange(5),names);ax.set_ylim(4.65,-.65)
    ax.set_xlim(0,float(importance.max())*1.25)
    for j,v in enumerate(importance):
        ax.text(v+importance.max()*.02,j,f'{v:.4f}',ha='left',va='center',fontsize=11)
    ax.set_xlabel('Patient-weighted mean |SHAP value| (probability)')
    ax.set_title('TabPFN: SHAP feature importance',pad=18)
    ax.tick_params(axis='y',length=0);ax.tick_params(axis='x',length=3,color='#999999')
    fig.text(.05,.065,'Outcome: high prolactin (class 1). Five predictors from the supplied p < 0.05 file.\nEach patient has total weight 1 across all measurements.',fontsize=9,color='#4b5563',linespacing=1.5)
    output(fig,'01_SHAP重要性条形图',
        'Mean absolute probability-scale SHAP values, weighted 1/n within patient. '
        'Exact grouped interventional SHAP of the frozen final TabPFN; all 368 records / 272 patients.')

    ex=shap.Explanation(values=phi,base_values=np.full(len(phi),float(d['base'])),
        data=d['feature_values'][:,order],feature_names=names)
    fig,ax=plt.subplots(figsize=(10,6.3))
    fig.subplots_adjust(left=.24,right=.92,top=.86,bottom=.29)
    np.random.seed(20261030)
    shap.plots.beeswarm(ex,max_display=5,order=np.arange(5),clustering=False,
        show=False,ax=ax,plot_size=None,s=15,alpha=.8,color_bar=True,
        group_remaining_features=False,color_bar_label='Feature value')
    ax.set_title('TabPFN: SHAP summary',pad=18)
    ax.set_xlabel('SHAP value for high-prolactin probability')
    fig.text(.05,.058,
        'Each dot is one measurement; dot density is not patient-weighted.\n'
        'Background and feature order use patient weights (1/n). Red = higher value / male / medication use.',
        fontsize=9,color='#4b5563',linespacing=1.5)
    output(fig,'02_SHAP蜂群图',
        'Probability-scale SHAP for high prolactin. One dot per measurement (368 records / 272 patients); '
        'background and ordering use 1/n patient weights, while dot density is unweighted. '
        'Red indicates higher completed original-scale values; medication red=1, blue=0; sex red=male (1), blue=female (0).')
    assert len(manifest)==2
    save(RUN/'audit/figure_manifest.json',manifest)
    print('Exported two separate single-panel PDFs.',flush=True)

if __name__=='__main__':main()
