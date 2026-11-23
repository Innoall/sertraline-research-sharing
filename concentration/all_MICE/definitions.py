"""Patient-weighted, fold-local preprocessing and bounded concentration prediction."""
from pathlib import Path
import os,sys
RUN=Path(__file__).resolve().parent
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator,RegressorMixin,TransformerMixin,clone
from sklearn.preprocessing import OneHotEncoder

CAT=['性别','给药频次','吸烟（0=不吸烟，1=吸烟）','饮酒（0=不饮酒，1=饮酒）',
     '喹硫平','丙戊酸','劳拉西泮','利培酮','奥氮平','普萘洛尔','阿托伐他汀钙','阿普唑仑','氯氮平','苯海索',
     '谷维素','碳酸锂','右佐匹克隆','阿立哌唑','米氮平','奥沙西泮','拉莫三嗪','氯硝西泮','加巴喷丁','鲁拉西酮']
NUM_BASE=['年龄','日剂量','身高','体重','BMI','尿酸','尿素','肌酐','AST(天)','ALT（丙）','AST/ALT','血糖','球蛋白',
       '白蛋白','总蛋白','直接胆红素','间接胆红素','总胆红素','LDL','HDL','总胆固醇','甘油三酯']
NUM_FULL=NUM_BASE+['LBM','肌酐清除率','泌乳素']
EXCLUDED_SOURCE_COLUMNS=['执行日期','报告时间','诊断信息（1=抑郁；2=其他）']
EXCLUDED_FEATURE_MARKERS=EXCLUDED_SOURCE_COLUMNS+['执行_','报告_','报告间隔小时']


def patient_weights(groups):
    groups=np.asarray(groups)
    _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
    weights=1./counts[inverse]
    sums=np.bincount(inverse,weights=weights)
    np.testing.assert_allclose(sums,1.,atol=1e-12)
    return weights


