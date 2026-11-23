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

CAT=['给药频次', '喹硫平', '谷维素', '碳酸锂', '阿立哌唑']
NUM_FULL=['年龄', '日剂量', '身高', '肌酐清除率', 'AST(天)', 'ALT（丙）', '血糖', '球蛋白', '白蛋白', '总蛋白', '直接胆红素', '间接胆红素', '总胆红素', 'LDL', '总胆固醇']
NUM_BASE=NUM_FULL.copy()
EXCLUDED_SOURCE_COLUMNS=['执行日期','报告时间','诊断信息（1=抑郁；2=其他）']
EXCLUDED_FEATURE_MARKERS=EXCLUDED_SOURCE_COLUMNS+['执行_','报告_','报告间隔小时']


def patient_weights(groups):
    groups=np.asarray(groups)
    _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
    weights=1./counts[inverse]
    sums=np.bincount(inverse,weights=weights)
    np.testing.assert_allclose(sums,1.,atol=1e-12)
    return weights


