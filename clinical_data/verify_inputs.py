"""Compare rebuilt patient groups, outcomes, weights and feature matrices with every model input."""
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_inputs import DATA, build


def read(path):
    return pd.read_csv(path, index_col='record_id', float_precision='round_trip')


def verify(model_input, model_records, features, records):
    expected, labels = read(model_input), read(model_records)
    assert expected.index.equals(features.index) and expected.columns.equals(features.columns)
    assert labels.index.equals(records.index) and labels.patient_id.equals(records.patient_id)
    np.testing.assert_allclose(expected.to_numpy(),features.to_numpy(),rtol=1e-13,atol=1e-13,equal_nan=True)
    for col in records.columns.drop('patient_id'):
        np.testing.assert_allclose(labels[col],records[col],rtol=1e-13,atol=1e-13)


def main():
    root = DATA.parent
    datasets = build()
    for name, (features, records) in datasets.items():
        task, role, *subset = name.split('_')
        if role == 'development':
            paths = [root/task/(subset[0]+'_'+method)/'inputs' for method in ('KNN','MICE')]
            if name == 'concentration_development_all':
                paths.append(root/task/'topk'/'inputs')
            for path in paths:
                verify(path/'features.csv',path/'records.csv',features,records)
        else:
            path = root/'external'/'data'
            verify(path/(task+'_features.csv'),path/(task+'_records.csv'),features,records)
        print(f'{name}: verified {len(records)} records, {records.patient_id.nunique()} patients')
    for stage in ('development_all','external'):
        table_c = pd.read_csv(DATA/f'concentration_{stage}.csv')
        table_p = pd.read_csv(DATA/f'prolactin_{stage}.csv')
        paired = table_c[['sample_code','patient_code']].merge(
            table_p[['sample_code','patient_code']],on='sample_code',validate='one_to_one')
        assert (paired.patient_code_x == paired.patient_code_y).all()
        print(f'{stage}: {len(paired)} shared tests match across tasks')
    for task in ('concentration','prolactin'):
        train = pd.read_csv(DATA/f'{task}_development_all.csv')
        test = pd.read_csv(DATA/f'{task}_external.csv')
        for key in ('patient_code','sample_code'):
            assert set(train[key]).isdisjoint(test[key])
    print('Development and temporal test sets are patient-disjoint for each outcome.')


if __name__ == '__main__':
    main()
