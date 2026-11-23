"""Recompute held-out predictions at the recorded optimum or rerun the complete search."""
from pathlib import Path
import argparse
import json
import sys
import subprocess

ROOT = Path(__file__).resolve().parent
ARMS = ('all_KNN', 'all_MICE', 'p_KNN', 'p_MICE')


def refit(arm, model_names):
    folder = ROOT / arm
    sys.path.insert(0, str(folder))
    import numpy as np
    import pandas as pd
    from prl_components import load_data, fit_model, weights, FAMILIES, metrics
    from run_prolactin import check
    import preprocessing
    check()
    preprocessors = [v for k, v in vars(preprocessing).items()
                     if isinstance(v, type) and v.__module__ == 'preprocessing']
    assert len(preprocessors) == 1
    construct = preprocessors[0]
    X, target, groups = load_data()
    records = pd.read_csv(folder / 'inputs/records.csv').set_index('record_id').loc[X.index]
    np.testing.assert_allclose(records.patient_weight, weights(groups, 'patient'))
    folds = json.loads((folder / 'fold_assignments.json').read_text())
    selected = json.loads((folder / 'reference/selected_parameters.json').read_text())
    original = pd.read_csv(folder / 'reference/all_OOF_predictions.csv')
    repeat_metrics = pd.read_csv(folder / 'reference/performance_per_repeat.csv')
    output = []
    for fold in folds:
        train = np.array(fold['train'])
        test = np.array(fold['test'], dtype=int)
        assert not set(groups[train]).intersection(groups[test])
        for inner in fold['inner']:
            assert not set(groups[train[inner['train']]]).intersection(groups[train[inner['validation']]])
        if not len(test):
            continue
        names = FAMILIES if not model_names else model_names
        pp = construct('patient', fold['feature_set']).fit(X.iloc[train], target[train], groups[train])
        Ztr, Zte = pp.transform(X.iloc[train]), pp.transform(X.iloc[test])
        for name in names:
            params = selected[fold['name'] + '_' + name.replace(' ', '_')]
            model = fit_model(name, params, Ztr, target[train], weights(groups[train], 'patient'))
            pred = model.predict(Zte).astype(int)
            prev = original[(original.model == name) & (original.repeat == fold['repeat'])
                             & (original.fold == fold['fold'])].set_index('record_id').loc[X.index[test]]
            np.testing.assert_array_equal(pred, prev.prediction)
            np.testing.assert_array_equal(groups[test], prev.patient_id)
            np.testing.assert_array_equal(target[test], prev.target)
            part = prev.copy()
            part['prediction'] = pred
            output.append(part.reset_index())
    combined = pd.concat(output, ignore_index=True)
    for (repeat, name), part in combined.groupby(['repeat', 'model']):
        part = part.set_index('record_id').loc[X.index]
        values = metrics(target, part.prediction, weights(groups, 'patient'))
        ref = repeat_metrics[(repeat_metrics.model == name) & (repeat_metrics.repeat == repeat)].iloc[0]
        for metric, score in values.items():
            np.testing.assert_allclose(score, ref[metric], atol=1e-12, rtol=0)
    print(f'{arm}: {len(combined)} held-out predictions and {len(output)} outer fits reproduced.')


def full_search(arm, workers):
    folder = ROOT / arm
    for args in [['run_prolactin.py', 'cache', '--workers', str(workers)], ['verify_results.py', 'pre'],
                 ['run_prolactin.py', 'train', '--workers', str(workers)], ['verify_results.py', 'post'],
                 ['publish_patient.py']]:
        subprocess.run([sys.executable, *args], cwd=folder, check=True)
    import pandas as pd
    expected = pd.read_csv(folder / 'reference/summary_mean_and_SD.csv')
    actual = pd.read_csv(folder / 'audit/summary_mean_and_SD.csv')
    pd.testing.assert_frame_equal(expected, actual, atol=1e-12, rtol=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=(*ARMS, 'all'))
    parser.add_argument('--retune', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--model', action='append',
                        choices=['Logistic Regression', 'SVM', 'TabPFN', 'XGBoost', 'CatBoost', 'KNN'])
    args = parser.parse_args()
    if args.retune and args.model:
        parser.error('--retune runs the complete six-model candidate bank')
    if args.arm == 'all':
        for arm in ARMS:
            subprocess.run([sys.executable, __file__, arm, *sys.argv[2:]], check=True)
    elif args.retune:
        full_search(args.arm, args.workers)
    else:
        refit(args.arm, args.model)
