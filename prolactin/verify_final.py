"""Fit the final five-feature TabPFN from its locked parameters and compare SHAP model outputs."""
from pathlib import Path
import json
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'p_MICE'))
from preprocessing import FixedMICEPreprocessor
from prl_components import load_data, weights, fit_model, np
from run_prolactin import check


def main():
    check()
    X, y, g = load_data()
    params = json.loads((ROOT / 'p_MICE/reference/selected_parameters.json').read_text())['fixed5_patient_final_TabPFN']
    pre = FixedMICEPreprocessor('patient', 'fixed5').fit(X, y, g)
    Z = pre.transform(X)
    fitted = fit_model('TabPFN', params, Z, y, weights(g, 'patient'))
    pred = fitted.predict_proba(Z)[:, 1]
    with np.load(ROOT / 'shap/reference/shap_arrays.npz') as reference:
        np.testing.assert_array_equal(X.index, reference['record_ids'])
        np.testing.assert_array_equal(g, reference['patient_ids'])
        delta = float(np.max(np.abs(reference['prediction'] - pred)))
        np.testing.assert_allclose(reference['prediction'], pred, rtol=0, atol=1e-6)
        np.testing.assert_allclose(reference['base'] + reference['values'].sum(axis=1), pred, rtol=0, atol=2e-6)
    print(f'Final TabPFN training reproduced {len(pred)} development probabilities. Maximum difference {delta:.9g}.')


if __name__ == '__main__':
    main()
