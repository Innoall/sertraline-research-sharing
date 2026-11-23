"""Refit the archived choices, compare each held-out prediction and each patient's split."""
from pathlib import Path
import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("arm", choices=["all_MICE", "all_KNN", "p_MICE", "p_KNN", "topk"])
args = parser.parse_args()
arm = Path(__file__).resolve().parent / args.arm
sys.path.insert(0, str(arm))
if args.arm == "topk":
    import train_topk as training
else:
    import train_compare as training
import numpy as np
import pandas as pd

training.check()
X, y, patient = training.load_data()
weights = training.patient_weights
records = pd.read_csv(arm/"inputs/records.csv").set_index("record_id").loc[X.index]
assert X.index.to_series().str.fullmatch(r"R[0-9]+").all()
assert records.patient_id.str.fullmatch(r"P[0-9]+").all()
np.testing.assert_allclose(weights(patient), records.patient_weight, atol=1e-15, rtol=0)
folds = json.loads((arm/"fold_assignments.json").read_text())
if args.arm != "topk":
    folds.append({"train": list(range(len(X))), "test": [], "inner": [], "repeat": 0, "fold": 0})
reference = pd.read_csv(arm/"reference/all_OOF_predictions.csv")
topk = args.arm == "topk"
choices = json.loads((arm/"reference"/("selected_parameters.json" if topk else "all_selected_parameters.json")).read_text())
max_error = 0
raw_max_error = 0
refits = 0
coverage = []
for fold in folds:
    tr = np.array(fold["train"])
    te = np.array(fold["test"], dtype=int)
    assert not set(patient[tr]).intersection(patient[te])
    for inner in fold["inner"]:
        a, b = tr[inner["train"]], tr[inner["validation"]]
        assert not set(patient[a]).intersection(patient[b])
    if len(te):
        coverage.extend((fold["repeat"], i) for i in te)
    tag = fold["name"] if topk else f"D_patient_patient_full_r{fold['repeat']}_f{fold['fold']}"
    if not topk and not len(te):
        tag = "final_D_patient_patient_full"
    if topk:
        ranking, _ = training.rank_features(X.iloc[tr], y[tr], weights(patient[tr]))
    rows = [c for c in choices if c["fold" if topk else "plan"] == tag]
    assert len(rows) == 10
    for choice in rows:
        if topk:
            k = choice["K"]
            selected = ranking["ranking"][:k]
            assert selected == choice["selected_features"]
            config = choice["selected"]
            model = training.TopKLassoModel(selected, config["params"]["alpha"], config["transform"])
        else:
            name = choice["model"]
            model = training.PaperModel(training.estimator(name,choice["parameters"]),choice["transform"])
        model.fit(X.iloc[tr], y[tr], sample_weight=weights(patient[tr]))
        if len(te):
            actual = model.predict_log(X.iloc[te])
            mask = (reference["repeat"] == fold["repeat"]) & (reference["fold"] == fold["fold"])
            mask &= (reference.K == k) if topk else (reference.model == name)
            expected_frame = reference[mask].set_index("record_id").loc[X.index[te]]
            assert list(expected_frame.patient_id) == list(patient[te])
            np.testing.assert_allclose(expected_frame.observed, y[te], atol=1e-12, rtol=0)
            expected = expected_frame.prediction_log.to_numpy()
            raw_expected = expected_frame.prediction.to_numpy()
        else:
            actual = model.predict_log(X)
            model_file = f"patient_final_K{k}.joblib" if topk else f"final_D_patient_patient_full_{name}.joblib"
            frozen = training.joblib.load(arm/"reference/models"/model_file)
            expected = frozen.predict_log(X)
            raw_expected = frozen.predict(X)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
        raw = np.expm1(actual)
        np.testing.assert_allclose(raw, raw_expected, rtol=1e-10, atol=1e-10)
        max_error = max(max_error, float(np.max(abs(actual - expected))))
        raw_max_error = max(raw_max_error, float(np.max(abs(raw - raw_expected))))
        refits += 1
    print(tag, "passed", flush=True)
assert len(coverage) == len(set(coverage)) == 3*len(X)
print(json.dumps({"arm":args.arm, "patients":len(set(patient)), "records":len(X), "fits":refits,
                  "out_of_fold_predictions": len(reference), "max_log_difference": max_error,
                  "max_raw_difference": raw_max_error}, sort_keys=True))

