"""Recompute both temporal tests from frozen development models and held-out features."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import joblib
import numpy as np
import pandas as pd

from metrics import classification_metrics, regression_metrics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REFERENCE = HERE / "reference"
MODEL_HASHES = json.loads((HERE / "model_checksums.json").read_text())


def model_at(path, expected_sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
        raise ValueError(f"Unexpected model contents for {path.name}")
    return joblib.load(path)


def input_data(task):
    paths = HERE / "data"
    x = pd.read_csv(paths / f"{task}_features.csv", index_col="record_id")
    records = pd.read_csv(paths / f"{task}_records.csv", index_col="record_id")
    pd.testing.assert_index_equal(x.index, records.index)
    if not x.index.is_unique:
        raise ValueError("Duplicate study record keys")
    sizes = records.groupby("patient_id").patient_id.transform("size")
    np.testing.assert_allclose(records.patient_weight, 1 / sizes, atol=1e-12)
    return x, records


def concentration_predictions():
    training = ROOT / "concentration" / "topk"
    sys.path.insert(0, str(training))
    x, records = input_data("concentration")
    frames = []
    for k, checksum in MODEL_HASHES["concentration"].items():
        path = training / "reference" / "models" / f"patient_final_K{k}.joblib"
        model = model_at(path, checksum)
        features = x[model.feature_names_in_]
        log_prediction = model.predict_log(features)
        prediction = model.predict(features)
        np.testing.assert_allclose(prediction, np.expm1(log_prediction), atol=1e-12)
        f = records.copy()
        f["K"] = int(k)
        f["prediction_log"] = log_prediction
        f["prediction"] = prediction
        f["relative_error"] = abs(prediction - f.observed) / f.observed
        f["within_30_percent"] = f.relative_error <= 0.30
        frames.append(f.reset_index())
    return pd.concat(frames, ignore_index=True)


def prolactin_predictions():
    training = ROOT / "prolactin" / "p_MICE"
    sys.path.insert(0, str(training))
    path = training / "models" / "fixed5_patient_final_TabPFN.joblib"
    bundle = model_at(path, MODEL_HASHES["prolactin"])
    x, records = input_data("prolactin")
    prep = bundle["preprocessor"]
    model = bundle["model"]
    assert list(x) == prep.selected_features_
    np.testing.assert_array_equal(bundle["training_weights"], np.ones(len(model.X_)))
    # The legacy wrapper restores its network using its stored development context.
    transformed = prep.transform(x)
    prob = model.predict_proba(transformed)
    np.testing.assert_array_equal(model.classes_, [0, 1])
    f = records[["patient_id", "source_excel_row"]].copy()
    f["weight"] = records.patient_weight
    f["observed"] = records.target
    f["prediction"] = prob.argmax(axis=1)
    f["probability_elevated"] = prob[:, 1]
    return f.reset_index()


def patient_draws(patient_keys, y, task):
    groups, inverse, counts = np.unique(patient_keys, return_inverse=True, return_counts=True)
    seed = 20261031 if task == "concentration" else 20261032
    rng = np.random.default_rng(seed)
    draws = []
    rejected = 0
    while len(draws) < 5000:
        draw = np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))
        w = draw[inverse] / counts[inverse]
        if task == "prolactin" and (w[y == 0].sum() == 0 or w[y == 1].sum() == 0):
            rejected += 1
            continue
        draws.append(w)
    return 1 / counts[inverse], draws, rejected


def metrics_fn(task, y, pred, w):
    if task == "prolactin":
        return classification_metrics(y, pred, w)
    values = regression_metrics(y, pred, w)
    values["IR30_raw"] = float(np.average(abs(pred - y) / y <= 0.30, weights=w))
    return values


def evaluate(task, output):
    regression = task == "concentration"
    frame = concentration_predictions() if regression else prolactin_predictions()
    reference = pd.read_csv(REFERENCE / f"{task}_predictions.csv")
    pd.testing.assert_frame_equal(frame, reference, check_dtype=False, atol=1e-7 if not regression else 1e-10, rtol=1e-7 if not regression else 1e-12)
    frame.to_csv(output / f"{task}_predictions.csv", index=False)
    groups = list(frame.groupby("K")) if regression else [("TabPFN", frame)]
    first = groups[0][1]
    y = first.observed.to_numpy()
    patient_keys = first.patient_id.to_numpy()
    weights, draws, rejected = patient_draws(patient_keys, y, task)
    historical = json.loads((REFERENCE / f"{task}_metrics.json").read_text())
    items = {i["K"]: i for i in historical} if regression else {"TabPFN": historical}
    checks = []
    published = pd.read_csv(REFERENCE / "metrics.csv")
    for name, f in groups:
        np.testing.assert_array_equal(f.patient_id, patient_keys)
        np.testing.assert_array_equal(f.observed, y)
        pred = f.prediction.to_numpy()
        point = metrics_fn(task, y, pred, weights)
        reps = pd.DataFrame([metrics_fn(task, y, pred, w) for w in draws])
        sd = reps.std(ddof=1).to_dict()
        for label, stats in [("point", point), ("SD", sd)]:
            for metric, value in stats.items():
                np.testing.assert_allclose(value, items[name][label][metric], rtol=1e-12, atol=1e-12)
        model_name = f"Top{name}" if regression else name
        rows = published.loc[published["model"] == model_name]
        assert len(rows) == (10 if regression else 4)
        for row in rows.itertuples():
            np.testing.assert_allclose([point[row.metric], sd[row.metric]], [row.external_point, row.bootstrap_SD_ddof1], rtol=1e-12, atol=1e-12)
        checks.append({"model": model_name, "point": point, "SD": sd})
    value_col = "prediction" if regression else "probability_elevated"
    # Compare both CSVs after identical decimal parsing for a like-for-like audit.
    saved = pd.read_csv(output / f"{task}_predictions.csv")
    diff = np.max(np.abs(saved[value_col].to_numpy() - reference[value_col].to_numpy()))
    report = {"task": task, "observations": len(first), "patients": int(first.patient_id.nunique()),
              "models": checks, "maximum_absolute_prediction_difference": float(diff),
              "prediction_difference_quantity": "ng/mL" if regression else "positive_class_probability",
              "valid_bootstrap_draws": len(draws), "rejected_draws": rejected}
    (output / f"{task}_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{task}: {len(first)} records, {len(first.patient_id.unique())} patients, {len(checks)} models, {len(draws)} accepted draws, verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["both", "concentration", "prolactin"], default="both")
    parser.add_argument("--output", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.task == "both":
        # Separate interpreters prevent the two tasks' historical module names from colliding.
        for task in ["concentration", "prolactin"]:
            subprocess.run([sys.executable, __file__, "--task", task, "--output", str(output)], check=True)
    else:
        evaluate(args.task, output)


if __name__ == "__main__":
    main()
