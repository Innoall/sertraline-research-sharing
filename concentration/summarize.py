"""Recompute both scales, repeat SDs and paper tables from patient-weighted predictions."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MEASURES = ["R2_log","MAE_log","MRE_log","RMSE_log","agreement_log","R2_raw","MAE_raw","MRE_raw","RMSE_raw","IR30_raw"]
HEADINGS = ["R²（ln）","MAE（ln）","MRE（ln）","RMSE（ln）","一致性指数d（ln）","R²（原始）","MAE（原始，ng/mL）","MRE（原始）","RMSE（原始，ng/mL）","IR30（原始）"]

def calculate(frame):
    y = frame.observed.to_numpy()
    raw = frame.prediction.to_numpy()
    w = 1 / frame.groupby("patient_id").patient_id.transform("size").to_numpy()
    result = {}
    for scale, obs, pred in [("raw", y, raw), ("log", np.log1p(y), frame.prediction_log.to_numpy())]:
        center = np.average(obs, weights=w)
        err = pred - obs
        mse = np.average(err**2, weights=w)
        result.update({
            f"R2_{scale}": 1 - mse / np.average((obs-center)**2, weights=w),
            f"MAE_{scale}": np.average(abs(err), weights=w),
            f"MRE_{scale}": np.average(abs(err) / obs, weights=w),
            f"RMSE_{scale}": np.sqrt(mse),
            f"agreement_{scale}": 1 - mse / np.average((abs(pred-center)+abs(obs-center))**2, weights=w)
        })
    result["IR30_raw"] = np.average(abs(raw-y)/y <= .3, weights=w)
    return result

def load(arm, source):
    if source == "reference":
        return pd.read_csv(arm/"reference/all_OOF_predictions.csv")
    frames = []
    for f in sorted((arm/"audit/folds").glob("*/*_OOF.csv")):
        sub = pd.read_csv(f)
        if arm.name != "topk":
            sub["model"] = f.name.removesuffix("_OOF.csv")
        frames.append(sub)
    if not frames:
        raise RuntimeError(f"First run training in {arm.name}")
    return pd.concat(frames, ignore_index=True)

def summarize(arm, source):
    root = ROOT / arm
    topk = arm == "topk"
    key = "K" if topk else "model"
    df = load(root, source)
    expected = pd.read_csv(root/"reference/all_OOF_predictions.csv")
    keys = [key, "repeat", "record_id"]
    actual_order, reference_order = [x.sort_values(keys).reset_index(drop=True) for x in (df, expected)]
    pd.testing.assert_frame_equal(actual_order[keys + ["patient_id", "fold"]], reference_order[keys + ["patient_id", "fold"]])
    for col in ["prediction", "prediction_log", "observed"]:
        np.testing.assert_allclose(actual_order[col], reference_order[col], atol=1e-10, rtol=1e-10)
    estimates = []
    for (name, rep), frame in df.groupby([key, "repeat"]):
        assert len(frame) == frame.record_id.nunique() == 455 and frame.patient_id.nunique() == 324
        estimates.append({key: name, "repeat":rep, **calculate(frame)})
    perf = pd.DataFrame(estimates).set_index([key,"repeat"]).sort_index()
    previous = "每次重复完整OOF指标.csv" if topk else "performance_per_repeat_with_IR30.csv"
    target = pd.read_csv(root/"reference"/previous).set_index([key,"repeat"]).sort_index()
    pd.testing.assert_index_equal(perf.index, target.index)
    np.testing.assert_allclose(perf[MEASURES], target[MEASURES], atol=1e-10, rtol=1e-10)
    expected_table = pd.read_csv(root/"reference/method_summary.csv")
    id_column = "K（原始变量数）" if topk else "模型"
    design = expected_table[[c for c in expected_table.columns if c not in HEADINGS]].copy()
    for label, metric in zip(HEADINGS, MEASURES):
        stat = perf.groupby(level=0)[metric]
        means = stat.mean()
        sd = stat.std(ddof=0)
        design[label] = [f"{means[n]:.4f} ± {sd[n]:.4f}" for n in design[id_column]]
    pd.testing.assert_frame_equal(design, expected_table)
    result = root/"results"
    result.mkdir(exist_ok=True)
    design.to_csv(result/"paper_metrics.csv",index=False,encoding="utf-8-sig")
    perf.to_csv(result/"per_repeat.csv",encoding="utf-8-sig")
    print(f"{arm}: all {len(perf)} repeat-level estimates and report cells matched")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["all_KNN","all_MICE","p_KNN","p_MICE","topk"])
    parser.add_argument("--source", choices=["reference","training"], default="reference")
    args = parser.parse_args()
    summarize(args.arm,args.source)

