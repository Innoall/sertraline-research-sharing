"""Audit the available Table 1 measures, outcome flags and Figure 4 comparisons."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

HERE = Path(__file__).resolve().parent
FIGURE_VARIABLES = {
    "血药浓度": "<0.001", "日剂量": "<0.001", "post_TDM_days": "0.001",
    "尿酸": "0.038", "ALT（丙）": "0.003", "AST(天)": "<0.001",
    "白蛋白": "0.012", "LDL": "0.002", "总胆固醇": "0.001",
}
CATEGORICAL = ["日剂量", "给药频次", "性别", "吸烟（0=不吸烟，1=吸烟）", "饮酒（0=不饮酒，1=饮酒）",
               "喹硫平", "丙戊酸", "谷维素", "碳酸锂", "阿立哌唑", "利培酮"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "generated")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(HERE / "table1_weight_records.csv", index_col="record_id")
    clinical = pd.read_csv(HERE.parent / "clinical_data/concentration_development_all.csv", index_col="record_id")
    pd.testing.assert_index_equal(data.index, clinical.index)
    assert len(data) == 455 and data.index.is_unique
    gain = data.weight_change_class.eq(3)
    np.testing.assert_array_equal(gain, data.weight_change_pct.ge(5))
    stable = data.weight_change_class.eq(2)
    base = data["体重"].notna()
    counts = pd.DataFrame([
        ("available_stored_change", int(data.weight_change_pct.count()), int(gain.sum())),
        ("recorded_baseline_weight", int(base.sum()), int((base & gain).sum())),
        ("missing_baseline_weight", int((~base).sum()), int((~base & gain).sum())),
    ], columns=["denominator_definition", "records", "gain"])
    assert counts[["records", "gain"]].values.tolist() == [[455, 25], [452, 23], [3, 2]]
    counts.to_csv(out / "weight_counts.csv", index=False)
    pairs = []
    for col, printed in FIGURE_VARIABLES.items():
        for label, subset in [("stable_only", stable), ("non_gain_including_loss", ~gain)]:
            x, y = data.loc[subset, col].dropna(), data.loc[gain, col].dropna()
            p = mannwhitneyu(x, y, alternative="two-sided", method="asymptotic").pvalue
            pairs.append([col, label, len(x), len(y), p, printed])
    pd.DataFrame(pairs, columns=["measure", "comparator", "n_comparator", "n_gain",
                                "diagnostic_Mann_Whitney_U_p", "figure4_printed_p"]).to_csv(out / "figure4_checks.csv", index=False)
    cols = data.columns.drop(["weight_change_class", "weight_change_pct"])
    continuous = []
    levels = []
    for col in cols:
        series = data[col]
        if col in CATEGORICAL:
            if col == "给药频次":
                series = series.where(series < 2, 2).where(series.notna())
            for value, n in series.value_counts().sort_index().items():
                levels.append([col, value, n, n / len(data) * 100, series.isna().mean() * 100])
        else:
            valid = series.dropna()
            q1, med, q3 = valid.quantile([.25, .50, .75])
            continuous.append([col, len(valid), 100 * series.isna().mean(), q1, med, q3])
    pd.DataFrame(continuous, columns=["measure", "n", "missing_pct", "q1_linear", "median", "q3_linear"]).to_csv(out / "continuous_descriptions.csv", index=False)
    pd.DataFrame(levels, columns=["measure", "value", "count", "percent_all_records", "missing_pct"]).to_csv(out / "categorical_counts.csv", index=False)
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
