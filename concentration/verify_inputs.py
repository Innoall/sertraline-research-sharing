"""Compare both model designs, missingness, outcomes and weights to the clinical exports."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent/"clinical_data"))
from prepare_inputs import build

prepared = build()
for arm in ["all_KNN","all_MICE","topk","p_KNN","p_MICE"]:
    kind = "p" if arm.startswith("p_") else "all"
    expected_x, expected_r = prepared[f"concentration_development_{kind}"]
    source = root/arm/"inputs"
    x = pd.read_csv(source/"features.csv", index_col="record_id")
    r = pd.read_csv(source/"records.csv", index_col="record_id")
    pd.testing.assert_index_equal(x.index, expected_x.index)
    pd.testing.assert_index_equal(x.columns, expected_x.columns)
    pd.testing.assert_frame_equal(x.isna(), expected_x.isna())
    np.testing.assert_allclose(x, expected_x, rtol=1e-11, atol=1e-11, equal_nan=True)
    pd.testing.assert_series_equal(r.patient_id, expected_r.patient_id)
    for column in ["observed","patient_weight"]:
        np.testing.assert_allclose(r[column], expected_r[column], rtol=1e-13, atol=1e-13)
    print(arm, "passed", x.shape)

