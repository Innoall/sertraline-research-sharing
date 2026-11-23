# Sertraline study data and analysis code

This repository accompanies the study of serum sertraline concentration, concurrent prolactin elevation, and weight change. It contains the development data, a later test cohort from the same hospital, and the code for reproducing the analyses. [Final manuscript](manuscript.docx)

## Study data

Six CSV files contain the clinical analysis data. The sertraline development cohort contains 455 measurements from 324 patients. The full and reduced models use 49 and 20 predictors, respectively. The prolactin development cohort contains 368 measurements from 272 patients, with 49 predictors in the full model and 5 in the reduced model. The temporal test cohorts contain 44 measurements from 40 patients for sertraline and 32 measurements from 29 patients for prolactin. [Clinical analysis tables](clinical_data/)

Across the six tables, `patient_code` identifies a patient and `sample_code` identifies an individual test. Use these codes to link the two tasks. The original analysis uses `record_id` to preserve row order and check predictions, and `patient_id` to group records by patient. Preserve the data types of these fields when reading the tables.

Each model uses an explicit list of predictors. Dosing and laboratory variables retain their clinical units and missing values. Serum sertraline concentration is measured in ng/mL. In the clinical prolactin tables, 1 denotes a non-elevated result and 2 denotes an elevated result. The corresponding model labels are 0 and 1. [Predictor lists and column order](clinical_data/feature_order.json)

## Quick start

Run these commands from the repository root using Python 3.12. On macOS, XGBoost and LightGBM require an OpenMP runtime such as Homebrew's `libomp`. Install Times New Roman to reproduce the manuscript figures. The TabPFN download script retrieves the pretrained weights from a fixed upstream version and verifies their SHA-256 checksum.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python weights/fetch_tabpfn.py
python clinical_data/verify_inputs.py
python external/reproduce.py
```

The input check rebuilds the model matrices from the six clinical tables and verifies missing-value positions, predictor order, outcomes, and total weight per patient. It also checks that the development and temporal test cohorts have no patients in common within each task. To save the rebuilt matrices, run `python clinical_data/prepare_inputs.py --output rebuilt`. The external validation script loads the final development models, predicts each test observation, and computes 5,000 valid patient-level bootstrap replicates for each task.

## Reproducing each analysis

- **Serum sertraline concentration.** Compare ten algorithms across the four combinations of predictor set and imputation method. The Lasso analysis evaluates ten feature counts and includes the selected 25-feature model, its SHAP plots, and individual predictions. The guide gives commands for refitting with the parameters selected in each fold and for repeating the full search. [Concentration analysis](concentration/README.md)
- **Concurrent prolactin elevation.** Compare six classifiers across the four combinations of predictor set and imputation method. The selected five-feature TabPFN model uses MICE imputation. Its SHAP plots and individual predictions are included. The legacy TabPFN implementation uses unweighted fitting. All classification metrics use patient weights. [Prolactin analysis](prolactin/README.md)
- **Temporal validation.** On the full test cohorts, the 25-feature concentration model had an R² of 0.5066 on the ln(1+C) scale (bootstrap SD 0.1225), and the prolactin model had a patient-weighted accuracy of 0.7816 (bootstrap SD 0.0744). [Temporal validation](external/README.md)
- **Weight change and Table 1.** The repository includes observation-level data and code for recalculating descriptive statistics and between-group comparisons. [Exploratory analysis](exploratory/README.md)

## Interpreting the manuscript results

Internal validation used three repeats of patient-grouped nested cross-validation, with five outer folds and five inner folds. Within each repeat, predictions from all five outer test folds were pooled to calculate each metric. The manuscript summaries give the mean and population standard deviation of the three repeat-level estimates. The reduced models used the predictors previously selected in the development cohort. The data files and saved fold assignments identify the observations used in each analysis.

The manuscript describes the external validation estimates as bootstrap means. The reported central values correspond to point estimates from the full test cohorts, and their standard deviations come from resampling patients with all their records. The two temporal test tables share 32 sample codes, leaving 12 of the 44 sertraline measurements without a corresponding entry in the prolactin test table. The manuscript gives this count as 14. The linked manuscript is the original document.
