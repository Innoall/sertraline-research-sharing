# Reproducing prolactin classification and SHAP analyses

The development cohort comprised 368 observations from 272 patients. Prolactin was elevated in 274 observations. For each analysis, `inputs/features.csv` contains the predictors in their original units and retains missing values. The companion file `inputs/records.csv` contains the study identifiers for each observation and patient, the observed outcome (1 for elevated prolactin), and the patient weight. The analyses use either all 49 candidate predictors or a fixed set of five predictors previously selected in this development cohort.

Run the following commands from the repository root.

```bash
python weights/fetch_tabpfn.py
python prolactin/verify_final.py
python prolactin/reproduce.py all
```

The first command downloads the public pretrained weights used in the study and verifies their SHA-256 checksum. The upstream filename contains `epoch_42`, and the study environment expects `epoch_100`. The script makes the verified weights available under both filenames. The second command refits the MICE imputer and the final five-predictor TabPFN on the development cohort. For each observation, it checks the predicted probability and verifies that the SHAP contributions plus the baseline reproduce that probability. The third command refits six classifiers in each of the four analyses using the saved splits and the parameters selected for each fold. It checks every held-out prediction and the metrics calculated from the complete set of out-of-fold predictions in each repeat.

## Rerunning the hyperparameter search

```bash
python prolactin/reproduce.py all --retune --workers 2
```

To run a single analysis, replace `all` with `all_KNN`, `all_MICE`, `p_KNN`, or `p_MICE`. The full search saves cached data, tuning records, models, and results in the corresponding analysis directory. Interrupted runs can resume from completed folds.

Each analysis uses three repeats of five-fold outer cross-validation with five-fold inner cross-validation for tuning. Both loops group observations by patient. The pipeline fits imputation, scaling, and encoding within each training fold. Hyperparameter selection maximizes patient-weighted accuracy across the pooled inner validation predictions. The legacy TabPFN interface fits the model without sample weights. The other five classifiers use an observation weight of 1/n, where n is the patient's number of observations in the training partition. Evaluation uses the same weighting rule for all six classifiers. Reported means and population standard deviations summarize the three complete out-of-fold evaluations. The `reference` directory for each analysis contains the fold-specific parameters and predictions, the four performance metrics, and the confusion matrices for each classifier.

## SHAP analysis of the final model and reproduction of the manuscript figures

```bash
python prolactin/shap/explain_trained_model.py
python prolactin/shap/export_pdf_figures.py
```

The analysis explains `p_MICE/models/fixed5_patient_final_TabPFN.joblib`, the final model fitted on all 368 development observations. It uses all 368 observations as the patient-weighted background and evaluates all 32 combinations of the five predictors. For sex and each of the two medications, all one-hot columns belonging to that predictor are replaced together. SHAP values express each feature's contribution on the absolute probability scale for elevated prolactin.

The two manuscript figures are available as separate PDFs in `shap/reference`, alongside the observation-level SHAP values and global feature importance. To redraw the figures from the stored SHAP values, run `python prolactin/shap/export_pdf_figures.py --reference`. Figure generation requires Times New Roman to be installed locally.
