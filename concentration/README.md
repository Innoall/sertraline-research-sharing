# Reproducing the sertraline concentration models

The development cohort comprised 455 measurements from 324 patients. The full feature set contains 49 predictors, and the P feature set contains 20. The `all_KNN`, `all_MICE`, `p_KNN`, and `p_MICE` directories contain the training scripts, candidate hyperparameters, cross-validation splits, model inputs, and reference results for each analysis. The `topk` directory contains the Lasso models and results for feature selection within each fold, starting from the full feature set. The scripts use study record identifiers to match measurements and study patient identifiers to group records for validation. Both identifiers are excluded from the predictors.

## Environment

Run the following commands from this directory in a Python 3.12 environment. On macOS, LightGBM and XGBoost require an OpenMP runtime. To regenerate the manuscript figures as PDFs, install Times New Roman or set the `TIMES_NEW_ROMAN_TTF` environment variable to the path of the font file.

```sh
python -m pip install -r requirements.txt
python verify_inputs.py
```

## Verify the reported results

The commands below refit all outer-fold and final models using their previously selected hyperparameters, compare individual predictions with the archived values, and recalculate the patient-weighted metrics. For each analysis, the scripts pool the predictions from all five outer folds within each repeat, calculate each metric, and report its mean and population standard deviation across the three repeats. Within each partition, each record receives a weight equal to the reciprocal of that patient's number of records in the partition. MICE uses deterministic chained-equations imputation. The P analyses use the predictor columns supplied in the study's P dataset.

```sh
for arm in all_KNN all_MICE p_KNN p_MICE topk; do
  python verify_refit.py "$arm" && python summarize.py "$arm" || exit 1
done
```

During release verification, we refitted 800 models across the five analyses, checked 68,250 out-of-fold predictions, and compared predictions from 50 final models across the entire development cohort. The maximum absolute difference on the original concentration scale was below 0.000000000001 ng/mL in every analysis. All entries in the manuscript summary tables matched the archived results. Repeating the complete candidate search also reproduced the selected features and hyperparameters in all 160 top-K fits.

## Tune and train the models from scratch

The original workflow used three repeats of patient-grouped five-fold outer cross-validation. Within each outer training set, patient-grouped five-fold cross-validation selected the configuration for each model family independently. A separate patient-grouped five-fold search on the full development cohort selected hyperparameters for the final models. The full-feature and P-feature analyses each evaluated linear regression, ridge regression, Lasso, k-nearest neighbors, support vector regression, XGBoost, LightGBM, random forest, gradient boosting, and histogram-based gradient boosting.

```sh
for arm in all_KNN all_MICE p_KNN p_MICE; do
  python "$arm/train_compare.py" train --workers 4 || exit 1
  python "$arm/verify_publish.py" || exit 1
  python summarize.py "$arm" --source training || exit 1
done
python topk/train_topk.py train --workers 4
python summarize.py topk --source training
```

Each analysis stores its reference predictions and results in `reference` and its archived final models in `reference/models`. Rerunning the hyperparameter search writes newly fitted models to the corresponding `models` directory and the manuscript metrics to `results/paper_metrics.csv`. The summary for the ten models across all four feature-set and imputation combinations is in `reference/method_summary.csv`. Results for each fixed K are in `topk/reference/method_summary.csv`. The original concentration unit is ng/mL. The models were trained on ln(1+C). The manuscript reports IR30 on the original scale and the index of agreement d on the log scale.

## SHAP

Each of the four SHAP analyses explains its corresponding saved final Lasso model. The plots display the nine predictors with the largest patient-weighted mean absolute SHAP values. For each record, “Others” is the sum of the signed SHAP contributions from the remaining predictors. The commands below generate a separate PDF for each plot. The manuscript figures are archived in `reference/figures` for each analysis.

```sh
for k in 15 20 25 30; do
  python "shap/Top$k/explain_trained_model.py" || exit 1
  python "shap/Top$k/export_pdf_figures.py" || exit 1
done
```
