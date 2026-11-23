# Same-centre temporal validation

Set up the Python environment described in the repository's main README, then run the following command from the repository root. The script uses the final models fitted to the development data, their model classes, and the pretrained TabPFN weights downloaded during setup.

```bash
python external/reproduce.py
```

Use `--task concentration` or `--task prolactin` to run a single task. By default, the script writes results to `external/generated/`. Use `--output` to choose another directory. The script verifies the SHA-256 checksum of each model file, compares every prediction and summary statistic with its reference value, and stops if a difference exceeds the numerical tolerance.

## Sertraline concentration

The temporal test set comprised 44 measurements from 40 patients. Four MICE–Lasso models fitted to the development data used the top 15, 20, 25, or 30 features. The manuscript reports the 25-feature model. The script evaluates predictions on both the original concentration scale (ng/mL) and the ln(1+C) scale. For the 25-feature model, the patient-weighted R² on the ln(1+C) scale was 0.5066 in the full test cohort. The patient-level bootstrap SD was 0.1225.

## Prolactin elevation

Measured outcomes were available for 32 observations from 29 patients. The MICE–TabPFN model used five predictors from the development set (age, sex, albumin, risperidone use, and aripiprazole use). The fitted model computes a probability for each class and assigns the class with the higher probability. Patient-weighted accuracy was 0.7816, with a bootstrap SD of 0.0744.

## Patient weighting and uncertainty

Each result is a patient-weighted point estimate from the full temporal test cohort, reported alongside the sample SD across 5,000 valid patient-level bootstrap replicates (`ddof=1`). Each patient has a total weight of 1 in the original cohort. Each time a patient is resampled, all of that patient's observations contribute with their original weights. All four concentration models use the same bootstrap draws. The random seed was 20261031 for concentration and 20261032 for prolactin. A classification replicate was retained only if both observed classes had positive total weight.

## Data and reference results

The two `data/*_features.csv` files contain the model inputs. Each corresponding `data/*_records.csv` file lists the outcomes, patient groups, weights, and source worksheet row numbers in the same row order. The original analyses used `record_id` as the study record key and `patient_id` to group repeated observations. The `reference/` directory contains the frozen record-level predictions, the 44 reported metric estimates and their SDs, the selected features and model parameters, and reference values for additional metrics.

## Fitting and evaluation

The development analyses determined the preprocessing transformations, model parameters, and model weights. At prediction time, the fitted transformations are applied to the external features. The legacy TabPFN implementation loads its pretrained network and uses its saved development-set context for inference. Precision and F1 are averaged with weights proportional to class support. Macro-averaged recall is the arithmetic mean of the two class-specific recalls.
