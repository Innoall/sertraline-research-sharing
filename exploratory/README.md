# Data for Table 1 and Figure 4

`table1_weight_records.csv` contains the numeric variables used for Table 1 and the weight analysis in the archived development cohort. Use `record_id` to link its 455 observations to the modeling data. This table preserves the values used in the descriptive analysis. Some derived fields may differ from those in the subsequently corrected datasets used for the two prediction tasks.

Run `python exploratory/check.py` from the repository root. The script writes quartiles for continuous variables, counts for categorical variables, weight-gain event counts for different denominators, and the nine comparisons in Figure 4 to `exploratory/generated/`. It uses linear interpolation for quartiles and the total number of observations in the cohort as the denominator for percentages.

## Weight-change outcome

The archived field `weight_change_pct` contains the precalculated percentage change in body weight. In `weight_change_class`, 1 indicates weight loss, 2 stable weight, and 3 weight gain. Defining weight gain as an increase of at least 5% reproduces the gain classification for all 455 observations. The archived labels identify 4 observations with weight loss, 426 with stable weight, and 25 with weight gain.

## Between-group comparisons

Figure 4 labels the groups “Stable” and “Gain.” The script compares the weight-gain group with two reference groups in separate two-sided Mann–Whitney U tests. One comparison uses only observations with stable weight. The other includes all observations without weight gain. For each variable, the script excludes observations with missing values. The output column `figure4_printed_p` records the P value printed in the figure.

With either reference group, the recalculated P value is below 0.001 for follow-up duration and approximately 0.0012 for alanine aminotransferase (ALT). The figure labels these comparisons as P = 0.001 and P = 0.003, respectively. For uric acid, P = 0.0382 when the reference group includes all observations without weight gain and P = 0.0366 when it includes only stable weight.

The manuscript reports that the univariate analyses used SPSS 25. The archive lacks the corresponding SPSS syntax and output. The Python calculations allow readers to check the data and group definitions, but the exact steps used for the original significance tests remain unverified.
