# Sources, Data Dictionary, and Decision Log

This note records where the SECOM files come from, what was observed in those files, which numbers are illustrative assumptions, and why the main preparation choices were made.

## Provenance and citation

- Dataset: SECOM, UCI Machine Learning Repository, dataset ID 179.
- Donors: Michael McCann and Adrian Johnston.
- Donation date: 2008-11-18.
- Landing page: https://archive.ics.uci.edu/dataset/179/secom
- DOI: https://doi.org/10.24432/C54305
- License: Creative Commons Attribution 4.0 International (CC BY 4.0).
- Citation: McCann, M. and Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305.

The repository stores the two original text files under `data/` and does not rewrite them. `analyze_secom.py` reads those files and writes derived metrics and charts.

UCI describes 1,567 examples and 591 features. In the files used here, `secom.data` has 590 sensor columns and `secom_labels.data` has the pass/fail label plus the timestamp. The 591st field is the label, not an extra sensor.

## Observed data versus illustrative assumptions

**Observed from the public files**

- 1,567 production runs from 2008-07-19 11:55:00 to 2008-10-17 06:07:00.
- 1,463 passing runs and 104 failing runs (6.64% fail rate).
- 0 duplicate sensor rows.
- 41,951 missing sensor cells (4.54% of the 1,567 x 590 matrix).
- 116 constant sensors and 28 sensors with more than 50% missing values.
- Monthly fail rates: 22.22% in July, 9.19% in August, 2.88% in September, and 6.13% in October 2008.
- All model scores, FDR results, missingness tests, calibration metrics, and holdout metrics in `metrics_summary.json`.

**Illustrative, not measured**

- Escaped failing die cost: $180 in the base scenario, $90 in the conservative scenario, and $300 in the high-value scenario.
- Early probe re-test cost: $15 in every scenario.
- Dollar savings, flagged-run counts at the cost cutoff, and annualized figures per 100,000 runs.

The public SECOM files do not contain packaging cost, scrap cost, ATE time, tool IDs, wafer maps, or physical sensor names. No savings figure in this project is a fab accounting result.

## Data dictionary

### `data/secom.data`

| Item | Description |
| --- | --- |
| Shape | 1,567 rows by 590 columns |
| Separator | Whitespace |
| Header | None |
| Missing values | `NaN` |
| Column names used in this project | `S000` through `S589`, assigned in file order |
| Units | None. Sensor IDs are anonymized and have no published physical units |
| Row meaning | One production entity / test point |

### `data/secom_labels.data`

| Item | Description |
| --- | --- |
| Shape | 1,567 rows by 2 columns |
| Column 1 | Raw label. `-1` is a pass and `1` is a fail |
| Column 2 | Timestamp in `DD/MM/YYYY HH:MM:SS`, quoted in the raw file |
| Modeling target | `fail = 1` when the raw label equals `1`, otherwise `0` |
| Time order | Timestamps are already monotonic increasing |

## Data-preparation decision log

### Why drop sensors with more than 50% missing values

A sensor missing in more than half of the runs has too little observed signal for a stable median or a stable pass/fail comparison. The audit drops those 28 sensors, together with 116 constant sensors, and keeps 446 active sensors. The same 50% rule is refit inside each training fold by `SensorQualityFilter`, so validation rows never decide which sensors survive.

Sensors with high but still allowed missingness stay in the active set. `S247` and `S519` are missing in 45.63% of runs. They also share that exact missingness mask with `S112` and `S385`. Because Mann-Whitney and KS tests use observed values only, the project adds a Fisher exact / chi-square test of missingness versus failure and flags those sensors in the ranking chart.

### Why `k=40` for linear models and `k=60` for tree models

UCI's published SECOM baseline selected 40 features. The logistic pipelines keep that `k=40` setting after scaling. Tree models can split on a wider candidate set without the same coefficient-stability constraint, so they use `k=60`. Both selectors are fit only on the training fold through `SelectKBest(f_classif)`.

### Why the chronological split date is 2008-09-26 03:12:00

The holdout is a strict 70/30 split after sorting by timestamp: 1,097 earlier runs for training and 470 later runs for testing. The last training timestamp is 2008-09-26 03:12:00. This split is meant to measure later production, not a random mixture of the four months. July has only 63 runs and a 22.22% fail rate, so a random fold can hide the drift that appears when later runs are held out.

### Why FDR instead of raw p-values alone

The sensor screen runs 446 Mann-Whitney tests. At raw p < 0.05, 86 sensors look associated with failure. Benjamini-Hochberg FDR at 0.05 keeps 20 sensors. Bonferroni is stricter and keeps 9. The ranking chart uses the FDR q-value and marks high-missingness sensors.

### Why Platt calibration is fit without holdout labels

Balanced Random Forest scores rank runs better than they estimate probabilities. The uncalibrated out-of-fold mean score is well above the 6.64% fail rate. Platt scaling is fit on out-of-fold scores only: each CV fold calibrator sees the other folds, and the chronological calibrator sees training-window CV scores only. Ranking headlines stay on the uncalibrated scores. The cost model uses the calibrated probabilities.

### Why the cost cutoff is frozen before the holdout

The base-scenario cutoff is chosen on calibrated out-of-fold CV scores, then applied unchanged to the later 470 runs. Re-tuning the cutoff on the holdout would use future labels and is reported only as a diagnostic.
