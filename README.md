# Semiconductor Yield Prediction and Early Defect Detection

A leak-free machine learning pipeline that ranks semiconductor production runs by yield-failure risk using inline fab sensor data.

**Decision this analysis enables:** which production runs to send to early probe re-testing before packaging and ATE screening, and how much confidence to place in that ranking when the process drifts over time.

**[GitHub profile](https://github.com/Edatum)** · **[LinkedIn](https://www.linkedin.com/in/biengineer)** · **[This repository](https://github.com/Edatum/semiconductor-yield-analytics)** · [View Visual Case Study in Notion](https://eduardosafe.notion.site/Semiconductor-Yield-Prediction-and-Early-Defect-Detection-443713db351081708b5dc9eda345b72d) · [Full EdoAnalytics Portfolio](https://eduardosafe.notion.site/Portfolio-Eduardo-Santos-Flores-43a713db3510814eb1dae7df923ae284)

---

## Headline KPIs

| KPI | Definition | Calculation base | Verified value | Source |
| --- | --- | --- | --- | --- |
| Out-of-fold ROC-AUC | Ability of the model to rank failing runs above passing runs | 1,567 runs, 5-fold stratified CV, best model = Balanced Random Forest | **0.7488** (fold std 0.0278) | [metrics_summary.json](metrics_summary.json) → cv_results |
| Out-of-fold PR-AUC | Precision-recall performance against the 6.64% fail-rate baseline | Same 1,567 runs and CV folds | **0.1964** (3.0x the 0.0664 baseline) | metrics_summary.json → cv_results |
| Top-20% failure capture | Share of all failing runs found inside the 20% of runs with the highest risk score | 313 of 1,567 runs inspected; 104 failures in total | **49.0%** (51 of 104), 16.3% fail rate inside the group | metrics_summary.json → cv_results |
| Chronological holdout ROC-AUC | Same ranking metric on future runs only | Train on 1,097 earlier runs, test on 470 later runs (cutoff 2008-09-26) | **Random Forest 0.6195**; LightGBM 0.6199 | metrics_summary.json → temporal_split |
| Chronological holdout top-20% capture | Share of holdout failures found in the highest-risk 20% of later runs | 94 of 470 later runs; 26 holdout failures | **Random Forest 30.8%** (8 of 26); LightGBM 34.6% (9 of 26) | metrics_summary.json → temporal_split |

## Business and Engineering Problem

A failing die that escapes early wafer probe wastes packaging and final test capacity. The question is whether inline process sensor telemetry can rank production runs by failure risk early enough to focus inspection, and which sensors separate failing runs from passing ones.

**Data.** [UCI SECOM Semiconductor Manufacturing dataset](https://archive.ics.uci.edu/dataset/179/secom): 1,567 production runs and 590 inline sensors recorded from 2008-07-19 to 2008-10-17. There are 104 failing runs (6.64%) and no duplicate rows. 144 sensors were removed (116 constant, 28 with more than 50% missing values), leaving 446 active sensors. The monthly fail rate moved from 22.22% in July 2008 to 2.88% in September 2008. Full provenance, the data dictionary, and the preparation decision log are in [sources.md](sources.md).

## Observed Findings

- Balanced Random Forest ranked first of five models on CV ROC-AUC (0.7488) and PR-AUC (0.1964). On the chronological holdout, LightGBM Balanced posted a slightly higher ROC-AUC (0.6199 versus 0.6195) and a higher top-20% capture (34.6% versus 30.8%). Random Forest remains the CV winner; it is not the holdout winner on those two ranking metrics.
- Across 10 random 70/30 splits, ROC-AUC averaged 0.7443 (std 0.0338), so the CV result is stable under resampling.
- Risk is concentrated at the top: the highest-risk decile had an 18.5% actual fail rate (29 of 157 runs, 2.78x lift).
- Mann-Whitney tests on the 446 active sensors flagged 86 sensors at raw p < 0.05. After Benjamini-Hochberg FDR correction at 0.05, 20 sensors remain, led by S059, S103, S247, S519, and S510. These are associations, not proven causes.
- S247 and S519 are missing in 45.63% of runs and share that missingness mask with S112 and S385. Mann-Whitney tests on the observed values still survive FDR (q = 0.000133). A Fisher exact test of missingness versus failure gives p = 0.0031 for both sensors, but the FDR q-value across 394 partially missing active sensors is 0.306, so the missingness association does not survive multiple-testing correction. Missingness is lower on failing runs (31.73%) than on passing runs (46.62%).
- Platt calibration, fit without holdout labels, moved the winning model's mean out-of-fold score from 0.2954 to 0.0665, close to the 0.0664 fail rate, and cut the Brier score from 0.1183 to 0.0587. Ranking ROC-AUC stayed at 0.7486 after calibration.
- All preprocessing (sensor filtering, median imputation, scaling, feature selection, and class balancing) runs inside each training fold, so validation scores are not inflated by leakage.

![Top risk decile shows strong failure concentration, with the cumulative yield failure capture curve](charts/chart3_decile_lift_and_roc.png)

![Five-fold leak-free CV comparison of ROC-AUC and PR-AUC across models](charts/chart2_model_comparison.png)

![Reliability curve before and after Platt calibration](charts/chart6_probability_calibration.png)

## Scope, Assumptions & Limitations (What This Analysis Does Not Say)

**Observed facts.** The metrics above are computed from the public SECOM files and reproduced by re-running [analyze_secom.py](analyze_secom.py); the rerun writes metrics_summary.json.

**Assumptions (illustrative, not measured).**
- The cost model assumes $180 per escaped die and $15 per early probe re-test. On Platt-calibrated out-of-fold scores, a 0.0734 probability cutoff flags 29.7% of runs, catches 68.3% of failures, and lowers simulated test losses from $18,720 to $12,930 (30.9% savings, $5,790 per 1,567 runs). These dollar figures are scenario assumptions, not fab accounting data.
- The same 0.0734 cutoff, frozen and applied to calibrated chronological holdout scores, flags 12.8% of later runs, catches 19.2% of holdout failures, and leaves simulated holdout losses unchanged at $4,680 (0.0% savings). The 30.9% CV savings do not survive this temporal holdout.

**What the data does not contain.**
- Real packaging, scrap, and ATE costs, so no savings figure here is a financial forecast.
- Physical names of sensors: SECOM sensor IDs are anonymized and must be mapped to process tools by fab engineers.
- Wafer-map spatial features, tool IDs, or lot genealogy.

**Method caveats.**
- Only 104 failures across four months of 2008 limit statistical power for rare defect modes.
- The drop from 0.7488 (CV) to 0.6195 (Random Forest chronological holdout) shows that a static model degrades as the process drifts.
- S247 and S519 remain in the model because 45.63% missingness is below the 50% drop rule. Their observed-value tests survive FDR, but the tests use only 71 of 104 failing runs.

**Hypotheses to test, not guaranteed outcomes.** Pairing the sensor model with wafer-map features, adding rolling retraining with drift monitoring, and validating the cutoff with post-silicon test engineers are testable next steps that need internal fab data.

## Repository Structure

~~~text
semiconductor-yield-analytics/
├── README.md
├── sources.md                                  # Provenance, data dictionary, decision log
├── semiconductor_yield_analytics.ipynb          # Executed analysis notebook with outputs
├── analyze_secom.py                            # Full pipeline: audit, modeling, FDR, calibration, charts
├── metrics_summary.json                        # All reported metrics
├── requirements.txt
├── .gitignore
├── data/
│   ├── secom.data                              # 1,567 x 590 sensor matrix
│   └── secom_labels.data                       # Pass/fail label and timestamp
├── charts/                                     # 6 BI charts (PNG)
├── Qualcomm_SoC_Semiconductor_Yield_Analytics_Eduardo_Santos.pptx
└── Qualcomm_SoC_Semiconductor_Yield_Analytics_Eduardo_Santos.pdf   # Executive presentation (10 slides)
~~~

## Tech Stack

Python, pandas, NumPy, SciPy, scikit-learn, imbalanced-learn (SMOTE), LightGBM, Matplotlib, Jupyter Notebook. Executive presentation in PowerPoint and PDF. Exact versions are pinned in [requirements.txt](requirements.txt).

## How to Run

~~~bash
git clone https://github.com/Edatum/semiconductor-yield-analytics.git
cd semiconductor-yield-analytics
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python analyze_secom.py          # reruns the analysis, rewrites metrics_summary.json and charts/
jupyter notebook semiconductor_yield_analytics.ipynb
~~~

The script locates data/ and charts/ relative to its own folder, so it runs from any working directory.

## Data Source Attribution

SECOM dataset, UCI Machine Learning Repository: McCann, M. and Johnston, A. (2008). SECOM [Dataset]. https://doi.org/10.24432/C54305. Used for educational portfolio purposes. See [sources.md](sources.md) for the data dictionary and preparation decisions.

---

**Eduardo Santos Flores** · EdoAnalytics · [LinkedIn](https://www.linkedin.com/in/biengineer) · [GitHub](https://github.com/Edatum) · [Notion Portfolio](https://eduardosafe.notion.site/Portfolio-Eduardo-Santos-Flores-43a713db3510814eb1dae7df923ae284)
