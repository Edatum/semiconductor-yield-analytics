# Semiconductor Yield Prediction and Early Defect Detection

A leak-free machine learning pipeline that ranks semiconductor production runs by yield-failure risk using inline fab sensor data.

**Decision this analysis enables:** which production runs to send to early probe re-testing before packaging and ATE screening, and how much confidence to place in that ranking when the process drifts over time.

**[View Visual Case Study in Notion](https://app.notion.com/p/443713db351081708b5dc9eda345b72d)** · **[Full EdoAnalytics Portfolio](https://app.notion.com/p/43a713db3510814eb1dae7df923ae284)**

---

## Headline KPIs

| KPI | Definition | Calculation base | Verified value | Source |
| --- | --- | --- | --- | --- |
| Out-of-fold ROC-AUC | Ability of the model to rank failing runs above passing runs | 1,567 runs, 5-fold stratified CV, best model = Balanced Random Forest | **0.7488** (fold std 0.0278) | [metrics_summary.json](metrics_summary.json) → cv_results |
| Out-of-fold PR-AUC | Precision-recall performance against the 6.64% fail-rate baseline | Same 1,567 runs and CV folds | **0.1964** (3.0x the 0.0664 baseline) | metrics_summary.json → cv_results |
| Top-20% failure capture | Share of all failing runs found inside the 20% of runs with the highest risk score | 313 of 1,567 runs inspected; 104 failures in total | **49.0%** (51 of 104), 16.3% fail rate inside the group | metrics_summary.json → cv_results |
| Chronological holdout ROC-AUC | Same ranking metric on future runs only | Train on 1,097 earlier runs, test on 470 later runs (cutoff 2008-09-26) | **0.6195** | metrics_summary.json → temporal_split |

## Business and Engineering Problem

A failing die that escapes early wafer probe wastes packaging and final test capacity. The question is whether inline process sensor telemetry can rank production runs by failure risk early enough to focus inspection, and which sensors separate failing runs from passing ones.

**Data.** [UCI SECOM Semiconductor Manufacturing dataset](https://archive.ics.uci.edu/dataset/179/secom): 1,567 production runs and 590 inline sensors recorded from 2008-07-19 to 2008-10-17. There are 104 failing runs (6.64%) and no duplicate rows. 144 sensors were removed (116 constant, 28 with more than 50% missing values), leaving 446 active sensors. The monthly fail rate moved from 22.22% in July 2008 to 2.88% in September 2008.

## Observed Findings

- Balanced Random Forest ranked first of five models on both CV ROC-AUC and PR-AUC, and it held up best on the chronological holdout (0.6195).
- Across 10 random 70/30 splits, ROC-AUC averaged 0.7443 (std 0.0338), so the CV result is stable under resampling.
- Risk is concentrated at the top: the highest-risk decile had an 18.5% actual fail rate (29 of 157 runs, 2.78x lift).
- Mann-Whitney U and Kolmogorov-Smirnov tests on the 446 active sensors point to candidate root-cause signals led by S059, S103, S247, S519, and S510. These are associations, not proven causes.
- All preprocessing (sensor filtering, median imputation, scaling, feature selection, and class balancing) runs inside each training fold, so validation scores are not inflated by leakage.

![Top risk decile shows strong failure concentration, with the cumulative yield failure capture curve](charts/chart3_decile_lift_and_roc.png)

![Five-fold leak-free CV comparison of ROC-AUC and PR-AUC across models](charts/chart2_model_comparison.png)

## Scope, Assumptions & Limitations (What This Analysis Does Not Say)

**Observed facts.** The metrics above are computed from the public SECOM files and reproduced by re-running [analyze_secom.py](analyze_secom.py); the rerun reproduces metrics_summary.json exactly.

**Assumptions (illustrative, not measured).**
- The cost model assumes $180 per escaped die and $15 per early probe re-test. Under those assumptions, a 0.36 risk cutoff flags 29.8% of runs, catches 68.3% of failures, and lowers simulated test losses from $18,720 to $12,945 (30.8%). These dollar figures are scenario assumptions, not fab accounting data.

**What the data does not contain.**
- Real packaging, scrap, and ATE costs, so no savings figure here is a financial forecast.
- Physical names of sensors: SECOM sensor IDs are anonymized and must be mapped to process tools by fab engineers.
- Wafer-map spatial features, tool IDs, or lot genealogy.

**Method caveats.**
- Only 104 failures across four months of 2008 limit statistical power for rare defect modes.
- The drop from 0.7488 (CV) to 0.6195 (chronological holdout) shows that a static model degrades as the process drifts.

**Hypotheses to test, not guaranteed outcomes.** Pairing the sensor model with wafer-map features, adding rolling retraining with drift monitoring, and validating the cutoff with post-silicon test engineers are testable next steps that need internal fab data.

## Repository Structure

~~~text
semiconductor-yield-analytics/
├── README.md
├── semiconductor_yield_analytics.ipynb          # Executed analysis notebook with outputs
├── analyze_secom.py                            # Full pipeline: audit, modeling, validation, charts
├── metrics_summary.json                        # All reported metrics
├── requirements.txt
├── .gitignore
├── data/
│   ├── secom.data                              # 1,567 x 590 sensor matrix
│   └── secom_labels.data                       # Pass/fail label and timestamp
├── charts/                                     # 5 BI charts (PNG)
├── Qualcomm_SoC_Semiconductor_Yield_Analytics_Eduardo_Santos.pptx
└── Qualcomm_SoC_Semiconductor_Yield_Analytics_Eduardo_Santos.pdf   # Executive presentation (10 slides)
~~~

## Tech Stack

Python, pandas, NumPy, SciPy, scikit-learn, imbalanced-learn (SMOTE), LightGBM, Matplotlib, Jupyter Notebook. Executive presentation in PowerPoint and PDF.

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

SECOM dataset, UCI Machine Learning Repository: McCann, M. and Johnston, A., https://archive.ics.uci.edu/dataset/179/secom. Used for educational portfolio purposes.

---

**Eduardo Santos Flores** · EdoAnalytics · [LinkedIn](https://www.linkedin.com/in/biengineer) · [Notion Portfolio](https://app.notion.com/p/43a713db3510814eb1dae7df923ae284)
