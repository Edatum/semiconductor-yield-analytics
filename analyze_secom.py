import json
import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score,
    recall_score, f1_score, confusion_matrix
)
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import lightgbm as lgb
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHART_DIR = os.path.join(BASE_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

# Configure Eduardo's light-gray BI chart style with blue palette
NAVY = "#0F2944"
BLUE = "#0079D2"
CYAN = "#3EBCD2"
SLATE = "#3F5661"
MUTED = "#758D99"
GRID = "#D5DFE5"
BG = "#FFFFFF"
ALERT_RED = "#C00000"
TEXT = "#0C0C0C"

font_path = "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Regular.ttf"
if os.path.exists(font_path):
    font_manager.fontManager.addfont(font_path)
    bold_path = font_path.replace("Regular", "Bold")
    if os.path.exists(bold_path):
        font_manager.fontManager.addfont(bold_path)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Liberation Sans Narrow", "Arial Narrow", "DejaVu Sans"]
plt.rcParams["figure.facecolor"] = BG
plt.rcParams["axes.facecolor"] = BG
plt.rcParams["savefig.facecolor"] = BG
plt.rcParams["axes.edgecolor"] = GRID
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.color"] = GRID
plt.rcParams["grid.linewidth"] = 0.6
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["axes.axisbelow"] = True
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["text.color"] = TEXT
plt.rcParams["axes.labelcolor"] = SLATE
plt.rcParams["xtick.color"] = SLATE
plt.rcParams["ytick.color"] = SLATE

# Load raw UCI SECOM sensor matrix and labels without modifying original files
raw_x = pd.read_csv(os.path.join(DATA_DIR, "secom.data"), sep=r"\s+", header=None)
raw_x.columns = [f"S{i:03d}" for i in range(raw_x.shape[1])]
raw_y = pd.read_csv(os.path.join(DATA_DIR, "secom_labels.data"), sep=r"\s+", header=None, names=["raw_label", "timestamp_str"])
raw_y["timestamp"] = pd.to_datetime(raw_y["timestamp_str"], format="%d/%m/%Y %H:%M:%S")
raw_y["fail"] = (raw_y["raw_label"] == 1).astype(int)

# Audit dataset dimensions, class balance, missingness, and zero-variance sensors
n_rows, n_sensors = raw_x.shape
n_fail = int(raw_y["fail"].sum())
n_pass = int((raw_y["fail"] == 0).sum())
fail_rate = float(n_fail / n_rows)
dup_rows = int(raw_x.duplicated().sum())

missing_pct = raw_x.isna().mean()
n_zero_var = int((raw_x.nunique(dropna=True) <= 1).sum())
n_high_missing = int((missing_pct > 0.50).sum())
zero_var_mask = raw_x.nunique(dropna=True) <= 1
high_miss_mask = missing_pct > 0.50
n_dropped_audit = int((zero_var_mask | high_miss_mask).sum())
n_kept_audit = int(n_sensors - n_dropped_audit)
n_partial_missing = int(((missing_pct > 0) & (~high_miss_mask) & (~zero_var_mask)).sum())
n_complete_active = int(((missing_pct == 0) & (~zero_var_mask)).sum())
total_missing_cells = int(raw_x.isna().sum().sum())
total_missing_pct = float(total_missing_cells / (n_rows * n_sensors))
max_missing_pct = float(missing_pct.max())

# Check chronological order and monthly drift
df_time = pd.DataFrame({
    "timestamp": raw_y["timestamp"],
    "fail": raw_y["fail"]
})
df_time["month"] = df_time["timestamp"].dt.to_period("M").astype(str)
monthly = df_time.groupby("month").agg(
    runs=("fail", "count"),
    fails=("fail", "sum"),
    fail_rate=("fail", "mean")
).reset_index()

date_min = str(raw_y["timestamp"].min())
date_max = str(raw_y["timestamp"].max())
is_monotonic = bool(raw_y["timestamp"].is_monotonic_increasing)

# Custom leak-free sensor filter so missingness and variance rules fit only on training folds
class SensorQualityFilter(BaseEstimator, TransformerMixin):
    def __init__(self, max_missing=0.50):
        self.max_missing = max_missing
    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        miss = np.isnan(X_arr).mean(axis=0)
        stds = np.nanstd(X_arr, axis=0)
        self.keep_mask_ = (miss <= self.max_missing) & (stds > 1e-12) & (~np.isnan(stds))
        return self
    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return X_arr[:, self.keep_mask_]

X_all = raw_x.values
y_all = raw_y["fail"].values

# Define candidate models with leak-free preprocessing inside each CV fold
def make_models():
    return {
        "Logistic Regression (L2, Balanced)": Pipeline([
            ("filter", SensorQualityFilter(0.50)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("select", SelectKBest(f_classif, k=40)),
            ("clf", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=42))
        ]),
        "Logistic Regression + SMOTE": ImbPipeline([
            ("filter", SensorQualityFilter(0.50)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("select", SelectKBest(f_classif, k=40)),
            ("smote", SMOTE(random_state=42)),
            ("clf", LogisticRegression(C=0.05, max_iter=1000, random_state=42))
        ]),
        "Random Forest (Balanced)": Pipeline([
            ("filter", SensorQualityFilter(0.50)),
            ("imputer", SimpleImputer(strategy="median")),
            ("select", SelectKBest(f_classif, k=60)),
            ("clf", RandomForestClassifier(
                n_estimators=400, max_depth=6, min_samples_leaf=5,
                class_weight="balanced", random_state=42, n_jobs=-1
            ))
        ]),
        "LightGBM (Balanced)": Pipeline([
            ("filter", SensorQualityFilter(0.50)),
            ("imputer", SimpleImputer(strategy="median")),
            ("select", SelectKBest(f_classif, k=60)),
            ("clf", lgb.LGBMClassifier(
                n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.03,
                min_child_samples=25, subsample=0.8, colsample_bytree=0.7,
                class_weight="balanced", random_state=42, verbose=-1
            ))
        ]),
        "HistGradientBoosting (Balanced)": Pipeline([
            ("filter", SensorQualityFilter(0.50)),
            ("imputer", SimpleImputer(strategy="median")),
            ("select", SelectKBest(f_classif, k=60)),
            ("clf", HistGradientBoostingClassifier(
                max_iter=150, max_depth=3, learning_rate=0.03,
                min_samples_leaf=25, class_weight="balanced", random_state=42
            ))
        ])
    }

def top_k_capture(y_true, y_prob, frac=0.20):
    k = max(1, int(round(len(y_true) * frac)))
    idx = np.argsort(y_prob)[::-1][:k]
    captured = int(y_true[idx].sum())
    recall_k = float(captured / y_true.sum())
    rate_k = float(captured / k)
    return recall_k, rate_k, captured, k

# Evaluate all models with 5-fold stratified CV and save out-of-fold probabilities
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = make_models()
cv_results = {}
oof_probs = {}

for name, pipe in models.items():
    probs = np.zeros(len(y_all))
    fold_aucs = []
    fold_prs = []
    for tr_idx, va_idx in skf.split(X_all, y_all):
        pipe.fit(X_all[tr_idx], y_all[tr_idx])
        p = pipe.predict_proba(X_all[va_idx])[:, 1]
        probs[va_idx] = p
        fold_aucs.append(roc_auc_score(y_all[va_idx], p))
        fold_prs.append(average_precision_score(y_all[va_idx], p))
    oof_probs[name] = probs
    roc = float(roc_auc_score(y_all, probs))
    pr = float(average_precision_score(y_all, probs))
    # Find threshold maximizing F1 on out-of-fold probabilities for fair comparison
    best_f1, best_th = 0.0, 0.5
    for th in np.linspace(0.10, 0.90, 81):
        preds = (probs >= th).astype(int)
        f1 = f1_score(y_all, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = float(f1), float(th)
    preds_opt = (probs >= best_th).astype(int)
    rec_opt = float(recall_score(y_all, preds_opt))
    prec_opt = float(precision_score(y_all, preds_opt, zero_division=0))
    cap20, rate20, cap20_n, top20_n = top_k_capture(y_all, probs, 0.20)
    cv_results[name] = {
        "roc_auc": round(roc, 4),
        "roc_auc_fold_std": round(float(np.std(fold_aucs)), 4),
        "pr_auc": round(pr, 4),
        "pr_auc_fold_std": round(float(np.std(fold_prs)), 4),
        "best_f1": round(best_f1, 4),
        "best_f1_threshold": round(best_th, 2),
        "recall_at_best_f1": round(rec_opt, 4),
        "precision_at_best_f1": round(prec_opt, 4),
        "top20_fail_capture": round(cap20, 4),
        "top20_fail_rate": round(rate20, 4),
        "top20_fails_caught": cap20_n,
        "top20_runs": top20_n
    }

# Select winning model by ROC-AUC and PR-AUC combined
best_model_name = max(cv_results.keys(), key=lambda m: (cv_results[m]["roc_auc"] + cv_results[m]["pr_auc"]))
best_probs = oof_probs[best_model_name]

# Run temporal holdout check by sorting chronologically (earliest 70% train, latest 30% test)
order_idx = np.argsort(raw_y["timestamp"].values)
split_pt = int(round(len(order_idx) * 0.70))
tr_time_idx = order_idx[:split_pt]
te_time_idx = order_idx[split_pt:]

temporal_results = {}
for name, pipe in make_models().items():
    pipe.fit(X_all[tr_time_idx], y_all[tr_time_idx])
    p_te = pipe.predict_proba(X_all[te_time_idx])[:, 1]
    cap20_t, rate20_t, cap20_tn, top20_tn = top_k_capture(y_all[te_time_idx], p_te, 0.20)
    temporal_results[name] = {
        "roc_auc": round(float(roc_auc_score(y_all[te_time_idx], p_te)), 4),
        "pr_auc": round(float(average_precision_score(y_all[te_time_idx], p_te)), 4),
        "top20_fail_capture": round(cap20_t, 4),
        "top20_fail_rate": round(rate20_t, 4)
    }

# Run 10-seed stability test on winning model (70/30 stratified splits)
seed_aucs = []
seed_prs = []
seed_cap20 = []
for seed in range(10):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=100 + seed)
    tr_i, te_i = next(sss.split(X_all, y_all))
    pipe = make_models()[best_model_name]
    pipe.fit(X_all[tr_i], y_all[tr_i])
    p_s = pipe.predict_proba(X_all[te_i])[:, 1]
    seed_aucs.append(float(roc_auc_score(y_all[te_i], p_s)))
    seed_prs.append(float(average_precision_score(y_all[te_i], p_s)))
    c20, _, _, _ = top_k_capture(y_all[te_i], p_s, 0.20)
    seed_cap20.append(c20)

stability = {
    "seeds": 10,
    "roc_auc_mean": round(float(np.mean(seed_aucs)), 4),
    "roc_auc_std": round(float(np.std(seed_aucs)), 4),
    "roc_auc_min": round(float(np.min(seed_aucs)), 4),
    "roc_auc_max": round(float(np.max(seed_aucs)), 4),
    "pr_auc_mean": round(float(np.mean(seed_prs)), 4),
    "top20_capture_mean": round(float(np.mean(seed_cap20)), 4)
}

# Decile lift analysis on winning model's out-of-fold probabilities
decile_df = pd.DataFrame({"fail": y_all, "prob": best_probs})
decile_df = decile_df.sort_values("prob", ascending=False).reset_index(drop=True)
decile_df["decile"] = pd.qcut(decile_df.index, 10, labels=[f"D{i}" for i in range(1, 11)])
decile_summary = decile_df.groupby("decile", observed=False).agg(
    runs=("fail", "count"),
    fails=("fail", "sum"),
    fail_rate=("fail", "mean"),
    avg_prob=("prob", "mean")
).reset_index()
decile_summary["lift"] = decile_summary["fail_rate"] / fail_rate
decile_summary["cum_fails_pct"] = decile_summary["fails"].cumsum() / n_fail
decile_summary["cum_runs_pct"] = decile_summary["runs"].cumsum() / n_rows

# Root-cause sensor analysis using Mann-Whitney U and KS tests on active sensors
sensor_rows = []
for col in raw_x.columns:
    if zero_var_mask[col] or high_miss_mask[col]:
        continue
    s_pass = raw_x.loc[raw_y["fail"] == 0, col].dropna()
    s_fail = raw_x.loc[raw_y["fail"] == 1, col].dropna()
    if len(s_fail) < 20 or len(s_pass) < 100:
        continue
    u_stat, p_val = stats.mannwhitneyu(s_fail, s_pass, alternative="two-sided")
    ks_stat, ks_p = stats.ks_2samp(s_fail, s_pass)
    med_pass = float(s_pass.median())
    med_fail = float(s_fail.median())
    iqr_pass = float(s_pass.quantile(0.75) - s_pass.quantile(0.25))
    shift = (med_fail - med_pass) / iqr_pass if iqr_pass > 1e-9 else 0.0
    sensor_rows.append({
        "sensor": col,
        "mw_pvalue": float(p_val),
        "neg_log10_p": float(-np.log10(max(p_val, 1e-30))),
        "ks_stat": round(float(ks_stat), 4),
        "median_pass": round(med_pass, 4),
        "median_fail": round(med_fail, 4),
        "median_shift_iqr": round(float(shift), 3),
        "missing_pct": round(float(missing_pct[col] * 100), 2)
    })

sensors_df = pd.DataFrame(sensor_rows).sort_values("mw_pvalue").reset_index(drop=True)
top12_sensors = sensors_df.head(12).to_dict(orient="records")

# Illustrative business cost model grounded in semiconductor packaging & ATE test economics
# Base scenario: escaped failing die costs $180 (packaging + final ATE + scrap/RMA), early probe hold/re-test costs $15
def eval_cost_model(probs, y_true, c_miss=180.0, c_inspect=15.0):
    no_screen_cost = float(y_true.sum() * c_miss)
    best_th, best_savings, best_stats = 0.5, -1e18, None
    curve = []
    for th in np.linspace(0.05, 0.90, 86):
        pred = (probs >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        # Flagged runs (tp + fp) pay inspection cost; missed fails (fn) pay escape cost
        total_cost = float((tp + fp) * c_inspect + fn * c_miss)
        savings = no_screen_cost - total_cost
        curve.append({"threshold": round(float(th), 3), "savings": round(savings, 2), "flagged_pct": round(float((tp + fp) / len(y_true)), 4), "recall": round(float(tp / y_true.sum()), 4)})
        if savings > best_savings:
            best_savings = savings
            best_th = float(th)
            best_stats = {
                "c_miss": c_miss,
                "c_inspect": c_inspect,
                "cost_ratio": round(c_miss / c_inspect, 1),
                "optimal_threshold": round(best_th, 2),
                "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                "flagged_runs": int(tp + fp),
                "flagged_pct": round(float((tp + fp) / len(y_true) * 100), 1),
                "fails_caught_pct": round(float(tp / y_true.sum() * 100), 1),
                "baseline_cost_1567": round(no_screen_cost, 2),
                "model_cost_1567": round(total_cost, 2),
                "net_savings_1567": round(savings, 2),
                "savings_pct": round(float(savings / no_screen_cost * 100), 1),
                "annual_savings_100k": round(float(savings * (100000.0 / len(y_true))), 0)
            }
    return best_stats, curve

cost_base, cost_curve = eval_cost_model(best_probs, y_all, 180.0, 15.0)
cost_low, _ = eval_cost_model(best_probs, y_all, 90.0, 15.0)
cost_high, _ = eval_cost_model(best_probs, y_all, 300.0, 15.0)

# Save all verified metrics to JSON
summary = {
    "dataset": {
        "source": "UCI Machine Learning Repository - SECOM Semiconductor Manufacturing Dataset",
        "rows": n_rows,
        "sensors_raw": n_sensors,
        "pass_count": n_pass,
        "fail_count": n_fail,
        "fail_rate_pct": round(fail_rate * 100, 2),
        "duplicate_rows": dup_rows,
        "date_min": date_min,
        "date_max": date_max,
        "timestamps_monotonic": is_monotonic,
        "total_missing_cells": total_missing_cells,
        "total_missing_pct": round(total_missing_pct * 100, 2),
        "max_sensor_missing_pct": round(max_missing_pct * 100, 2),
        "zero_variance_sensors": n_zero_var,
        "high_missing_gt50_sensors": n_high_missing,
        "dropped_sensors_audit": n_dropped_audit,
        "kept_sensors_audit": n_kept_audit,
        "partial_missing_active_sensors": n_partial_missing,
        "complete_active_sensors": n_complete_active
    },
    "monthly_drift": monthly.to_dict(orient="records"),
    "cv_results": cv_results,
    "best_model": best_model_name,
    "temporal_split": {
        "train_runs": int(len(tr_time_idx)),
        "train_fails": int(y_all[tr_time_idx].sum()),
        "train_fail_rate_pct": round(float(y_all[tr_time_idx].mean() * 100), 2),
        "test_runs": int(len(te_time_idx)),
        "test_fails": int(y_all[te_time_idx].sum()),
        "test_fail_rate_pct": round(float(y_all[te_time_idx].mean() * 100), 2),
        "cutoff_timestamp": str(raw_y["timestamp"].iloc[tr_time_idx[-1]]),
        "results": temporal_results
    },
    "stability_10_seeds": stability,
    "decile_lift": decile_summary.round(4).to_dict(orient="records"),
    "top12_sensors": top12_sensors,
    "illustrative_cost_model": {
        "note": "Illustrative cost model grounded in semiconductor packaging & ATE test economics; not actual fab accounting data.",
        "base_180_15": cost_base,
        "conservative_90_15": cost_low,
        "high_value_soc_300_15": cost_high
    }
}

with open(os.path.join(BASE_DIR, "metrics_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

# Chart 1: Data Quality Audit & Monthly Yield Drift
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0]})

months = monthly["month"].tolist()
rates = (monthly["fail_rate"] * 100).tolist()
runs = monthly["runs"].tolist()
x_m = np.arange(len(months))

bars1 = ax1.bar(x_m, rates, width=0.52, color=[ALERT_RED if r > 10 else BLUE for r in rates], edgecolor="none", zorder=3)
ax1.axhline(fail_rate * 100, color=NAVY, linestyle="--", linewidth=1.3, label=f"Overall Fail Rate ({fail_rate*100:.2f}%)", zorder=4)
for b, r, n_r in zip(bars1, rates, runs):
    ax1.text(b.get_x() + b.get_width()/2, r + 0.6, f"{r:.1f}%\n(n={n_r})", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=TEXT)
ax1.set_xticks(x_m)
ax1.set_xticklabels(months, fontsize=10)
ax1.set_ylabel("Yield Fail Rate (%)", fontsize=10.5, fontweight="bold")
ax1.set_ylim(0, max(rates) + 5.0)
ax1.set_title("Yield Fail Rate Shifted Sharply Across Production Months", fontsize=12, fontweight="bold", color=NAVY, pad=10, loc="left")
ax1.legend(frameon=False, fontsize=9.5, loc="upper right")

cats = ["Active\n(Partial NAs)", "Zero Variance\n(Dropped)", "Active\n(Complete)", ">50% Missing\n(Dropped)"]
vals = [n_partial_missing, n_zero_var, n_complete_active, n_high_missing]
cols = [BLUE, MUTED, CYAN, NAVY]
y_c = np.arange(len(cats))
bars2 = ax2.barh(y_c, vals, height=0.55, color=cols, zorder=3)
for b, v in zip(bars2, vals):
    ax2.text(v + 6, b.get_y() + b.get_height()/2, f"{v} ({v/n_sensors*100:.1f}%)", va="center", ha="left", fontsize=9.5, fontweight="bold", color=TEXT)
ax2.set_yticks(y_c)
ax2.set_yticklabels(cats, fontsize=10)
ax2.invert_yaxis()
ax2.set_xlabel("Number of Sensors (Total = 590)", fontsize=10.5, fontweight="bold")
ax2.set_xlim(0, max(vals) + 125)
ax2.set_title("Sensor Audit Removed 144 Noisy or Constant Signals", fontsize=12, fontweight="bold", color=NAVY, pad=10, loc="left")

plt.tight_layout(pad=2.0)
plt.savefig(os.path.join(CHART_DIR, "chart1_data_audit_and_drift.png"), dpi=300, bbox_inches="tight")
plt.close()

# Chart 2: Model Comparison (5-Fold Stratified CV)
m_names = list(cv_results.keys())
m_short = [
    "Logistic Reg.\n(L2, Balanced)",
    "Logistic Reg.\n+ SMOTE",
    "Random Forest\n(Balanced)",
    "LightGBM\n(Balanced)",
    "HistGradient\nBoosting"
]
rocs = [cv_results[m]["roc_auc"] for m in m_names]
prs = [cv_results[m]["pr_auc"] for m in m_names]
order = np.argsort(rocs)[::-1]
m_short_ord = [m_short[i] for i in order]
rocs_ord = [rocs[i] for i in order]
prs_ord = [prs[i] for i in order]
names_ord = [m_names[i] for i in order]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
y_pos = np.arange(len(m_short_ord))

c_roc = [NAVY if n == best_model_name else BLUE for n in names_ord]
b1 = ax1.barh(y_pos, rocs_ord, height=0.55, color=c_roc, zorder=3)
ax1.axvline(0.50, color=MUTED, linestyle="--", linewidth=1.2, label="Random (0.50)")
for b, v in zip(b1, rocs_ord):
    ax1.text(v + 0.012, b.get_y() + b.get_height()/2, f"{v:.4f}", va="center", fontsize=10, fontweight="bold", color=TEXT)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(m_short_ord, fontsize=10)
ax1.invert_yaxis()
ax1.set_xlim(0.45, 0.85)
ax1.set_xlabel("Out-of-Fold ROC-AUC", fontsize=10.5, fontweight="bold")
ax1.set_title("ROC-AUC (5-Fold Leak-Free CV)", fontsize=12, fontweight="bold", color=NAVY, loc="left", pad=8)
ax1.legend(frameon=False, fontsize=9, loc="lower right")

c_pr = [NAVY if n == best_model_name else CYAN for n in names_ord]
b2 = ax2.barh(y_pos, prs_ord, height=0.55, color=c_pr, zorder=3)
ax2.axvline(fail_rate, color=ALERT_RED, linestyle="--", linewidth=1.2, label=f"Baseline ({fail_rate:.3f})")
for b, v in zip(b2, prs_ord):
    ax2.text(v + 0.008, b.get_y() + b.get_height()/2, f"{v:.4f} ({v/fail_rate:.1f}x)", va="center", fontsize=10, fontweight="bold", color=TEXT)
ax2.set_xlim(0, max(prs_ord) + 0.11)
ax2.set_xlabel("Out-of-Fold PR-AUC (Average Precision)", fontsize=10.5, fontweight="bold")
ax2.set_title("PR-AUC vs 6.64% Fail Baseline", fontsize=12, fontweight="bold", color=NAVY, loc="left", pad=8)
ax2.legend(frameon=False, fontsize=9, loc="lower right")

plt.tight_layout(pad=2.0)
plt.savefig(os.path.join(CHART_DIR, "chart2_model_comparison.png"), dpi=300, bbox_inches="tight")
plt.close()

# Chart 3: Decile Lift & Cumulative Fail Capture
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
decs = decile_summary["decile"].tolist()
d_rates = (decile_summary["fail_rate"] * 100).tolist()
x_d = np.arange(len(decs))

bar_cols = [NAVY if i == 0 else (BLUE if i == 1 else "#9EB7C7") for i in range(len(decs))]
bd = ax1.bar(x_d, d_rates, width=0.62, color=bar_cols, zorder=3)
ax1.axhline(fail_rate * 100, color=ALERT_RED, linestyle="--", linewidth=1.3, label=f"Overall Fail Rate ({fail_rate*100:.2f}%)")
for i, (b, r) in enumerate(zip(bd, d_rates)):
    if i < 3 or i == 9:
        ax1.text(b.get_x() + b.get_width()/2, r + 0.6, f"{r:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=TEXT)
ax1.set_xticks(x_d)
ax1.set_xticklabels(decs, fontsize=9.5)
ax1.set_xlabel("Predicted Risk Decile (D1 = Highest Risk)", fontsize=10.5, fontweight="bold")
ax1.set_ylabel("Actual Yield Fail Rate (%)", fontsize=10.5, fontweight="bold")
ax1.set_ylim(0, max(d_rates) + 4.5)
ax1.set_title("Top Risk Decile Shows Strong Failure Concentration", fontsize=12, fontweight="bold", color=NAVY, loc="left", pad=8)
ax1.legend(frameon=False, fontsize=9, loc="upper right")

cum_x = [0.0] + (decile_summary["cum_runs_pct"] * 100).tolist()
cum_y = [0.0] + (decile_summary["cum_fails_pct"] * 100).tolist()
ax2.plot(cum_x, cum_y, color=NAVY, linewidth=2.5, marker="o", markersize=5, label=f"{best_model_name.split(' (')[0]}")
ax2.plot([0, 100], [0, 100], color=MUTED, linestyle="--", linewidth=1.3, label="Random Inspection")
top20_y = float(decile_summary.loc[1, "cum_fails_pct"] * 100)
ax2.scatter([20], [top20_y], color=ALERT_RED, s=70, zorder=5)
ax2.annotate(f"Top 20% runs catch\n{top20_y:.1f}% of all fails", xy=(20, top20_y), xytext=(34, top20_y - 24),
             arrowprops=dict(arrowstyle="->", color=ALERT_RED, lw=1.4), fontsize=9.5, fontweight="bold", color=ALERT_RED)
ax2.set_xlabel("% of Production Runs Inspected", fontsize=10.5, fontweight="bold")
ax2.set_ylabel("% of Yield Failures Caught", fontsize=10.5, fontweight="bold")
ax2.set_xlim(0, 100)
ax2.set_ylim(0, 105)
ax2.set_title("Cumulative Yield Failure Capture Curve", fontsize=12, fontweight="bold", color=NAVY, loc="left", pad=8)
ax2.legend(frameon=False, fontsize=9.5, loc="lower right")

plt.tight_layout(pad=2.0)
plt.savefig(os.path.join(CHART_DIR, "chart3_decile_lift_and_roc.png"), dpi=300, bbox_inches="tight")
plt.close()

# Chart 4: Top 12 Critical Root-Cause Sensors
top12_df = sensors_df.head(12)
fig, ax = plt.subplots(figsize=(10.5, 4.4))
y_s = np.arange(len(top12_df))
s_cols = [NAVY if i < 3 else BLUE for i in range(len(top12_df))]
bs = ax.barh(y_s, top12_df["neg_log10_p"], height=0.62, color=s_cols, zorder=3)
ax.axvline(-np.log10(0.05), color=MUTED, linestyle=":", linewidth=1.2, label="p = 0.05")
ax.axvline(-np.log10(0.05 / n_kept_audit), color=ALERT_RED, linestyle="--", linewidth=1.2, label=f"Bonferroni (p = {0.05/n_kept_audit:.4f})")
for b, row in zip(bs, top12_df.itertuples()):
    direction = "+" if row.median_shift_iqr >= 0 else "-"
    ax.text(max(row.neg_log10_p + 0.12, 4.10), b.get_y() + b.get_height()/2,
            f"p={row.mw_pvalue:.1e}  |  KS={row.ks_stat:.2f}  |  Shift {direction}{abs(row.median_shift_iqr):.2f} IQR",
            va="center", fontsize=9, fontweight="bold", color=TEXT)
ax.set_yticks(y_s)
ax.set_yticklabels(top12_df["sensor"], fontsize=10, fontweight="bold")
ax.invert_yaxis()
ax.set_xlim(0, top12_df["neg_log10_p"].max() + 3.2)
ax.set_xlabel("Statistical Separation: -log10(Mann-Whitney U p-value)", fontsize=10.5, fontweight="bold")
ax.set_title("Top 12 Process Sensors Separating Yield Failures From Passing Runs", fontsize=12.5, fontweight="bold", color=NAVY, loc="left", pad=10)
ax.legend(frameon=False, fontsize=9.5, loc="lower right")

plt.tight_layout(pad=1.6)
plt.savefig(os.path.join(CHART_DIR, "chart4_top_sensors_root_cause.png"), dpi=300, bbox_inches="tight")
plt.close()

# Chart 5: Illustrative Cost Impact vs Decision Threshold
curve_df = pd.DataFrame(cost_curve)
fig, ax = plt.subplots(figsize=(10.5, 4.3))
ax.plot(curve_df["threshold"], curve_df["savings"] / 1000.0, color=NAVY, linewidth=2.6, label="Net Savings per 1,567 Runs ($K)")
ax.axhline(0, color=MUTED, linestyle="--", linewidth=1.1)
opt_th = cost_base["optimal_threshold"]
opt_sav = cost_base["net_savings_1567"] / 1000.0
ax.scatter([opt_th], [opt_sav], color=BLUE, s=85, zorder=5)
ax.axvline(opt_th, color=BLUE, linestyle=":", linewidth=1.4)
ax.annotate(
    f"Optimal Cutoff = {opt_th:.2f}\nSaves ${cost_base['net_savings_1567']:,.0f} / 1,567 runs ({cost_base['savings_pct']:.1f}%)\nCatches {cost_base['fails_caught_pct']:.1f}% fails by checking {cost_base['flagged_pct']:.1f}% runs",
    xy=(opt_th, opt_sav),
    xytext=(min(opt_th + 0.14, 0.56), opt_sav * 0.72),
    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.5),
    fontsize=9.5, fontweight="bold", color=NAVY,
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#F4F7F9", edgecolor=BLUE, lw=1)
)
ax.set_xlabel("Model Risk Threshold for Early Probe Re-Test", fontsize=10.5, fontweight="bold")
ax.set_ylabel("Illustrative Net Cost Savings ($ Thousands)", fontsize=10.5, fontweight="bold")
ax.set_title("Threshold Optimization Maximizes Savings Under Illustrative Test Economics (\$180 Escape vs \$15 Re-Test)", fontsize=11.8, fontweight="bold", color=NAVY, loc="left", pad=10)
ax.set_xlim(0.05, 0.90)

plt.tight_layout(pad=1.6)
plt.savefig(os.path.join(CHART_DIR, "chart5_threshold_cost_impact.png"), dpi=300, bbox_inches="tight")
plt.close()

print("ANALYSIS_COMPLETE")
print("BEST_MODEL:", best_model_name)
print(json.dumps(summary["dataset"], indent=2))
print("CV_RESULTS:", json.dumps(summary["cv_results"], indent=2))
print("TEMPORAL_BEST:", json.dumps(summary["temporal_split"]["results"][best_model_name], indent=2))
print("STABILITY:", json.dumps(summary["stability_10_seeds"], indent=2))
print("COST_BASE:", json.dumps(summary["illustrative_cost_model"]["base_180_15"], indent=2))
print("TOP5_SENSORS:", json.dumps(summary["top12_sensors"][:5], indent=2))
