"""SECOM yield-risk analysis for the EdoAnalytics portfolio.

The script audits the public UCI SECOM files, trains leak-free models,
applies FDR and informative-missingness tests, calibrates probabilities
without using holdout labels, and writes metrics_summary.json plus charts.
"""

from __future__ import annotations

import json
import os
import warnings
from importlib.metadata import version

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from matplotlib import font_manager
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import calibration_curve
from sklearn.model_selection import cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHART_DIR = os.path.join(BASE_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

NAVY = "#0F2944"
BLUE = "#0079D2"
CYAN = "#3EBCD2"
SLATE = "#3F5661"
MUTED = "#758D99"
GRID = "#D5DFE5"
BG = "#FFFFFF"
ALERT_RED = "#C00000"
TEXT = "#0C0C0C"
PALE = "#9EB7C7"

FDR_ALPHA = 0.05
HIGH_MISSING_FLAG = 20.0
COST_MISS = 180.0
COST_INSPECT = 15.0


def configure_plot_style():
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


def add_watermark(fig):
    fig.text(
        0.995,
        0.008,
        "EdoAnalytics",
        ha="right",
        va="bottom",
        fontsize=9,
        color=MUTED,
        alpha=0.9,
    )


def library_versions():
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "imbalanced-learn",
        "lightgbm",
        "matplotlib",
    ]
    return {name: version(name) for name in packages}


class SensorQualityFilter(BaseEstimator, TransformerMixin):
    """Drop high-missing and constant sensors using training-fold statistics only."""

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


def load_secom(data_dir=DATA_DIR):
    raw_x = pd.read_csv(os.path.join(data_dir, "secom.data"), sep=r"\s+", header=None)
    raw_x.columns = [f"S{i:03d}" for i in range(raw_x.shape[1])]
    raw_y = pd.read_csv(
        os.path.join(data_dir, "secom_labels.data"),
        sep=r"\s+",
        header=None,
        names=["raw_label", "timestamp_str"],
    )
    raw_y["timestamp"] = pd.to_datetime(raw_y["timestamp_str"], format="%d/%m/%Y %H:%M:%S")
    raw_y["fail"] = (raw_y["raw_label"] == 1).astype(int)
    return raw_x, raw_y


def audit_dataset(raw_x, raw_y):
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

    df_time = pd.DataFrame({"timestamp": raw_y["timestamp"], "fail": raw_y["fail"]})
    df_time["month"] = df_time["timestamp"].dt.to_period("M").astype(str)
    monthly = (
        df_time.groupby("month")
        .agg(runs=("fail", "count"), fails=("fail", "sum"), fail_rate=("fail", "mean"))
        .reset_index()
    )

    dataset = {
        "source": "UCI Machine Learning Repository - SECOM Semiconductor Manufacturing Dataset",
        "citation": "McCann, M. and Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305",
        "rows": n_rows,
        "sensors_raw": n_sensors,
        "pass_count": n_pass,
        "fail_count": n_fail,
        "fail_rate_pct": round(fail_rate * 100, 2),
        "duplicate_rows": dup_rows,
        "date_min": str(raw_y["timestamp"].min()),
        "date_max": str(raw_y["timestamp"].max()),
        "timestamps_monotonic": bool(raw_y["timestamp"].is_monotonic_increasing),
        "total_missing_cells": total_missing_cells,
        "total_missing_pct": round(total_missing_pct * 100, 2),
        "max_sensor_missing_pct": round(max_missing_pct * 100, 2),
        "zero_variance_sensors": n_zero_var,
        "high_missing_gt50_sensors": n_high_missing,
        "dropped_sensors_audit": n_dropped_audit,
        "kept_sensors_audit": n_kept_audit,
        "partial_missing_active_sensors": n_partial_missing,
        "complete_active_sensors": n_complete_active,
    }
    masks = {
        "missing_pct": missing_pct,
        "zero_var_mask": zero_var_mask,
        "high_miss_mask": high_miss_mask,
        "fail_rate": fail_rate,
        "n_rows": n_rows,
        "n_sensors": n_sensors,
        "n_fail": n_fail,
        "n_kept_audit": n_kept_audit,
        "n_partial_missing": n_partial_missing,
        "n_complete_active": n_complete_active,
        "n_zero_var": n_zero_var,
        "n_high_missing": n_high_missing,
    }
    return dataset, monthly, masks


def make_models():
    return {
        "Logistic Regression (L2, Balanced)": Pipeline(
            [
                ("filter", SensorQualityFilter(0.50)),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("select", SelectKBest(f_classif, k=40)),
                (
                    "clf",
                    LogisticRegression(
                        C=0.05, class_weight="balanced", max_iter=1000, random_state=42
                    ),
                ),
            ]
        ),
        "Logistic Regression + SMOTE": ImbPipeline(
            [
                ("filter", SensorQualityFilter(0.50)),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("select", SelectKBest(f_classif, k=40)),
                ("smote", SMOTE(random_state=42)),
                ("clf", LogisticRegression(C=0.05, max_iter=1000, random_state=42)),
            ]
        ),
        "Random Forest (Balanced)": Pipeline(
            [
                ("filter", SensorQualityFilter(0.50)),
                ("imputer", SimpleImputer(strategy="median")),
                ("select", SelectKBest(f_classif, k=60)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_depth=6,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "LightGBM (Balanced)": Pipeline(
            [
                ("filter", SensorQualityFilter(0.50)),
                ("imputer", SimpleImputer(strategy="median")),
                ("select", SelectKBest(f_classif, k=60)),
                (
                    "clf",
                    lgb.LGBMClassifier(
                        n_estimators=200,
                        max_depth=3,
                        num_leaves=7,
                        learning_rate=0.03,
                        min_child_samples=25,
                        subsample=0.8,
                        colsample_bytree=0.7,
                        class_weight="balanced",
                        random_state=42,
                        verbose=-1,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting (Balanced)": Pipeline(
            [
                ("filter", SensorQualityFilter(0.50)),
                ("imputer", SimpleImputer(strategy="median")),
                ("select", SelectKBest(f_classif, k=60)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=150,
                        max_depth=3,
                        learning_rate=0.03,
                        min_samples_leaf=25,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def top_k_capture(y_true, y_prob, frac=0.20):
    k = max(1, int(round(len(y_true) * frac)))
    idx = np.argsort(y_prob)[::-1][:k]
    captured = int(y_true[idx].sum())
    recall_k = float(captured / y_true.sum()) if y_true.sum() else 0.0
    rate_k = float(captured / k)
    return recall_k, rate_k, captured, k


def best_f1_threshold(y_true, probs):
    best_f1, best_th = 0.0, 0.5
    for th in np.linspace(0.10, 0.90, 81):
        preds = (probs >= th).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = float(f1), float(th)
    return best_f1, best_th


def summarize_scores(y_true, probs, fold_aucs=None, fold_prs=None):
    roc = float(roc_auc_score(y_true, probs))
    pr = float(average_precision_score(y_true, probs))
    best_f1, best_th = best_f1_threshold(y_true, probs)
    preds_opt = (probs >= best_th).astype(int)
    cap20, rate20, cap20_n, top20_n = top_k_capture(y_true, probs, 0.20)
    out = {
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "best_f1": round(best_f1, 4),
        "best_f1_threshold": round(best_th, 2),
        "recall_at_best_f1": round(float(recall_score(y_true, preds_opt)), 4),
        "precision_at_best_f1": round(float(precision_score(y_true, preds_opt, zero_division=0)), 4),
        "top20_fail_capture": round(cap20, 4),
        "top20_fail_rate": round(rate20, 4),
        "top20_fails_caught": cap20_n,
        "top20_runs": top20_n,
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
    }
    if fold_aucs is not None:
        out["roc_auc_fold_std"] = round(float(np.std(fold_aucs)), 4)
    if fold_prs is not None:
        out["pr_auc_fold_std"] = round(float(np.std(fold_prs)), 4)
    return out


def run_cv(X_all, y_all, skf):
    models = make_models()
    cv_results = {}
    oof_probs = {}
    for name, pipe in models.items():
        probs = np.zeros(len(y_all))
        fold_aucs = []
        fold_prs = []
        for tr_idx, va_idx in skf.split(X_all, y_all):
            fitted = clone(pipe)
            fitted.fit(X_all[tr_idx], y_all[tr_idx])
            p = fitted.predict_proba(X_all[va_idx])[:, 1]
            probs[va_idx] = p
            fold_aucs.append(roc_auc_score(y_all[va_idx], p))
            fold_prs.append(average_precision_score(y_all[va_idx], p))
        oof_probs[name] = probs
        cv_results[name] = summarize_scores(y_all, probs, fold_aucs, fold_prs)
    best_model_name = max(
        cv_results.keys(), key=lambda m: (cv_results[m]["roc_auc"] + cv_results[m]["pr_auc"])
    )
    return cv_results, oof_probs, best_model_name


def run_temporal_split(X_all, y_all, timestamps):
    order_idx = np.argsort(timestamps.values)
    split_pt = int(round(len(order_idx) * 0.70))
    tr_time_idx = order_idx[:split_pt]
    te_time_idx = order_idx[split_pt:]
    temporal_results = {}
    temporal_probs = {}
    for name, pipe in make_models().items():
        fitted = clone(pipe)
        fitted.fit(X_all[tr_time_idx], y_all[tr_time_idx])
        p_te = fitted.predict_proba(X_all[te_time_idx])[:, 1]
        temporal_probs[name] = p_te
        cap20_t, rate20_t, cap20_tn, top20_tn = top_k_capture(y_all[te_time_idx], p_te, 0.20)
        temporal_results[name] = {
            "roc_auc": round(float(roc_auc_score(y_all[te_time_idx], p_te)), 4),
            "pr_auc": round(float(average_precision_score(y_all[te_time_idx], p_te)), 4),
            "top20_fail_capture": round(cap20_t, 4),
            "top20_fail_rate": round(rate20_t, 4),
            "top20_fails_caught": cap20_tn,
            "top20_runs": top20_tn,
            "brier_score": round(float(brier_score_loss(y_all[te_time_idx], p_te)), 4),
        }
    split_info = {
        "train_idx": tr_time_idx,
        "test_idx": te_time_idx,
        "train_runs": int(len(tr_time_idx)),
        "train_fails": int(y_all[tr_time_idx].sum()),
        "train_fail_rate_pct": round(float(y_all[tr_time_idx].mean() * 100), 2),
        "test_runs": int(len(te_time_idx)),
        "test_fails": int(y_all[te_time_idx].sum()),
        "test_fail_rate_pct": round(float(y_all[te_time_idx].mean() * 100), 2),
        "cutoff_timestamp": str(pd.Timestamp(timestamps.iloc[tr_time_idx[-1]])),
    }
    return split_info, temporal_results, temporal_probs


def run_stability(X_all, y_all, best_model_name):
    seed_aucs, seed_prs, seed_cap20 = [], [], []
    for seed in range(10):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=100 + seed)
        tr_i, te_i = next(sss.split(X_all, y_all))
        pipe = clone(make_models()[best_model_name])
        pipe.fit(X_all[tr_i], y_all[tr_i])
        p_s = pipe.predict_proba(X_all[te_i])[:, 1]
        seed_aucs.append(float(roc_auc_score(y_all[te_i], p_s)))
        seed_prs.append(float(average_precision_score(y_all[te_i], p_s)))
        c20, _, _, _ = top_k_capture(y_all[te_i], p_s, 0.20)
        seed_cap20.append(c20)
    return {
        "seeds": 10,
        "roc_auc_mean": round(float(np.mean(seed_aucs)), 4),
        "roc_auc_std": round(float(np.std(seed_aucs)), 4),
        "roc_auc_min": round(float(np.min(seed_aucs)), 4),
        "roc_auc_max": round(float(np.max(seed_aucs)), 4),
        "pr_auc_mean": round(float(np.mean(seed_prs)), 4),
        "top20_capture_mean": round(float(np.mean(seed_cap20)), 4),
    }


def decile_lift_table(y_all, best_probs, fail_rate, n_fail, n_rows):
    decile_df = pd.DataFrame({"fail": y_all, "prob": best_probs})
    decile_df = decile_df.sort_values("prob", ascending=False).reset_index(drop=True)
    decile_df["decile"] = pd.qcut(decile_df.index, 10, labels=[f"D{i}" for i in range(1, 11)])
    decile_summary = (
        decile_df.groupby("decile", observed=False)
        .agg(runs=("fail", "count"), fails=("fail", "sum"), fail_rate=("fail", "mean"), avg_prob=("prob", "mean"))
        .reset_index()
    )
    decile_summary["lift"] = decile_summary["fail_rate"] / fail_rate
    decile_summary["cum_fails_pct"] = decile_summary["fails"].cumsum() / n_fail
    decile_summary["cum_runs_pct"] = decile_summary["runs"].cumsum() / n_rows
    return decile_summary


def benjamini_hochberg(pvalues):
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([])
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = q
    return out


def sensor_hypothesis_tests(raw_x, raw_y, masks):
    missing_pct = masks["missing_pct"]
    zero_var_mask = masks["zero_var_mask"]
    high_miss_mask = masks["high_miss_mask"]
    sensor_rows = []
    for col in raw_x.columns:
        if bool(zero_var_mask[col]) or bool(high_miss_mask[col]):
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
        miss_pct = float(missing_pct[col] * 100)
        sensor_rows.append(
            {
                "sensor": col,
                "mw_statistic": float(u_stat),
                "mw_pvalue": float(p_val),
                "ks_stat": float(ks_stat),
                "ks_pvalue": float(ks_p),
                "median_pass": round(med_pass, 4),
                "median_fail": round(med_fail, 4),
                "median_shift_iqr": round(float(shift), 3),
                "missing_pct": round(miss_pct, 2),
                "n_observed_pass": int(len(s_pass)),
                "n_observed_fail": int(len(s_fail)),
                "high_missing_flag": bool(miss_pct >= HIGH_MISSING_FLAG),
            }
        )

    sensors_df = pd.DataFrame(sensor_rows)
    sensors_df["mw_fdr_qvalue"] = benjamini_hochberg(sensors_df["mw_pvalue"].values)
    sensors_df["ks_fdr_qvalue"] = benjamini_hochberg(sensors_df["ks_pvalue"].values)
    sensors_df["mw_fdr_significant"] = sensors_df["mw_fdr_qvalue"] <= FDR_ALPHA
    sensors_df["ks_fdr_significant"] = sensors_df["ks_fdr_qvalue"] <= FDR_ALPHA
    sensors_df["neg_log10_p"] = -np.log10(sensors_df["mw_pvalue"].clip(lower=1e-30))
    sensors_df["neg_log10_fdr_q"] = -np.log10(sensors_df["mw_fdr_qvalue"].clip(lower=1e-30))
    sensors_df = sensors_df.sort_values(["mw_fdr_qvalue", "mw_pvalue"]).reset_index(drop=True)

    n_tested = int(len(sensors_df))
    n_raw_sig = int((sensors_df["mw_pvalue"] < 0.05).sum())
    n_fdr_sig = int(sensors_df["mw_fdr_significant"].sum())
    n_ks_fdr_sig = int(sensors_df["ks_fdr_significant"].sum())
    n_bonferroni = int((sensors_df["mw_pvalue"] < (0.05 / max(n_tested, 1))).sum())
    fdr_survivors = sensors_df.loc[sensors_df["mw_fdr_significant"], "sensor"].tolist()

    serializable = sensors_df.copy()
    for col in ["mw_pvalue", "ks_pvalue", "mw_fdr_qvalue", "ks_fdr_qvalue", "neg_log10_p", "neg_log10_fdr_q", "ks_stat"]:
        serializable[col] = serializable[col].astype(float)

    top12 = []
    for row in serializable.head(12).to_dict(orient="records"):
        top12.append(
            {
                "sensor": row["sensor"],
                "mw_pvalue": float(row["mw_pvalue"]),
                "mw_fdr_qvalue": float(row["mw_fdr_qvalue"]),
                "mw_fdr_significant": bool(row["mw_fdr_significant"]),
                "neg_log10_p": float(row["neg_log10_p"]),
                "ks_stat": round(float(row["ks_stat"]), 4),
                "ks_pvalue": float(row["ks_pvalue"]),
                "ks_fdr_qvalue": float(row["ks_fdr_qvalue"]),
                "median_pass": row["median_pass"],
                "median_fail": row["median_fail"],
                "median_shift_iqr": row["median_shift_iqr"],
                "missing_pct": row["missing_pct"],
                "high_missing_flag": bool(row["high_missing_flag"]),
                "n_observed_pass": int(row["n_observed_pass"]),
                "n_observed_fail": int(row["n_observed_fail"]),
            }
        )

    summary = {
        "n_sensors_tested": n_tested,
        "fdr_method": "Benjamini-Hochberg",
        "fdr_alpha": FDR_ALPHA,
        "n_raw_mw_p_lt_0_05": n_raw_sig,
        "n_bonferroni_survivors": n_bonferroni,
        "n_mw_fdr_survivors": n_fdr_sig,
        "n_ks_fdr_survivors": n_ks_fdr_sig,
        "mw_fdr_survivor_sensors": fdr_survivors,
        "high_missing_flag_threshold_pct": HIGH_MISSING_FLAG,
    }
    return sensors_df, top12, summary


def missingness_contingency(raw_x, raw_y, sensor):
    missing = raw_x[sensor].isna().astype(int)
    fail = raw_y["fail"].astype(int)
    table = pd.crosstab(missing, fail)
    for idx in (0, 1):
        if idx not in table.index:
            table.loc[idx] = 0
    for col in (0, 1):
        if col not in table.columns:
            table[col] = 0
    table = table.sort_index().sort_index(axis=1)
    observed = table.loc[[0, 1], [0, 1]].values
    odds_ratio, fisher_p = stats.fisher_exact(observed)
    chi2, chi_p, dof, expected = stats.chi2_contingency(observed, correction=False)
    n_obs_pass = int(((missing == 0) & (fail == 0)).sum())
    n_miss_pass = int(((missing == 1) & (fail == 0)).sum())
    n_obs_fail = int(((missing == 0) & (fail == 1)).sum())
    n_miss_fail = int(((missing == 1) & (fail == 1)).sum())
    miss_rate_pass = float(n_miss_pass / max(n_miss_pass + n_obs_pass, 1))
    miss_rate_fail = float(n_miss_fail / max(n_miss_fail + n_obs_fail, 1))
    return {
        "sensor": sensor,
        "missing_pct": round(float(missing.mean() * 100), 2),
        "n_observed_pass": n_obs_pass,
        "n_missing_pass": n_miss_pass,
        "n_observed_fail": n_obs_fail,
        "n_missing_fail": n_miss_fail,
        "missing_rate_pass_pct": round(miss_rate_pass * 100, 2),
        "missing_rate_fail_pct": round(miss_rate_fail * 100, 2),
        "fisher_odds_ratio": round(float(odds_ratio), 4) if np.isfinite(odds_ratio) else None,
        "fisher_pvalue": float(fisher_p),
        "chi_square": round(float(chi2), 4),
        "chi_square_pvalue": float(chi_p),
        "chi_square_dof": int(dof),
        "min_expected_count": round(float(np.min(expected)), 4),
    }


def informative_missingness_tests(raw_x, raw_y, masks, sensors_df):
    missing_pct = masks["missing_pct"]
    zero_var_mask = masks["zero_var_mask"]
    high_miss_mask = masks["high_miss_mask"]
    tested = []
    for col in raw_x.columns:
        if bool(zero_var_mask[col]) or bool(high_miss_mask[col]):
            continue
        if float(missing_pct[col]) <= 0:
            continue
        tested.append(missingness_contingency(raw_x, raw_y, col))

    miss_df = pd.DataFrame(tested)
    if len(miss_df):
        miss_df["fisher_fdr_qvalue"] = benjamini_hochberg(miss_df["fisher_pvalue"].values)
        miss_df["fisher_fdr_significant"] = miss_df["fisher_fdr_qvalue"] <= FDR_ALPHA
        miss_df = miss_df.sort_values("fisher_pvalue").reset_index(drop=True)
    else:
        miss_df["fisher_fdr_qvalue"] = []
        miss_df["fisher_fdr_significant"] = []

    focus = {}
    for sensor in ("S247", "S519"):
        row = missingness_contingency(raw_x, raw_y, sensor)
        match = miss_df.loc[miss_df["sensor"] == sensor]
        if len(match):
            row["fisher_fdr_qvalue"] = float(match.iloc[0]["fisher_fdr_qvalue"])
            row["fisher_fdr_significant"] = bool(match.iloc[0]["fisher_fdr_significant"])
        sensor_rank = sensors_df.loc[sensors_df["sensor"] == sensor]
        if len(sensor_rank):
            row["mw_pvalue"] = float(sensor_rank.iloc[0]["mw_pvalue"])
            row["mw_fdr_qvalue"] = float(sensor_rank.iloc[0]["mw_fdr_qvalue"])
            row["mw_fdr_significant"] = bool(sensor_rank.iloc[0]["mw_fdr_significant"])
            row["n_observed_for_mw_pass"] = int(sensor_rank.iloc[0]["n_observed_pass"])
            row["n_observed_for_mw_fail"] = int(sensor_rank.iloc[0]["n_observed_fail"])
        focus[sensor] = row

    n_fdr = int(miss_df["fisher_fdr_significant"].sum()) if len(miss_df) else 0
    summary = {
        "n_active_sensors_with_any_missing": int(len(miss_df)),
        "n_fisher_fdr_significant": n_fdr,
        "focus_sensors": focus,
        "note": (
            "S247 and S519 remain in the active set because missingness is 45.63%, "
            "below the 50% drop rule. Mann-Whitney tests use observed values only, "
            "so the informative-missingness test checks whether the missingness "
            "pattern itself tracks yield failure."
        ),
    }
    top_missing = []
    if len(miss_df):
        for row in miss_df.head(10).to_dict(orient="records"):
            top_missing.append(
                {
                    "sensor": row["sensor"],
                    "missing_pct": row["missing_pct"],
                    "missing_rate_pass_pct": row["missing_rate_pass_pct"],
                    "missing_rate_fail_pct": row["missing_rate_fail_pct"],
                    "fisher_pvalue": float(row["fisher_pvalue"]),
                    "fisher_fdr_qvalue": float(row["fisher_fdr_qvalue"]),
                    "fisher_fdr_significant": bool(row["fisher_fdr_significant"]),
                    "fisher_odds_ratio": row["fisher_odds_ratio"],
                }
            )
    summary["top_missingness_associations"] = top_missing
    return miss_df, summary


def fit_platt(scores, y):
    """Fit a sigmoid map from model scores to probabilities."""
    calibrator = LogisticRegression(solver="lbfgs", max_iter=1000)
    calibrator.fit(np.asarray(scores, dtype=float).reshape(-1, 1), y)
    return calibrator


def apply_platt(calibrator, scores):
    return calibrator.predict_proba(np.asarray(scores, dtype=float).reshape(-1, 1))[:, 1]


def calibrated_oof_probs(y_all, raw_probs, skf):
    """Cross-fit Platt scaling on uncalibrated out-of-fold scores.

    For each fold, the sigmoid map is fit only on out-of-fold scores from the
    other folds, so the held-out labels never enter that fold's calibrator.
    """
    cal_probs = np.zeros(len(y_all))
    fold_slopes = []
    dummy_x = np.zeros((len(y_all), 1))
    for tr_idx, va_idx in skf.split(dummy_x, y_all):
        calibrator = fit_platt(raw_probs[tr_idx], y_all[tr_idx])
        fold_slopes.append(float(calibrator.coef_[0][0]))
        cal_probs[va_idx] = apply_platt(calibrator, raw_probs[va_idx])
    return cal_probs, fold_slopes


def calibrated_temporal_probs(X_all, y_all, model_name, train_idx, test_idx):
    """Fit the model on the training window and Platt-scale with train-only CV scores."""
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    train_cv_probs = cross_val_predict(
        clone(make_models()[model_name]),
        X_all[train_idx],
        y_all[train_idx],
        cv=inner_cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    calibrator = fit_platt(train_cv_probs, y_all[train_idx])
    raw_model = clone(make_models()[model_name])
    raw_model.fit(X_all[train_idx], y_all[train_idx])
    raw_te = raw_model.predict_proba(X_all[test_idx])[:, 1]
    cal_te = apply_platt(calibrator, raw_te)
    return raw_te, cal_te, calibrator, float(calibrator.coef_[0][0])


def reliability_points(y_true, probs, n_bins=8):
    frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=n_bins, strategy="quantile")
    return {
        "mean_predicted": [round(float(x), 4) for x in mean_pred],
        "fraction_positive": [round(float(x), 4) for x in frac_pos],
    }


def eval_cost_model(probs, y_true, c_miss=COST_MISS, c_inspect=COST_INSPECT, threshold=None):
    no_screen_cost = float(y_true.sum() * c_miss)
    curve = []
    best_th, best_savings, best_stats = 0.5, -1e18, None
    if threshold is not None:
        thresholds = [threshold]
    else:
        lo = float(np.min(probs))
        hi = float(np.max(probs))
        if hi <= lo:
            thresholds = [lo]
        else:
            thresholds = np.linspace(lo, hi, 86)
    for th in thresholds:
        pred = (probs >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        total_cost = float((tp + fp) * c_inspect + fn * c_miss)
        savings = no_screen_cost - total_cost
        flagged = int(tp + fp)
        curve.append(
            {
                "threshold": round(float(th), 3),
                "savings": round(savings, 2),
                "flagged_pct": round(float(flagged / len(y_true)), 4),
                "recall": round(float(tp / y_true.sum()), 4) if y_true.sum() else 0.0,
            }
        )
        if savings > best_savings:
            best_savings = savings
            best_th = float(th)
            n = len(y_true)
            best_stats = {
                "c_miss": c_miss,
                "c_inspect": c_inspect,
                "cost_ratio": round(c_miss / c_inspect, 1),
                "optimal_threshold": round(best_th, 4),
                "threshold_source": "frozen" if threshold is not None else "tuned_on_this_score_set",
                "n_runs": int(n),
                "n_fails": int(y_true.sum()),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "flagged_runs": flagged,
                "flagged_pct": round(float(flagged / n * 100), 1),
                "fails_caught_pct": round(float(tp / y_true.sum() * 100), 1) if y_true.sum() else 0.0,
                "baseline_cost": round(no_screen_cost, 2),
                "model_cost": round(total_cost, 2),
                "net_savings": round(savings, 2),
                "savings_pct": round(float(savings / no_screen_cost * 100), 1) if no_screen_cost else 0.0,
                "savings_per_100_runs": round(float(savings * (100.0 / n)), 2),
                "annual_savings_100k": round(float(savings * (100000.0 / n)), 0),
            }
    return best_stats, curve


def apply_frozen_threshold(probs, y_true, threshold, c_miss=COST_MISS, c_inspect=COST_INSPECT):
    stats_row, _ = eval_cost_model(probs, y_true, c_miss, c_inspect, threshold=threshold)
    return stats_row


def save_charts(
    monthly,
    dataset,
    masks,
    cv_results,
    best_model_name,
    decile_summary,
    sensors_df,
    cost_cv_curve,
    cost_cv_stats,
    cost_temporal_curve,
    cost_temporal_stats,
    cal_cv_probs,
    raw_cv_probs,
    y_all,
    fail_rate,
):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0]})
    months = monthly["month"].tolist()
    rates = (monthly["fail_rate"] * 100).tolist()
    runs = monthly["runs"].tolist()
    x_m = np.arange(len(months))
    bars1 = ax1.bar(
        x_m, rates, width=0.52, color=[ALERT_RED if r > 10 else BLUE for r in rates], edgecolor="none", zorder=3
    )
    ax1.axhline(
        fail_rate * 100, color=NAVY, linestyle="--", linewidth=1.3, label=f"Overall Fail Rate ({fail_rate*100:.2f}%)", zorder=4
    )
    for b, r, n_r in zip(bars1, rates, runs):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            r + 0.6,
            f"{r:.1f}%\n(n={n_r})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=TEXT,
        )
    ax1.set_xticks(x_m)
    ax1.set_xticklabels(months, fontsize=10)
    ax1.set_ylabel("Yield Fail Rate (%)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, max(rates) + 5.0)
    ax1.set_title(
        "Yield Fail Rate Shifted Sharply Across Production Months",
        fontsize=12,
        fontweight="bold",
        color=NAVY,
        pad=10,
        loc="left",
    )
    ax1.legend(frameon=False, fontsize=9.5, loc="upper right")

    cats = ["Active\n(Partial NAs)", "Zero Variance\n(Dropped)", "Active\n(Complete)", ">50% Missing\n(Dropped)"]
    vals = [
        masks["n_partial_missing"],
        masks["n_zero_var"],
        masks["n_complete_active"],
        masks["n_high_missing"],
    ]
    cols = [BLUE, MUTED, CYAN, NAVY]
    y_c = np.arange(len(cats))
    bars2 = ax2.barh(y_c, vals, height=0.55, color=cols, zorder=3)
    n_sensors = masks["n_sensors"]
    for b, v in zip(bars2, vals):
        ax2.text(v + 6, b.get_y() + b.get_height() / 2, f"{v} ({v/n_sensors*100:.1f}%)", va="center", ha="left", fontsize=9.5, fontweight="bold", color=TEXT)
    ax2.set_yticks(y_c)
    ax2.set_yticklabels(cats, fontsize=10)
    ax2.invert_yaxis()
    ax2.set_xlabel("Number of Sensors (Total = 590)", fontsize=10.5, fontweight="bold")
    ax2.set_xlim(0, max(vals) + 125)
    ax2.set_title(
        f"Sensor Audit Removed {dataset['dropped_sensors_audit']} Noisy or Constant Signals",
        fontsize=12,
        fontweight="bold",
        color=NAVY,
        pad=10,
        loc="left",
    )
    plt.tight_layout(pad=2.0)
    add_watermark(fig)
    plt.savefig(os.path.join(CHART_DIR, "chart1_data_audit_and_drift.png"), dpi=300, bbox_inches="tight")
    plt.close()

    m_names = list(cv_results.keys())
    m_short = [
        "Logistic Reg.\n(L2, Balanced)",
        "Logistic Reg.\n+ SMOTE",
        "Random Forest\n(Balanced)",
        "LightGBM\n(Balanced)",
        "HistGradient\nBoosting",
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
        ax1.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=10, fontweight="bold", color=TEXT)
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
        ax2.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.4f} ({v/fail_rate:.1f}x)", va="center", fontsize=10, fontweight="bold", color=TEXT)
    ax2.set_xlim(0, max(prs_ord) + 0.11)
    ax2.set_xlabel("Out-of-Fold PR-AUC (Average Precision)", fontsize=10.5, fontweight="bold")
    ax2.set_title(f"PR-AUC vs {fail_rate*100:.2f}% Fail Baseline", fontsize=12, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax2.legend(frameon=False, fontsize=9, loc="lower right")
    plt.tight_layout(pad=2.0)
    add_watermark(fig)
    plt.savefig(os.path.join(CHART_DIR, "chart2_model_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    decs = decile_summary["decile"].astype(str).tolist()
    d_rates = (decile_summary["fail_rate"] * 100).tolist()
    x_d = np.arange(len(decs))
    bar_cols = [NAVY if i == 0 else (BLUE if i == 1 else PALE) for i in range(len(decs))]
    bd = ax1.bar(x_d, d_rates, width=0.62, color=bar_cols, zorder=3)
    ax1.axhline(fail_rate * 100, color=ALERT_RED, linestyle="--", linewidth=1.3, label=f"Overall Fail Rate ({fail_rate*100:.2f}%)")
    for i, (b, r) in enumerate(zip(bd, d_rates)):
        if i < 3 or i == 9:
            ax1.text(b.get_x() + b.get_width() / 2, r + 0.6, f"{r:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=TEXT)
    ax1.set_xticks(x_d)
    ax1.set_xticklabels(decs, fontsize=9.5)
    ax1.set_xlabel("Predicted Risk Decile (D1 = Highest Risk)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Actual Yield Fail Rate (%)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, max(d_rates) + 4.5)
    ax1.set_title("Top Risk Decile Shows Strong Failure Concentration", fontsize=12, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax1.legend(frameon=False, fontsize=9, loc="upper right")

    cum_x = [0.0] + (decile_summary["cum_runs_pct"] * 100).tolist()
    cum_y = [0.0] + (decile_summary["cum_fails_pct"] * 100).tolist()
    ax2.plot(cum_x, cum_y, color=NAVY, linewidth=2.5, marker="o", markersize=5, label=best_model_name.split(" (")[0])
    ax2.plot([0, 100], [0, 100], color=MUTED, linestyle="--", linewidth=1.3, label="Random Inspection")
    top20_y = float(decile_summary.loc[1, "cum_fails_pct"] * 100)
    ax2.scatter([20], [top20_y], color=ALERT_RED, s=70, zorder=5)
    ax2.annotate(
        f"Top 20% runs catch\n{top20_y:.1f}% of all fails",
        xy=(20, top20_y),
        xytext=(34, top20_y - 24),
        arrowprops=dict(arrowstyle="->", color=ALERT_RED, lw=1.4),
        fontsize=9.5,
        fontweight="bold",
        color=ALERT_RED,
    )
    ax2.set_xlabel("% of Production Runs Inspected", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("% of Yield Failures Caught", fontsize=10.5, fontweight="bold")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 105)
    ax2.set_title("Cumulative Yield Failure Capture Curve", fontsize=12, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax2.legend(frameon=False, fontsize=9.5, loc="lower right")
    plt.tight_layout(pad=2.0)
    add_watermark(fig)
    plt.savefig(os.path.join(CHART_DIR, "chart3_decile_lift_and_roc.png"), dpi=300, bbox_inches="tight")
    plt.close()

    top12_df = sensors_df.head(12)
    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    y_s = np.arange(len(top12_df))
    s_cols = []
    labels = []
    for row in top12_df.itertuples():
        labels.append(f"{row.sensor}*" if row.high_missing_flag else row.sensor)
        if row.high_missing_flag:
            s_cols.append(ALERT_RED)
        elif row.mw_fdr_significant:
            s_cols.append(NAVY)
        else:
            s_cols.append(BLUE)
    bs = ax.barh(y_s, top12_df["neg_log10_fdr_q"], height=0.62, color=s_cols, zorder=3)
    ax.axvline(-np.log10(FDR_ALPHA), color=ALERT_RED, linestyle="--", linewidth=1.2, label="BH FDR q = 0.05")
    for b, row in zip(bs, top12_df.itertuples()):
        direction = "+" if row.median_shift_iqr >= 0 else "-"
        miss_note = f"  |  missing {row.missing_pct:.1f}%" if row.high_missing_flag else ""
        ax.text(
            max(row.neg_log10_fdr_q + 0.08, 1.55),
            b.get_y() + b.get_height() / 2,
            f"q={row.mw_fdr_qvalue:.1e}  |  KS={row.ks_stat:.2f}  |  Shift {direction}{abs(row.median_shift_iqr):.2f} IQR{miss_note}",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=TEXT,
        )
    ax.set_yticks(y_s)
    ax.set_yticklabels(labels, fontsize=10, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, max(top12_df["neg_log10_fdr_q"].max() + 3.6, 4.5))
    ax.set_xlabel("Statistical Separation After FDR: -log10(Benjamini-Hochberg q-value)", fontsize=10.5, fontweight="bold")
    ax.set_title("Top Sensors After FDR Correction, With High-Missingness Flags", fontsize=12.5, fontweight="bold", color=NAVY, loc="left", pad=10)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    plt.tight_layout(pad=1.6)
    add_watermark(fig)
    plt.savefig(os.path.join(CHART_DIR, "chart4_top_sensors_root_cause.png"), dpi=300, bbox_inches="tight")
    plt.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5))
    curve_cv = pd.DataFrame(cost_cv_curve)
    curve_te = pd.DataFrame(cost_temporal_curve)
    ax1.plot(curve_cv["threshold"], curve_cv["savings"] / 1000.0, color=NAVY, linewidth=2.4, label="Calibrated CV savings")
    ax1.axhline(0, color=MUTED, linestyle="--", linewidth=1.1)
    opt_th = cost_cv_stats["optimal_threshold"]
    opt_sav = cost_cv_stats["net_savings"] / 1000.0
    ax1.scatter([opt_th], [opt_sav], color=BLUE, s=80, zorder=5)
    ax1.axvline(opt_th, color=BLUE, linestyle=":", linewidth=1.3)
    ax1.set_xlabel("Calibrated Fail Probability Threshold", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Illustrative Net Savings ($ Thousands)", fontsize=10.5, fontweight="bold")
    ax1.set_title("CV Cost Curve on Calibrated Probabilities", fontsize=12, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax1.set_xlim(float(curve_cv["threshold"].min()), float(curve_cv["threshold"].max()))
    ax1.legend(frameon=False, fontsize=9, loc="best")

    ax2.plot(curve_te["threshold"], [s / max(cost_temporal_stats["n_runs"], 1) * 100 for s in curve_te["savings"]], color=CYAN, linewidth=2.4, label="Holdout savings / 100 runs")
    frozen = cost_temporal_stats["frozen_threshold_result"]
    ax2.axvline(opt_th, color=BLUE, linestyle=":", linewidth=1.3, label=f"CV cutoff {opt_th:.4f}")
    ax2.scatter([opt_th], [frozen["savings_per_100_runs"]], color=ALERT_RED, s=80, zorder=5)
    ax2.axhline(0, color=MUTED, linestyle="--", linewidth=1.1)
    ax2.set_xlabel("Calibrated Fail Probability Threshold", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Holdout Savings per 100 Runs ($)", fontsize=10.5, fontweight="bold")
    ax2.set_title("Chronological Holdout Under the Frozen CV Cutoff", fontsize=12, fontweight="bold", color=NAVY, loc="left", pad=8)
    te_min = float(curve_te["threshold"].min())
    te_max = float(curve_te["threshold"].max())
    ax2.set_xlim(min(te_min, opt_th), max(te_max, opt_th))
    ax2.legend(frameon=False, fontsize=9, loc="best")
    fig.suptitle(
        "Illustrative Cost Model After Platt Calibration (180 USD Escape vs 15 USD Re-Test)",
        fontsize=12.4,
        fontweight="bold",
        color=NAVY,
        x=0.01,
        ha="left",
    )
    plt.tight_layout(pad=1.8)
    add_watermark(fig)
    plt.savefig(os.path.join(CHART_DIR, "chart5_threshold_cost_impact.png"), dpi=300, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1.2, label="Perfect calibration")
    for probs, label, color in (
        (raw_cv_probs, "Uncalibrated OOF", BLUE),
        (cal_cv_probs, "Platt-calibrated OOF", NAVY),
    ):
        frac_pos, mean_pred = calibration_curve(y_all, probs, n_bins=8, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=2.1, color=color, label=label)
    ax.set_xlabel("Mean Predicted Fail Probability", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Observed Fail Rate", fontsize=10.5, fontweight="bold")
    ax.set_title("Reliability Curve for the Winning Model", fontsize=12.2, fontweight="bold", color=NAVY, loc="left", pad=10)
    axis_max = max(
        0.20,
        float(np.max(raw_cv_probs)) + 0.03,
        float(np.max(cal_cv_probs)) + 0.03,
    )
    ax.set_xlim(0, min(axis_max, 1.0))
    ax.set_ylim(0, min(max(0.20, axis_max), 1.0))
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    plt.tight_layout(pad=1.5)
    add_watermark(fig)
    plt.savefig(os.path.join(CHART_DIR, "chart6_probability_calibration.png"), dpi=300, bbox_inches="tight")
    plt.close()


def run_analysis(save=True):
    configure_plot_style()
    raw_x, raw_y = load_secom()
    dataset, monthly, masks = audit_dataset(raw_x, raw_y)
    X_all = raw_x.values
    y_all = raw_y["fail"].values
    fail_rate = masks["fail_rate"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    cv_results, oof_probs, best_model_name = run_cv(X_all, y_all, skf)
    best_probs = oof_probs[best_model_name]
    split_info, temporal_results, temporal_probs = run_temporal_split(X_all, y_all, raw_y["timestamp"])
    stability = run_stability(X_all, y_all, best_model_name)
    decile_summary = decile_lift_table(y_all, best_probs, fail_rate, masks["n_fail"], masks["n_rows"])
    sensors_df, top12_sensors, fdr_summary = sensor_hypothesis_tests(raw_x, raw_y, masks)
    _, missingness_summary = informative_missingness_tests(raw_x, raw_y, masks, sensors_df)

    raw_cv_probs = best_probs
    cal_cv_probs, cv_platt_slopes = calibrated_oof_probs(y_all, raw_cv_probs, skf)
    raw_te, cal_te, _, temporal_platt_slope = calibrated_temporal_probs(
        X_all, y_all, best_model_name, split_info["train_idx"], split_info["test_idx"]
    )
    y_te = y_all[split_info["test_idx"]]

    calibration = {
        "method": "Platt sigmoid calibration",
        "implementation": (
            "Cross-fitted logistic map from uncalibrated out-of-fold scores to fail probability. "
            "Temporal calibration fits the sigmoid on 3-fold CV scores from the training window only."
        ),
        "leakage_control": (
            "Each CV fold calibrator is fit on out-of-fold scores and labels from the other folds only. "
            "The chronological holdout calibrator is fit only on training-window CV scores."
        ),
        "cv_platt_slopes": [round(s, 4) for s in cv_platt_slopes],
        "temporal_platt_slope": round(temporal_platt_slope, 4),
        "ranking_note": (
            "Headline ROC-AUC, PR-AUC, and top-20% capture stay on uncalibrated scores. "
            "Calibration is used for probability quality and the cost model."
        ),
        "cv_uncalibrated": {
            "roc_auc": round(float(roc_auc_score(y_all, raw_cv_probs)), 4),
            "pr_auc": round(float(average_precision_score(y_all, raw_cv_probs)), 4),
            "brier_score": round(float(brier_score_loss(y_all, raw_cv_probs)), 4),
            "log_loss": round(float(log_loss(y_all, np.clip(raw_cv_probs, 1e-6, 1 - 1e-6))), 4),
            "mean_predicted_fail_prob": round(float(np.mean(raw_cv_probs)), 4),
        },
        "cv_calibrated": {
            "roc_auc": round(float(roc_auc_score(y_all, cal_cv_probs)), 4),
            "pr_auc": round(float(average_precision_score(y_all, cal_cv_probs)), 4),
            "brier_score": round(float(brier_score_loss(y_all, cal_cv_probs)), 4),
            "log_loss": round(float(log_loss(y_all, np.clip(cal_cv_probs, 1e-6, 1 - 1e-6))), 4),
            "mean_predicted_fail_prob": round(float(np.mean(cal_cv_probs)), 4),
            "reliability": reliability_points(y_all, cal_cv_probs),
        },
        "temporal_uncalibrated": {
            "roc_auc": round(float(roc_auc_score(y_te, raw_te)), 4),
            "pr_auc": round(float(average_precision_score(y_te, raw_te)), 4),
            "brier_score": round(float(brier_score_loss(y_te, raw_te)), 4),
            "mean_predicted_fail_prob": round(float(np.mean(raw_te)), 4),
        },
        "temporal_calibrated": {
            "roc_auc": round(float(roc_auc_score(y_te, cal_te)), 4),
            "pr_auc": round(float(average_precision_score(y_te, cal_te)), 4),
            "brier_score": round(float(brier_score_loss(y_te, cal_te)), 4),
            "mean_predicted_fail_prob": round(float(np.mean(cal_te)), 4),
            "top20_fail_capture": round(top_k_capture(y_te, cal_te, 0.20)[0], 4),
            "top20_fail_rate": round(top_k_capture(y_te, cal_te, 0.20)[1], 4),
        },
        "observed_fail_rate": round(float(fail_rate), 4),
        "temporal_observed_fail_rate": round(float(y_te.mean()), 4),
    }

    cost_cv_cal, cost_cv_curve = eval_cost_model(cal_cv_probs, y_all, COST_MISS, COST_INSPECT)
    cost_cv_raw, _ = eval_cost_model(best_probs, y_all, COST_MISS, COST_INSPECT)
    frozen_th = cost_cv_cal["optimal_threshold"]
    cost_te_frozen = apply_frozen_threshold(cal_te, y_te, frozen_th, COST_MISS, COST_INSPECT)
    cost_te_retuned, cost_te_curve = eval_cost_model(cal_te, y_te, COST_MISS, COST_INSPECT)
    cost_low, _ = eval_cost_model(cal_cv_probs, y_all, 90.0, 15.0)
    cost_high, _ = eval_cost_model(cal_cv_probs, y_all, 300.0, 15.0)
    raw_frozen_th = cost_cv_raw["optimal_threshold"]
    cost_te_raw_frozen = apply_frozen_threshold(raw_te, y_te, raw_frozen_th, COST_MISS, COST_INSPECT)

    temporal_cost = {
        "n_runs": int(len(y_te)),
        "n_fails": int(y_te.sum()),
        "frozen_cv_threshold": frozen_th,
        "frozen_threshold_result": cost_te_frozen,
        "holdout_retuned_diagnostic": cost_te_retuned,
        "cv_savings_pct": cost_cv_cal["savings_pct"],
        "holdout_frozen_savings_pct": cost_te_frozen["savings_pct"],
        "savings_pct_surviving_temporal_drift": round(
            float(cost_te_frozen["savings_pct"]), 1
        ),
        "uncalibrated_cv_threshold": raw_frozen_th,
        "uncalibrated_holdout_frozen_result": cost_te_raw_frozen,
        "uncalibrated_cv_savings_pct": cost_cv_raw["savings_pct"],
        "uncalibrated_holdout_frozen_savings_pct": cost_te_raw_frozen["savings_pct"],
        "note": (
            "The operating cutoff is selected on calibrated out-of-fold CV scores, "
            "then frozen and applied to the chronological holdout. Holdout re-tuning "
            "is reported only as a diagnostic and is not used as the decision rule."
        ),
    }

    summary = {
        "library_versions": library_versions(),
        "dataset": dataset,
        "monthly_drift": monthly.to_dict(orient="records"),
        "cv_results": cv_results,
        "best_model": best_model_name,
        "temporal_split": {
            "train_runs": split_info["train_runs"],
            "train_fails": split_info["train_fails"],
            "train_fail_rate_pct": split_info["train_fail_rate_pct"],
            "test_runs": split_info["test_runs"],
            "test_fails": split_info["test_fails"],
            "test_fail_rate_pct": split_info["test_fail_rate_pct"],
            "cutoff_timestamp": split_info["cutoff_timestamp"],
            "results": temporal_results,
        },
        "stability_10_seeds": stability,
        "decile_lift": decile_summary.round(4).to_dict(orient="records"),
        "multiple_testing": fdr_summary,
        "top12_sensors": top12_sensors,
        "informative_missingness": missingness_summary,
        "probability_calibration": calibration,
        "illustrative_cost_model": {
            "note": "Illustrative cost model grounded in semiconductor packaging and ATE test economics; not actual fab accounting data.",
            "probability_basis": "Platt-calibrated scores, leak-free with respect to each evaluation fold or the chronological holdout.",
            "uncalibrated_cv_base_180_15": cost_cv_raw,
            "base_180_15": cost_cv_cal,
            "conservative_90_15": cost_low,
            "high_value_soc_300_15": cost_high,
            "temporal_holdout_base_180_15": temporal_cost,
        },
    }

    if save:
        with open(os.path.join(BASE_DIR, "metrics_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        save_charts(
            monthly=monthly,
            dataset=dataset,
            masks=masks,
            cv_results=cv_results,
            best_model_name=best_model_name,
            decile_summary=decile_summary,
            sensors_df=sensors_df,
            cost_cv_curve=cost_cv_curve,
            cost_cv_stats=cost_cv_cal,
            cost_temporal_curve=cost_te_curve,
            cost_temporal_stats=temporal_cost,
            cal_cv_probs=cal_cv_probs,
            raw_cv_probs=raw_cv_probs,
            y_all=y_all,
            fail_rate=fail_rate,
        )

    return {
        "summary": summary,
        "raw_x": raw_x,
        "raw_y": raw_y,
        "sensors_df": sensors_df,
        "decile_summary": decile_summary,
        "cal_cv_probs": cal_cv_probs,
        "raw_cv_probs": raw_cv_probs,
        "cal_te": cal_te,
        "y_te": y_te,
    }


def main():
    result = run_analysis(save=True)
    summary = result["summary"]
    print("ANALYSIS_COMPLETE")
    print("BEST_MODEL:", summary["best_model"])
    print(json.dumps(summary["dataset"], indent=2))
    print("CV_RESULTS:", json.dumps(summary["cv_results"], indent=2))
    print("TEMPORAL:", json.dumps(summary["temporal_split"], indent=2))
    print("FDR:", json.dumps(summary["multiple_testing"], indent=2))
    print("MISSINGNESS:", json.dumps(summary["informative_missingness"]["focus_sensors"], indent=2))
    print("CALIBRATION:", json.dumps(summary["probability_calibration"], indent=2))
    print("COST_CV:", json.dumps(summary["illustrative_cost_model"]["base_180_15"], indent=2))
    print("COST_TEMPORAL:", json.dumps(summary["illustrative_cost_model"]["temporal_holdout_base_180_15"], indent=2))
    print("TOP5_SENSORS:", json.dumps(summary["top12_sensors"][:5], indent=2))


if __name__ == "__main__":
    main()
