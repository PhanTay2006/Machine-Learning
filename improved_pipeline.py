"""
Leakage-Free Pure-ML Benchmark & Improvement Pipeline
UCI Diabetes 130-US Hospitals (71,518 unique patients, NO vs <30/>30).

Guarantees:
- Identical patient-level 80/20 stratified split (0 patient_nbr overlap).
- Stateless row-wise clinical feature engineering (no cross-row leakage).
- Fold-fitted frequency encoding, CategoricalDtype, TargetEncoder(cv=5),
  Convex Logit Blend weights (SLSQP), and decision thresholds on 5-Fold OOF ONLY.

Usage:
    pip install lightgbm catboost scipy
    python improved_pipeline.py
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit, expit

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping as lgb_early_stopping, log_evaluation as lgb_log_evaluation
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)

from data_preprocessor import DiabeticDataCleaner
from data_standardizer import DiabeticDataStandardizer

DATA_PATH = os.path.join(REPO_DIR, "diabetic_data.csv")
EXPIRED_HOSPICE_IDS = {11, 13, 14, 19, 20, 21}

MED_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide", "tolbutamide",
    "pioglitazone", "rosiglitazone", "acarbose", "miglitol", "troglitazone",
    "tolazamide", "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]

AGE_MAP = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35,
    "[40-50)": 45, "[50-60)": 55, "[60-70)": 65, "[70-80)": 75,
    "[80-90)": 85, "[90-100)": 95,
}


def icd9_group(code):
    if pd.isna(code):
        return "Missing"
    s = str(code).strip()
    if s.startswith(("V", "E")):
        return "Other"
    try:
        num = float(s)
    except ValueError:
        return "Other"
    if 390 <= num <= 459 or num == 785:
        return "Circulatory"
    elif 460 <= num <= 519 or num == 786:
        return "Respiratory"
    elif 520 <= num <= 579 or num == 787:
        return "Digestive"
    elif 250 <= num < 251:
        return "Diabetes"
    elif 800 <= num <= 999:
        return "Injury"
    elif 710 <= num <= 739:
        return "Musculoskeletal"
    elif 580 <= num <= 629 or num == 788:
        return "Genitourinary"
    elif 140 <= num <= 239:
        return "Neoplasms"
    return "Other"


def icd9_3digit(code):
    if pd.isna(code):
        return "Missing"
    s = str(code).strip()
    if s.startswith(("V", "E")):
        return s[:3]
    if "." in s:
        return s.split(".")[0]
    return s[:3]


def is_diag_in(s_vals, prefixes=None, num_range=None, diabetes_comp=False):
    for s in s_vals:
        if pd.isna(s):
            continue
        txt = str(s).strip()
        if diabetes_comp:
            if txt.startswith("250.") and not txt.startswith("250.0"):
                return 1
            continue
        if prefixes and any(txt.startswith(p) for p in prefixes):
            return 1
        if num_range and not txt.startswith(("V", "E")):
            try:
                v = float(txt)
                lo, hi = num_range
                if lo <= v < hi + 1:
                    return 1
            except ValueError:
                pass
    return 0


def engineer_features(df_dedup: pd.DataFrame):
    """Purely stateless row-wise feature engineering (zero cross-row leakage)."""
    df = df_dedup.copy()

    # Drop IDs, zero-variance cols, target
    drop_cols = ["encounter_id", "patient_nbr", "examide", "citoglipton", "readmitted"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Missingness flags (informative MNAR in multi-hospital EHR)
    for c in ["weight", "payer_code", "medical_specialty", "race"]:
        df[f"has_{c}"] = df[c].notna().astype(np.int8)

    # Drop raw weight (~97% missing; keep has_weight flag)
    if "weight" in df.columns:
        df = df.drop(columns=["weight"])

    # Discharge ID numeric flags before stringifying
    dd_num = pd.to_numeric(df["discharge_disposition_id"], errors="coerce")
    df["is_expired_or_hospice"] = dd_num.isin(EXPIRED_HOSPICE_IDS).astype(np.int8)
    df["discharged_home"] = (dd_num == 1).astype(np.int8)

    # Age midpoint
    df["age_mid"] = df["age"].map(AGE_MAP).astype(np.float32)

    # Prior utilization: KEEP SEPARATE + rich ratios/logs
    inp = df["number_inpatient"].astype(np.float32)
    emg = df["number_emergency"].astype(np.float32)
    out = df["number_outpatient"].astype(np.float32)
    tot = inp + emg + out
    df["total_prior_visits"] = tot
    df["inpatient_ratio"] = inp / (tot + 1.0)
    df["emergency_ratio"] = emg / (tot + 1.0)
    df["outpatient_ratio"] = out / (tot + 1.0)
    df["any_prior_inpatient"] = (inp > 0).astype(np.int8)
    df["any_prior_emergency"] = (emg > 0).astype(np.int8)
    df["log_inpatient"] = np.log1p(inp)
    df["log_emergency"] = np.log1p(emg)
    df["log_outpatient"] = np.log1p(out)
    df["log_total_visits"] = np.log1p(tot)

    # Stay intensity ratios & key clinical interactions
    t_hosp = df["time_in_hospital"].astype(np.float32).clip(lower=1.0)
    n_labs = df["num_lab_procedures"].astype(np.float32)
    n_meds = df["num_medications"].astype(np.float32)
    n_proc = df["num_procedures"].astype(np.float32)
    n_diag = df["number_diagnoses"].astype(np.float32)

    df["labs_per_day"] = n_labs / t_hosp
    df["meds_per_day"] = n_meds / t_hosp
    df["procs_per_day"] = n_proc / t_hosp
    df["diags_per_day"] = n_diag / t_hosp
    df["labs_per_diag"] = n_labs / (n_diag + 1.0)
    df["meds_per_diag"] = n_meds / (n_diag + 1.0)
    df["inpatient_x_time"] = inp * t_hosp
    df["inpatient_x_meds"] = inp * n_meds
    df["age_x_inpatient"] = df["age_mid"] * inp

    # Multi-resolution ICD-9
    for col in ["diag_1", "diag_2", "diag_3"]:
        df[f"{col}_3d"] = df[col].apply(icd9_3digit)
        df[f"{col}_grp"] = df[col].apply(icd9_group)

    d_mat = df[["diag_1", "diag_2", "diag_3"]].values
    df["has_heart_failure"] = [is_diag_in(r, prefixes=("428",)) for r in d_mat]
    df["has_renal_failure"] = [is_diag_in(r, prefixes=("584", "585", "586")) for r in d_mat]
    df["has_diabetes_comp"] = [is_diag_in(r, diabetes_comp=True) for r in d_mat]
    df["has_copd"] = [is_diag_in(r, prefixes=("491", "492", "496")) for r in d_mat]
    df["has_ischemic_heart"] = [is_diag_in(r, num_range=(410, 414)) for r in d_mat]
    df["has_cerebrovascular"] = [is_diag_in(r, num_range=(430, 438)) for r in d_mat]
    df["has_malignancy"] = [is_diag_in(r, num_range=(140, 239)) for r in d_mat]
    df["has_sepsis_infection"] = [is_diag_in(r, prefixes=("038", "486", "599")) for r in d_mat]
    comorb_cols = [
        "has_heart_failure", "has_renal_failure", "has_diabetes_comp", "has_copd",
        "has_ischemic_heart", "has_cerebrovascular", "has_malignancy", "has_sepsis_infection",
    ]
    df["comorbidity_flag_count"] = df[comorb_cols].sum(axis=1).astype(np.int8)

    grp_mat = df[["diag_1_grp", "diag_2_grp", "diag_3_grp"]].values
    df["num_unique_diag_groups"] = [len({g for g in r if g != "Missing"}) for r in grp_mat]

    # Medication trajectory features
    present_meds = [c for c in MED_COLS if c in df.columns]
    med_df = df[present_meds].fillna("No")
    df["num_active_meds"] = med_df.isin(["Steady", "Up", "Down"]).sum(axis=1).astype(np.int8)
    df["num_med_up"] = (med_df == "Up").sum(axis=1).astype(np.int8)
    df["num_med_down"] = (med_df == "Down").sum(axis=1).astype(np.int8)
    df["num_med_changes"] = (df["num_med_up"] + df["num_med_down"]).astype(np.int8)
    df["diabetes_med_ratio"] = df["num_active_meds"] / (n_meds + 1.0)

    df["insulin_ord"] = df["insulin"].map({"No": 0, "Down": 1, "Steady": 2, "Up": 3}).fillna(0).astype(np.int8)
    df["insulin_changed"] = df["insulin"].isin(["Up", "Down"]).astype(np.int8)
    df["change_bin"] = (df["change"] == "Ch").astype(np.int8)
    df["diabetesMed_bin"] = (df["diabetesMed"] == "Yes").astype(np.int8)

    df["a1c_ord"] = df["A1Cresult"].map({"None": 0, "Norm": 1, ">7": 2, ">8": 3}).fillna(0).astype(np.int8)
    df["was_a1c_tested"] = df["A1Cresult"].notna() & (df["A1Cresult"] != "None")
    df["was_a1c_tested"] = df["was_a1c_tested"].astype(np.int8)

    df["glu_ord"] = df["max_glu_serum"].map({"None": 0, "Norm": 1, ">200": 2, ">300": 3}).fillna(0).astype(np.int8)
    df["was_glu_tested"] = df["max_glu_serum"].notna() & (df["max_glu_serum"] != "None")
    df["was_glu_tested"] = df["was_glu_tested"].astype(np.int8)

    df["high_a1c_insulin_change"] = ((df["a1c_ord"] >= 2) & (df["insulin_changed"] == 1)).astype(np.int8)

    # Identify categorical columns (preserve granular IDs & codes as strings)
    cat_cols = [
        "race", "gender", "age", "admission_type_id", "discharge_disposition_id",
        "admission_source_id", "payer_code", "medical_specialty",
        "diag_1", "diag_2", "diag_3",
        "diag_1_3d", "diag_2_3d", "diag_3_3d",
        "diag_1_grp", "diag_2_grp", "diag_3_grp",
        "max_glu_serum", "A1Cresult", "change", "diabetesMed",
    ] + present_meds
    cat_cols = [c for c in cat_cols if c in df.columns]

    for c in cat_cols:
        df[c] = df[c].fillna("Missing").astype(str)

    # High-value interaction categoricals
    df["primary_diag_x_discharge"] = df["diag_1_grp"] + "_" + df["discharge_disposition_id"]
    df["specialty_x_discharge"] = df["medical_specialty"] + "_" + df["discharge_disposition_id"]
    cat_cols += ["primary_diag_x_discharge", "specialty_x_discharge"]

    num_cols = [c for c in df.columns if c not in cat_cols]
    return df, cat_cols, num_cols


def add_fold_freq_encoding(X_tr, X_va, X_te, cols):
    """Frequency encoding fitted strictly on X_tr."""
    X_tr = X_tr.copy()
    X_va = X_va.copy()
    X_te = X_te.copy()
    for c in cols:
        vc = X_tr[c].value_counts(normalize=True)
        X_tr[f"{c}_freq"] = X_tr[c].map(vc).fillna(0.0).astype(np.float32)
        X_va[f"{c}_freq"] = X_va[c].map(vc).fillna(0.0).astype(np.float32)
        X_te[f"{c}_freq"] = X_te[c].map(vc).fillna(0.0).astype(np.float32)
    return X_tr, X_va, X_te


def cast_fold_categoricals(X_tr, X_va, X_te, cat_cols):
    """Fit pandas CategoricalDtype strictly on X_tr; unseen become NaN."""
    X_tr = X_tr.copy()
    X_va = X_va.copy()
    X_te = X_te.copy()
    for c in cat_cols:
        cats = pd.Index(X_tr[c].unique())
        dtype = pd.CategoricalDtype(categories=cats)
        X_tr[c] = X_tr[c].astype(dtype)
        X_va[c] = X_va[c].astype(dtype)
        X_te[c] = X_te[c].astype(dtype)
    return X_tr, X_va, X_te


def pick_oof_thresholds(y_true, oof_prob):
    grid = np.linspace(0.25, 0.75, 101)
    th_acc = float(grid[np.argmax([accuracy_score(y_true, oof_prob >= t) for t in grid])])
    th_f1w = float(grid[np.argmax([f1_score(y_true, oof_prob >= t, average="weighted") for t in grid])])
    # Clinical high-recall threshold: highest threshold achieving OOF recall >= 0.58
    rec_ok = [t for t in grid if recall_score(y_true, oof_prob >= t) >= 0.58]
    th_rec58 = float(max(rec_ok)) if rec_ok else 0.42
    return th_acc, th_f1w, th_rec58


def report_model(name, y_train, oof_prob, y_test, test_prob, train_time=None):
    oof_auc = roc_auc_score(y_train, oof_prob)
    test_auc = roc_auc_score(y_test, test_prob)
    test_ll = log_loss(y_test, np.clip(test_prob, 1e-6, 1 - 1e-6))

    th_acc, th_f1w, th_rec58 = pick_oof_thresholds(y_train, oof_prob)

    acc_050 = accuracy_score(y_test, test_prob >= 0.50)
    acc_oof = accuracy_score(y_test, test_prob >= th_acc)
    f1w_oof = f1_score(y_test, test_prob >= th_f1w, average="weighted")
    f1_c1_acc = f1_score(y_test, test_prob >= th_acc)
    r_c1_acc = recall_score(y_test, test_prob >= th_acc)
    p_c1_acc = precision_score(y_test, test_prob >= th_acc)

    pred_r58 = test_prob >= th_rec58
    acc_r58 = accuracy_score(y_test, pred_r58)
    r_r58 = recall_score(y_test, pred_r58)
    p_r58 = precision_score(y_test, pred_r58)
    f1_r58 = f1_score(y_test, pred_r58)

    t_str = f" | time={train_time:.1f}s" if train_time is not None else ""
    print(f"\n[{name}]{t_str}")
    print(f"  OOF AUC={oof_auc:.4f} | TEST AUC={test_auc:.4f} | Δ(OOF-Test)={oof_auc-test_auc:+.4f} | LogLoss={test_ll:.4f}")
    print(f"  Acc@0.50={acc_050:.4f} | Acc@OOF_th({th_acc:.3f})={acc_oof:.4f} [C1 P={p_c1_acc:.4f}, R={r_c1_acc:.4f}, F1={f1_c1_acc:.4f}]")
    print(f"  F1(W)@OOF_th({th_f1w:.3f})={f1w_oof:.4f} | HighRecall@OOF_th({th_rec58:.3f}): Acc={acc_r58:.4f}, P={p_r58:.4f}, R={r_r58:.4f}, F1={f1_r58:.4f}")
    return {
        "name": name,
        "oof_auc": oof_auc,
        "test_auc": test_auc,
        "test_ll": test_ll,
        "acc_050": acc_050,
        "th_acc": th_acc,
        "acc_oof": acc_oof,
        "th_f1w": th_f1w,
        "f1w_oof": f1w_oof,
        "th_rec58": th_rec58,
        "acc_r58": acc_r58,
        "r_r58": r_r58,
        "p_r58": p_r58,
        "f1_r58": f1_r58,
    }


def main():
    t0 = time.time()
    df_raw = pd.read_csv(DATA_PATH, na_values="?", low_memory=False)
    df_dedup = df_raw.sort_values("encounter_id").drop_duplicates(subset=["patient_nbr"], keep="first").reset_index(drop=True)
    assert df_dedup["patient_nbr"].nunique() == len(df_dedup), "Duplicate patient_nbr remains!"
    y = (df_dedup["readmitted"] != "NO").astype(int).values
    patient_nbr = df_dedup["patient_nbr"].values
    dd_test_flag = pd.to_numeric(df_dedup["discharge_disposition_id"], errors="coerce").isin(EXPIRED_HOSPICE_IDS).values

    # Single authoritative split (matches repo's train_test_split(..., test_size=0.2, random_state=42, stratify=y))
    all_idx = np.arange(len(df_dedup))
    train_idx, test_idx = train_test_split(all_idx, test_size=0.2, random_state=42, stratify=y)
    assert set(patient_nbr[train_idx]).isdisjoint(patient_nbr[test_idx]), "Patient overlap detected!"
    assert len(train_idx) == 57214 and len(test_idx) == 14304
    y_train, y_test = y[train_idx], y[test_idx]
    non_expired_test_mask = ~dd_test_flag[test_idx]
    print(f"SPLIT VERIFIED: train={len(train_idx)}, test={len(test_idx)}, zero patient overlap, non-expired test={non_expired_test_mask.sum()}/{len(test_idx)}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(train_idx, y_train))

    # ==========================================================
    # ABLATION A: OLD REPO PIPELINE — WITHOUT SMOTE (5-Fold CV)
    # ==========================================================
    print("\n" + "=" * 75)
    print("ABLATIONS: EFFECT OF SMOTE (OLD PIPELINE)")
    print("=" * 75)
    cleaner = DiabeticDataCleaner()
    df_old_clean = cleaner.transform(df_raw).reset_index(drop=True)
    assert len(df_old_clean) == len(df_dedup)
    old_std = DiabeticDataStandardizer(test_size=0.2, random_state=42)
    X_old_tr, X_old_te, y_old_tr, y_old_te = old_std.prepare_data(df_old_clean)
    assert np.array_equal(y_old_tr.values, y_train) and np.array_equal(y_old_te.values, y_test), "Split mismatch!"

    t_ab = time.time()
    oof_old_nosmote = np.zeros(len(y_train))
    test_old_nosmote = np.zeros(len(y_test))
    for tr_i, va_i in folds:
        m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1, eval_metric="logloss")
        m.fit(X_old_tr.iloc[tr_i], y_train[tr_i])
        oof_old_nosmote[va_i] = m.predict_proba(X_old_tr.iloc[va_i])[:, 1]
        test_old_nosmote += m.predict_proba(X_old_te)[:, 1] / 5.0
    summary = []
    summary.append(report_model("OldPipe_XGB_NO_SMOTE_5F", y_train, oof_old_nosmote, y_test, test_old_nosmote, time.time() - t_ab))

    # Reference: Old pipeline WITH SMOTE (exact single-fit like notebook, evaluated with 0.50 & OOF-style note)
    t_sm = time.time()
    sm = SMOTE(sampling_strategy="auto", random_state=42)
    X_old_sm, y_old_sm = sm.fit_resample(X_old_tr, y_train)
    m_sm = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1, eval_metric="logloss")
    m_sm.fit(X_old_sm, y_old_sm)
    p_old_sm = m_sm.predict_proba(X_old_te)[:, 1]
    print(f"\n[OldPipe_XGB_WITH_SMOTE_NotebookRef] | time={time.time()-t_sm:.1f}s")
    print(f"  TEST AUC={roc_auc_score(y_test, p_old_sm):.4f} | LogLoss={log_loss(y_test, p_old_sm):.4f} | Acc@0.50={accuracy_score(y_test, p_old_sm>=0.50):.4f} | Acc@0.46={accuracy_score(y_test, p_old_sm>=0.46):.4f}")

    # ==========================================================
    # FEATURE ENGINEERING (ZERO LEAKAGE, STATELESS)
    # ==========================================================
    print("\n" + "=" * 75)
    print("BUILDING STATELESS CLINICAL FEATURES & TRAINING 5 DIVERSE PURE-ML MODELS")
    print("=" * 75)
    X_all, cat_cols, num_cols = engineer_features(df_dedup)
    X_train_full = X_all.iloc[train_idx].reset_index(drop=True)
    X_test_full = X_all.iloc[test_idx].reset_index(drop=True)
    freq_cols = [
        "diag_1", "diag_2", "diag_3", "diag_1_3d",
        "medical_specialty", "discharge_disposition_id", "admission_source_id", "payer_code",
    ]
    print(f"Engineered shape: {X_all.shape} ({len(num_cols)} num + {len(cat_cols)} cat + {len(freq_cols)} fold-freq)")

    # Storage for 5-fold OOF & test probabilities
    model_names = ["LightGBM", "CatBoost", "XGBoost", "HistGB", "LogReg"]
    oof_dict = {m: np.zeros(len(y_train)) for m in model_names}
    test_dict = {m: np.zeros(len(y_test)) for m in model_names}
    lgb_importances = np.zeros(len(num_cols) + len(cat_cols) + len(freq_cols))

    # --- MODEL 1: LightGBM (Native Categoricals + Strong Smoothing) ---
    t_m = time.time()
    for fold, (tr_i, va_i) in enumerate(folds):
        X_tr, X_va, X_te = add_fold_freq_encoding(X_train_full.iloc[tr_i], X_train_full.iloc[va_i], X_test_full, freq_cols)
        X_tr, X_va, X_te = cast_fold_categoricals(X_tr, X_va, X_te, cat_cols)
        m = LGBMClassifier(
            n_estimators=3000,
            learning_rate=0.025,
            num_leaves=31,
            max_depth=7,
            min_child_samples=80,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=1.5,
            reg_lambda=8.0,
            cat_smooth=40.0,
            cat_l2=20.0,
            max_cat_to_onehot=4,
            max_cat_threshold=32,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        m.fit(
            X_tr, y_train[tr_i],
            eval_set=[(X_va, y_train[va_i])],
            callbacks=[lgb_early_stopping(100, verbose=False), lgb_log_evaluation(0)],
        )
        oof_dict["LightGBM"][va_i] = m.predict_proba(X_va)[:, 1]
        test_dict["LightGBM"] += m.predict_proba(X_te)[:, 1] / 5.0
        lgb_importances += m.booster_.feature_importance(importance_type="gain") / 5.0
        feat_names_lgb = list(X_tr.columns)
    summary.append(report_model("NewFE_LightGBM_5F", y_train, oof_dict["LightGBM"], y_test, test_dict["LightGBM"], time.time() - t_m))

    # --- MODEL 2: CatBoost (Ordered Target Statistics + Oblivious Trees) ---
    t_m = time.time()
    for fold, (tr_i, va_i) in enumerate(folds):
        X_tr, X_va, X_te = add_fold_freq_encoding(X_train_full.iloc[tr_i], X_train_full.iloc[va_i], X_test_full, freq_cols)
        m = CatBoostClassifier(
            iterations=3000,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=8.0,
            random_strength=1.5,
            one_hot_max_size=10,
            max_ctr_complexity=1,
            eval_metric="Logloss",
            random_seed=42 + fold,
            thread_count=-1,
            verbose=0,
        )
        m.fit(
            X_tr, y_train[tr_i],
            cat_features=cat_cols,
            eval_set=(X_va, y_train[va_i]),
            early_stopping_rounds=100,
            use_best_model=True,
        )
        oof_dict["CatBoost"][va_i] = m.predict_proba(X_va)[:, 1]
        test_dict["CatBoost"] += m.predict_proba(X_te)[:, 1] / 5.0
    summary.append(report_model("NewFE_CatBoost_5F", y_train, oof_dict["CatBoost"], y_test, test_dict["CatBoost"], time.time() - t_m))

    # --- MODEL 3: XGBoost (Native Categoricals + Strong Regularization) ---
    t_m = time.time()
    for fold, (tr_i, va_i) in enumerate(folds):
        X_tr, X_va, X_te = add_fold_freq_encoding(X_train_full.iloc[tr_i], X_train_full.iloc[va_i], X_test_full, freq_cols)
        X_tr, X_va, X_te = cast_fold_categoricals(X_tr, X_va, X_te, cat_cols)
        m = XGBClassifier(
            n_estimators=3000,
            learning_rate=0.025,
            max_depth=5,
            min_child_weight=30,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_alpha=1.5,
            reg_lambda=10.0,
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=4,
            max_cat_threshold=32,
            eval_metric="logloss",
            early_stopping_rounds=100,
            random_state=42 + fold,
            n_jobs=-1,
        )
        m.fit(X_tr, y_train[tr_i], eval_set=[(X_va, y_train[va_i])], verbose=False)
        oof_dict["XGBoost"][va_i] = m.predict_proba(X_va)[:, 1]
        test_dict["XGBoost"] += m.predict_proba(X_te)[:, 1] / 5.0
    summary.append(report_model("NewFE_XGBoost_5F", y_train, oof_dict["XGBoost"], y_test, test_dict["XGBoost"], time.time() - t_m))

    # --- MODEL 4: HistGradientBoostingClassifier (Fold-fitted TargetEncoder) ---
    t_m = time.time()
    for fold, (tr_i, va_i) in enumerate(folds):
        X_tr, X_va, X_te = add_fold_freq_encoding(X_train_full.iloc[tr_i], X_train_full.iloc[va_i], X_test_full, freq_cols)
        all_num = [c for c in X_tr.columns if c not in cat_cols]
        te = TargetEncoder(target_type="binary", cv=5, smooth="auto", random_state=42 + fold)
        X_tr_te = te.fit_transform(X_tr[cat_cols], y_train[tr_i])
        X_va_te = te.transform(X_va[cat_cols])
        X_te_te = te.transform(X_te[cat_cols])
        X_tr_arr = np.hstack([X_tr[all_num].values.astype(np.float32), X_tr_te.astype(np.float32)])
        X_va_arr = np.hstack([X_va[all_num].values.astype(np.float32), X_va_te.astype(np.float32)])
        X_te_arr = np.hstack([X_te[all_num].values.astype(np.float32), X_te_te.astype(np.float32)])
        m = HistGradientBoostingClassifier(
            max_iter=1000,
            learning_rate=0.03,
            max_leaf_nodes=31,
            min_samples_leaf=80,
            l2_regularization=8.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=50,
            random_state=42 + fold,
        )
        m.fit(X_tr_arr, y_train[tr_i])
        oof_dict["HistGB"][va_i] = m.predict_proba(X_va_arr)[:, 1]
        test_dict["HistGB"] += m.predict_proba(X_te_arr)[:, 1] / 5.0
    summary.append(report_model("NewFE_HistGB_5F", y_train, oof_dict["HistGB"], y_test, test_dict["HistGB"], time.time() - t_m))

    # --- MODEL 5: Regularized Logistic Regression (Linear Diversity) ---
    t_m = time.time()
    low_card_cats = [c for c in cat_cols if X_train_full[c].nunique() <= 30]
    high_card_cats = [c for c in cat_cols if c not in low_card_cats]
    for fold, (tr_i, va_i) in enumerate(folds):
        X_tr, X_va, X_te = add_fold_freq_encoding(X_train_full.iloc[tr_i], X_train_full.iloc[va_i], X_test_full, freq_cols)
        all_num = [c for c in X_tr.columns if c not in cat_cols]
        pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), all_num),
            ("ohe", OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist"), low_card_cats),
            ("te", TargetEncoder(target_type="binary", cv=5, smooth="auto", random_state=42 + fold), high_card_cats),
        ])
        pipe = Pipeline([
            ("pre", pre),
            ("lr", LogisticRegression(C=0.2, max_iter=1000, solver="lbfgs", random_state=42)),
        ])
        pipe.fit(X_tr, y_train[tr_i])
        oof_dict["LogReg"][va_i] = pipe.predict_proba(X_va)[:, 1]
        test_dict["LogReg"] += pipe.predict_proba(X_te)[:, 1] / 5.0
    summary.append(report_model("NewFE_LogReg_5F", y_train, oof_dict["LogReg"], y_test, test_dict["LogReg"], time.time() - t_m))

    # ==========================================================
    # ABLATION B: NEW FEATURES + SMOTE (on XGBoost w/ TargetEncoder)
    # ==========================================================
    t_b = time.time()
    oof_new_sm = np.zeros(len(y_train))
    test_new_sm = np.zeros(len(y_test))
    for fold, (tr_i, va_i) in enumerate(folds):
        X_tr, X_va, X_te = add_fold_freq_encoding(X_train_full.iloc[tr_i], X_train_full.iloc[va_i], X_test_full, freq_cols)
        all_num = [c for c in X_tr.columns if c not in cat_cols]
        te = TargetEncoder(target_type="binary", cv=5, smooth="auto", random_state=42 + fold)
        X_tr_arr = np.hstack([X_tr[all_num].fillna(0).values.astype(np.float32), te.fit_transform(X_tr[cat_cols], y_train[tr_i]).astype(np.float32)])
        X_va_arr = np.hstack([X_va[all_num].fillna(0).values.astype(np.float32), te.transform(X_va[cat_cols]).astype(np.float32)])
        X_te_arr = np.hstack([X_te[all_num].fillna(0).values.astype(np.float32), te.transform(X_te[cat_cols]).astype(np.float32)])
        X_sm, y_sm = SMOTE(sampling_strategy="auto", random_state=42 + fold).fit_resample(X_tr_arr, y_train[tr_i])
        m = XGBClassifier(
            n_estimators=3000, learning_rate=0.025, max_depth=5, min_child_weight=30,
            subsample=0.8, colsample_bytree=0.6, reg_alpha=1.5, reg_lambda=10.0,
            tree_method="hist", eval_metric="logloss", early_stopping_rounds=100,
            random_state=42 + fold, n_jobs=-1,
        )
        m.fit(X_sm, y_sm, eval_set=[(X_va_arr, y_train[va_i])], verbose=False)
        oof_new_sm[va_i] = m.predict_proba(X_va_arr)[:, 1]
        test_new_sm += m.predict_proba(X_te_arr)[:, 1] / 5.0
    summary.append(report_model("NewFE_XGB_WITH_SMOTE_5F", y_train, oof_new_sm, y_test, test_new_sm, time.time() - t_b))

    # ==========================================================
    # ENSEMBLING: CONVEX LOGIT BLEND & NESTED LR META-STACKER
    # ==========================================================
    print("\n" + "=" * 75)
    print("ENSEMBLING (PURE-ML, STRICT OOF)")
    print("=" * 75)
    oof_mat = np.column_stack([oof_dict[m] for m in model_names])
    test_mat = np.column_stack([test_dict[m] for m in model_names])
    oof_logits = logit(np.clip(oof_mat, 1e-6, 1 - 1e-6))
    test_logits = logit(np.clip(test_mat, 1e-6, 1 - 1e-6))

    # 1) Convex Logit Blend with nested CV verification
    nested_oof_blend = np.zeros(len(y_train))
    blend_weights = []
    for tr_i, va_i in folds:
        def loss_fn(w):
            return log_loss(y_train[tr_i], expit(oof_logits[tr_i] @ w))
        res = minimize(
            loss_fn,
            x0=np.ones(len(model_names)) / len(model_names),
            bounds=[(0, 1)] * len(model_names),
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            method="SLSQP",
        )
        blend_weights.append(res.x)
        nested_oof_blend[va_i] = expit(oof_logits[va_i] @ res.x)
    avg_w = np.mean(blend_weights, axis=0)
    test_blend = expit(test_logits @ avg_w)
    print("Convex Logit Blend avg weights:", {m: round(float(w), 4) for m, w in zip(model_names, avg_w)})
    summary.append(report_model("Ensemble_ConvexLogitBlend", y_train, nested_oof_blend, y_test, test_blend))

    # 2) Nested-CV Regularized Logistic Regression Meta-Stacker on logits
    nested_oof_stack = np.zeros(len(y_train))
    test_stack = np.zeros(len(y_test))
    for tr_i, va_i in folds:
        meta = LogisticRegression(C=0.1, solver="lbfgs", random_state=42)
        meta.fit(oof_logits[tr_i], y_train[tr_i])
        nested_oof_stack[va_i] = meta.predict_proba(oof_logits[va_i])[:, 1]
        test_stack += meta.predict_proba(test_logits)[:, 1] / 5.0
    summary.append(report_model("Ensemble_MetaStackLR", y_train, nested_oof_stack, y_test, test_stack))

    # ==========================================================
    # TRANSPARENCY CHECK: NON-EXPIRED / NON-HOSPICE TEST SUBSET
    # ==========================================================
    print("\n" + "=" * 75)
    print("TRANSPARENCY CHECK: NON-EXPIRED / NON-HOSPICE TEST SUBSET")
    print(f"({non_expired_test_mask.sum()} / {len(y_test)} rows; dropped {(~non_expired_test_mask).sum()} expired/hospice rows)")
    print("=" * 75)
    y_te_ne = y_test[non_expired_test_mask]
    th_blend_acc, _, _ = pick_oof_thresholds(y_train, nested_oof_blend)
    for lbl, p_te in [
        ("OldPipe_XGB_SMOTE", p_old_sm),
        ("OldPipe_XGB_NO_SMOTE", test_old_nosmote),
        ("NewFE_LightGBM", test_dict["LightGBM"]),
        ("NewFE_CatBoost", test_dict["CatBoost"]),
        ("NewFE_XGBoost", test_dict["XGBoost"]),
        ("Ensemble_ConvexLogitBlend", test_blend),
    ]:
        auc_ne = roc_auc_score(y_te_ne, p_te[non_expired_test_mask])
        acc_ne = accuracy_score(y_te_ne, p_te[non_expired_test_mask] >= 0.50)
        print(f"  {lbl:28s}: AUC={auc_ne:.4f} | Acc@0.50={acc_ne:.4f}")

    # ==========================================================
    # TOP 20 FEATURE IMPORTANCES (LightGBM Average Gain)
    # ==========================================================
    print("\n" + "=" * 75)
    print("TOP 20 FEATURES BY LIGHTGBM AVG GAIN")
    print("=" * 75)
    order = np.argsort(lgb_importances)[::-1][:20]
    for rank, idx in enumerate(order, 1):
        print(f"  {rank:2d}. {feat_names_lgb[idx]:30s} gain={lgb_importances[idx]:.1f}")

    # Correlation check across base models
    print("\nBASE MODEL OOF CORRELATION MATRIX:")
    print(pd.DataFrame(oof_mat, columns=model_names).corr().round(4).to_string())

    # Final comparison table
    print("\n" + "=" * 75)
    print("FINAL SUMMARY TABLE (SORTED BY TEST AUC)")
    print("=" * 75)
    sdf = pd.DataFrame(summary).sort_values("test_auc", ascending=False)
    print(sdf[["name", "oof_auc", "test_auc", "test_ll", "acc_050", "acc_oof", "f1w_oof"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nTOTAL RUNTIME: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
