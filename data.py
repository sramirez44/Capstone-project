# Sebastian Ramirez

# import libraries
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score, f1_score

# features and labels
features = [
    "hr_bpm",
    "rmssd_ms",
    "sdnn_ms",
    "lf_hf_ratio",
    "eda_tonic_us",
    "eda_phasic_peaks",
    "resp_rate_bpm",
    "skin_temp_c",
]
features_labels = {
    "hr_bpm": "Heart Rate (BPM)",
    "rmssd_ms": "HRV RMSSD (ms)",
    "sdnn_ms": "HRV SDNN (ms)",
    "lf_hf_ratio": "LF/HF Sympathovagal Ratio",
    "eda_tonic_us": "Tonic EDA (µS)",
    "eda_phasic_peaks": "Phasic SCR Peaks (/min)",
    "resp_rate_bpm": "Respiration Rate (br/min)",
    "skin_temp_c": "Peripheral Skin Temp (°C)",
}

# create dataset
def generate_wesad_cohort(n_subjects: int = 15, windows_per_state: int = 24, seed: int = 42) -> pd.DataFrame:
    """ This code creates a dataset that is similar to the WESAD dataset with subject differences and about 3.5% of artifact"""
    rng = np.random.default_rng(seed)
    records = []
    for subj_idx in range(1, n_subjects + 1):
        subj_id = f"S{subj_idx:02d}"

        # simulate natural intersubject resting baseline differences
        hr_offset = rng.normal(0, 7.5)
        rmssd_offset = rng.normal(0, 11.0)
        eda_offset = rng.uniform(-0.8, 1.8)
        temp_offset = rng.normal(0, 0.5)

        # sample windows across baseline, stress, and recovery states
        for state_name, label, hr_m, rmssd_m, sdnn_m, lfhf_m, eda_m, scr_m, resp_m, temp_m in [
            ("Baseline", 0, 71.0, 46.0, 58.0, 1.35, 2.2, 2.1, 14.5, 33.6),
            ("Stress (TSST)", 1, 91.5, 24.5, 36.0, 3.45, 5.8, 7.4, 19.2, 32.7),
            ("Amusement/Recovery", 0, 74.0, 42.0, 54.0, 1.55, 2.7, 2.8, 15.3, 33.4), 
            ]:
            for w in range(windows_per_state):
                records.append({
                    "subject_id": subj_id,
                    "condition": state_name,
                    "stress_label": label,
                    "hr_bpm": rng.normal(hr_m + hr_offset, 4.5),
                    "rmssd_ms": max(6.0, rng.normal(rmssd_m + rmssd_offset, 5.2)),
                    "sdnn_ms": max(10.0, rng.normal(sdnn_m + rmssd_offset * 1.1, 6.5)),
                    "lf_hf_ratio": max(0.2, rng.normal(lfhf_m, 0.45)),
                    "eda_tonic_us": max(0.2, rng.normal(eda_m + eda_offset, 0.55)),
                    "eda_phasic_peaks": max(0, int(round(rng.normal(scr_m, 1.4)))),
                    "resp_rate_bpm": max(8.0, rng.normal(resp_m, 1.6)),
                    "skin_temp_c": rng.normal(temp_m + temp_offset, 0.22),
                })
    df = pd.DataFrame(records)

    # add artifacts to the dataset
    n_artifacts = int(0.035 * len(df))
    artifact_rows = rng.choice(df.index, size=n_artifacts, replace=False)
    for idx in artifact_rows:
        if rng.random() < 0.5:
            df.loc[idx, "hr_bpm"] = rng.uniform(175, 215)
        else:
            df.loc[idx, "rmssd_ms"] = rng.uniform(165, 240)
    return df

# clean and normalize dataset
def clean_and_normalize(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Removes motion corrupted outliers and computes within subject z scores."""
    initial_count = len(df)
    df_clean = df.dropna(subset=features + ["subject_id", "stress_label"]).copy()

    # remove outliers based on physiological plausibility
    valid_mask = (
        df_clean["hr_bpm"].between(40, 165)
        & df_clean["rmssd_ms"].between(5, 140)
        & df_clean["sdnn_ms"].between(8, 180)
        & df_clean["resp_rate_bpm"].between(6, 35)
        & df_clean["eda_tonic_us"].between(0.05, 25.0)
    )
    df_clean = df_clean[valid_mask].reset_index(drop=True)
    removed_count = initial_count - len(df_clean)

    # standardize each biomarker for each subject to isolate stress reactivity and baseline differences
    for feat in features:
        subj_mean = df_clean.groupby("subject_id")[feat].transform("mean")
        subj_std = df_clean.groupby("subject_id")[feat].transform("std").replace(0, 1.0)
        df_clean[f"{feat}_z"] = (df_clean[feat] - subj_mean) / subj_std

    audit = {
        "initial_rows": initial_count,
        "clean_rows": len(df_clean),
        "removed_artifacts": removed_count,
        "subjects": df_clean["subject_id"].nunique(),
    }
    return df_clean, audit

# run hypothesis tests
def run_hypothesis_tests(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Compares Non-Stress vs. Stress medians using two sided Mann-Whitney U tests."""
    stress_df = df_clean[df_clean["stress_label"] == 1]
    rest_df = df_clean[df_clean["stress_label"] == 0]

    rows = []
    for feat in features:
        u_stat, p_val = stats.mannwhitneyu(stress_df[feat], rest_df[feat], alternative="two-sided")
        rows.append({
            "Biomarker": features_labels[feat],
            "Non-Stress Median": round(rest_df[feat].median(), 2),
            "Stress Median": round(stress_df[feat].median(), 2),
            "Delta (%)": round(((stress_df[feat].median() - rest_df[feat].median()) / rest_df[feat].median()) * 100, 1),
            "Mann-Whitney p-value": f"{p_val:.2e}",
        })
    return pd.DataFrame(rows)

# train and evaluate
def evaluate_loso_models(df_clean: pd.DataFrame, use_normalized: bool = True) -> dict:
    """Trains and evaluates classifiers via Leave-One-Subject-Out (LOSO) CV to prevent data leakage."""
    feature_cols = [f"{f}_z" for f in features] if use_normalized else features
    X = df_clean[feature_cols].values
    y = df_clean["stress_label"].values
    groups = df_clean["subject_id"].values

    logo = LeaveOneGroupOut()
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42),
    }
    results = {}

    for name, clf in models.items():
        y_prob = np.zeros(len(y))
        y_pred = np.zeros(len(y), dtype=int)

        # cross validation
        for train_idx, test_idx in logo.split(X, y, groups):
            clf.fit(X[train_idx], y[train_idx])
            y_prob[test_idx] = clf.predict_proba(X[test_idx])[:, 1]
            y_pred[test_idx] = clf.predict(X[test_idx])

        # fit onto clean data for future inference
        clf.fit(X, y)
        results[name] = {
            "model": clf,
            "accuracy": accuracy_score(y, y_pred),
            "f1": f1_score(y, y_pred),
            "roc_auc": roc_auc_score(y, y_prob),
            "cm": confusion_matrix(y, y_pred),
            "y_true": y,
            "y_prob": y_prob,
            "feature_cols": feature_cols,
        }
    return results