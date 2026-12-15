# Sebastian Ramirez

# import libraries
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve
from data import (
    features,
    features_labels,
    generate_wesad_cohort,
    clean_and_normalize,
    run_hypothesis_tests,
    evaluate_loso_models,
)

# create layout and page
st.set_page_config(
    page_title="WESAD Autonomic Stress Detector by Sebastian Ramirez",
    page_icon="🫀",
    layout="wide",
)

st.title("🫀 Wearable Stress & Autonomic Recovery Detector")
st.caption("Sebastian Ramirez")

# create sidebar
with st.sidebar:
    st.header("Data Selection")
    data_mode = st.radio(
        "Dataset Source",
        ["WESAD Dataset", "Upload CSV"],
        help="Select the source of the dataset. You can either use the WESAD dataset or upload your own CSV file."
    )
    uploaded_file = None
    if data_mode == "Upload CSV":
        uploaded_file = st.file_uploader("Upload physiological data", type=["csv"])
    use_subject_norm = st.toggle(
        "Subject z score normalization",
        value=True,
        help="Standardize each biomarker within each subject to remove baseline differences between subjects.",
    )

# create main content
st.divider()
st.markdown(
    "**How to Use This App:**\n"
    "1. **Data & Cleaning:** Compare unfiltered vs filtered data**\n"
    "2. **LOSO Model Diagnostics:** Evaluate model performance with and without subject normalization.\n"
    "3. **Interactive Stress Profiler:** Simulate autonomic biomarkers to evaluate real-time stress probability."
)

# load raw dataset
if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)
else:
    raw_df = generate_wesad_cohort(n_subjects=15, windows_per_state=24, seed=42)

# run data cleaning and normalization
clean_df, audit = clean_and_normalize(raw_df)
stats_df = run_hypothesis_tests(clean_df)
model_results = evaluate_loso_models(clean_df, use_normalized=use_subject_norm)

# display metrics
k1, k2, k3, k4 = st.columns(4)
k1.metric("Subjects Analyzed", f"{audit['subjects']}")
k2.metric("Clean 60s Windows", f"{audit['clean_rows']}", f"-{audit['removed_artifacts']} motion artifacts removed")
k3.metric("Best LOSO ROC-AUC", f"{model_results['Random Forest']['roc_auc']:.3f}", "Random Forest")
k4.metric("Best LOSO Accuracy", f"{model_results['Random Forest']['accuracy'] * 100:.1f}%", "Leakage-Free CV")

# create tabs for each section 
tab1, tab2, tab3 = st.tabs([
    "📊 1. Data Cleaning & Biomarker EDA",
    "🧠 2. LOSO Model Validation",
    "🎛️ 3. Interactive Autonomic Stress Profiler",

])
# tab 1
with tab1:
    st.subheader("Artifact Rejection & Subject Normalization")
    st.write(
        "Wearable sensors suffer from motion-induced R-peak double counting and baseline drift across individuals. "
        "Windows violating physiological plausibility bounds (`HR 40–165 BPM`, `RMSSD 5–140 ms`) are rejected prior to modeling."
    )

    c1, c2 = st.columns([1.2, 1])
    with c1:
        selected_feat = st.selectbox(
            "Select Physiological Biomarker to Inspect",
            options=features,
            format_func=lambda k: features_labels[k],
        )
        view_scale = st.radio(
            "Distribution Scale",
            ["Raw Physiological Units", "Subject Normalized Z Score"],
            horizontal=True,
        )
        plot_col = f"{selected_feat}_z" if view_scale == "Subject Normalized Z Score" else selected_feat

        fig_box = px.box(
            clean_df,
            x="condition",
            y=plot_col,
            color="condition",
            points="outliers",
            title=f"{features_labels[selected_feat]} Across Experimental States",
            labels={"condition": "Protocol State", plot_col: view_scale},
            color_discrete_map={
                "Baseline": "#2b8cbe",
                "Stress": "#e34a33",
                "Recovery": "#31a354",
            },
        )
        fig_box.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig_box, use_container_width=True)

    with c2:
        st.markdown("**Non-Parametric Hypothesis - Stress vs. Non-Stress**")
        st.dataframe(stats_df, use_container_width=True, hide_index=True, height=340)
        st.caption("Mann-Whitney U test evaluates median shifts across clean windows (α = 0.05).")

# tab 2
with tab2:
    st.subheader("Leave-One-Subject-Out (LOSO) Cross-Validation")
    st.write(
        "Standard random k-fold splits leak subject physiology across train and test sets. "
        "Every model here is evaluated by holding out all windows of one unseen subject per fold. "
        "Toggle **Subject-Wise Z-Score Normalization** in the sidebar to observe the generalization gain."
    )
    model_choice = st.selectbox("Select Classifier", ["Random Forest", "Logistic Regression"])
    res = model_results[model_choice]
    m1, m2, m3 = st.columns(3)
    m1.metric("LOSO Accuracy", f"{res['accuracy'] * 100:.2f}%")
    m2.metric("LOSO F1-Score", f"{res['f1']:.3f}")
    m3.metric("LOSO ROC-AUC", f"{res['roc_auc']:.3f}")
    col_roc, col_cm, col_imp = st.columns(3)

# ROC curve
    with col_roc:
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_prob"])
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC = {res['roc_auc']:.3f}", line=dict(color="#e34a33", width=3)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash", color="gray")))
        fig_roc.update_layout(title="LOSO ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=360)
        st.plotly_chart(fig_roc, use_container_width=True)

# Confusion matrix
    with col_cm:
        cm = res["cm"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Predicted Rest", "Predicted Stress"],
            y=["Actual Rest", "Actual Stress"],
            color_continuous_scale="Blues",
            title="Confusion Matrix",
        )
        fig_cm.update_layout(coloraxis_showscale=False, height=360)
        st.plotly_chart(fig_cm, use_container_width=True)

# Feature importance
    with col_imp:
        clf = res["model"]
        importances = clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.abs(clf.coef_[0])
        imp_df = pd.DataFrame({
            "Biomarker": [features_labels[f] for f in features],
            "Importance": importances,
        }).sort_values("Importance", ascending=True)

        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Biomarker",
            orientation="h",
            title="Learned Physiological Drivers",
            color_discrete_sequence=["#2b8cbe"],
        )
        fig_imp.update_layout(height=360)
        st.plotly_chart(fig_imp, use_container_width=True)

# tab 3
with tab3:
    st.subheader("Real-Time Physiological Stress State Simulator")
    st.write(
        "Adjust simulated wearable inputs below. The profiler standardizes inputs against cohort resting baselines "
        "and computes acute sympathetic arousal probability using the trained classifier."
    )
    s_col1, s_col2 = st.columns([1.1, 1])

# create sliders for each biomarker
    with s_col1:
        in_hr = st.slider("Heart Rate (BPM)", 50.0, 140.0, 88.0, 0.5)
        in_rmssd = st.slider("HRV RMSSD (ms) /Vagally Mediated", 8.0, 90.0, 26.0, 0.5)
        in_sdnn = st.slider("HRV SDNN (ms) / Overall Variability", 12.0, 110.0, 38.0, 0.5)
        in_lfhf = st.slider("LF/HF Spectral Power Ratio", 0.3, 6.0, 3.2, 0.1)
        in_eda = st.slider("Tonic Electrodermal Activity (µS)", 0.5, 12.0, 5.4, 0.1)
        in_scr = st.slider("Phasic Skin Conductance Responses ( per min)", 0, 15, 7, 1)
        in_resp = st.slider("Respiration Rate (breaths/min)", 9.0, 28.0, 18.5, 0.5)
        in_temp = st.slider("Peripheral Skin Temperature (°C)", 30.5, 35.5, 32.8, 0.1)


# create input dictionary for model prediction
    input_dict = {
        "hr_bpm": in_hr,
        "rmssd_ms": in_rmssd,
        "sdnn_ms": in_sdnn,
        "lf_hf_ratio": in_lfhf,
        "eda_tonic_us": in_eda,
        "eda_phasic_peaks": in_scr,
        "resp_rate_bpm": in_resp,
        "skin_temp_c": in_temp,
    }

# standardize slider inputs
x_vec = []
z_contributions = {}
for feat in features:
    mu = clean_df[feat].mean()
    sigma = clean_df[feat].std()
    z_val = (input_dict[feat] - mu) / sigma
    x_vec.append(z_val if use_subject_norm else input_dict[feat])
    z_contributions[features_labels[feat]] = z_val

# compute stress probability and biomarker z score breakdown
active_clf = model_results[model_choice]["model"]
stress_prob = float(active_clf.predict_proba(np.array([x_vec]))[0, 1])
with s_col2:
        state_label = "STRESS" if stress_prob >= 0.5 else "RECOVERED"
        badge_color = "#e34a33" if stress_prob >= 0.5 else "#31a354"

        st.markdown(
            f"""
            <div style="padding:20px; border-radius:10px; border:2px solid {badge_color}; background-color:rgba(0,0,0,0.03);">
                <h3 style="margin:0; color:{badge_color};">{state_label}</h3>
                <h1 style="margin:8px 0;">{stress_prob * 100:.1f}% Stress Probability</h1>
                <p style="margin:0;">Classifier: <b>{model_choice}</b> | Normalization: <b>{'Enabled' if use_subject_norm else 'Disabled'}</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        z_df = pd.DataFrame({
            "Biomarker": list(z_contributions.keys()),
            "Z-Score Deviation": list(z_contributions.values()),
        }).sort_values("Z-Score Deviation")
        
# create bar chart for z-score contributions
        fig_z = px.bar(
            z_df,
            x="Z-Score Deviation",
            y="Biomarker",
            orientation="h",
            title="Biomarker Deviation Profile",
            color="Z-Score Deviation",
            color_continuous_scale="RdBu_r",
            range_color=[-2.5, 2.5],
        )
        fig_z.update_layout(height=360, coloraxis_showscale=False)
        st.plotly_chart(fig_z, use_container_width=True)