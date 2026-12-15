# Wearable Stress & Autonomic Recovery Detector
# Sebastian Ramirez

** Watch my presentation here:** https://youtu.be/YkaIxBVIT7E 

# Overview
This streamlit app I create models acute autonomic nervous system stress responses from multimodal wearable sensor features such as ECG heart rate variability, electrodermal activity, respiration, and peripheral skin temperature modeled on the Wearable Stress and Affect Detection (WESAD) protocol. It pairs automated artifact rejection and subject baseline normalization with Leave-One-Subject-Out (LOSO) machine learning validation and an interactive physiological stress profiler. I got the idea for stress from the stress that students and people in general get from school or just in their regular life.

# Data Cleaning & Stats Methods
* **Artifact RejectionL** Filters physiologically implausible data caused by motion artifact or ectopic R-peak double counting
* **Subject Z-Score Normalization:** Standardized each biomarker within each subject
* **Statistical Validation:** Evaluates median shifts between non-stress and stress using two-sided Mann-Whitney U tests
* **Leakage-Free Modeling:** Trains Logistical Regression and Random Forest classifiers using cross-validation