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

)# configure layout and page
st.set_page_config(
    page_title="WESAD Autonomic Stress Detector by Sebastian Ramirez",
    page_icon="🫀",
    layout="wide",
)

st.title("🫀 Wearable Stress & Autonomic Recovery Detector")
st.caption("Sebastian Ramirez")