import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import json

BASE = os.path.dirname(__file__)

MODEL_LOG = os.path.join(BASE, "model_logistic.joblib")
MODEL_RF  = os.path.join(BASE, "model_rf.joblib")
MODEL_VOT = os.path.join(BASE, "model_voting.joblib")
SCALER    = os.path.join(BASE, "scaler.joblib")
DEFAULTS  = os.path.join(BASE, "defaults.pkl")
SUMMARY   = os.path.join(BASE, "summary.json")

def load_object(path):
    if os.path.exists(path):
        return joblib.load(path)
    return None

model_log = load_object(MODEL_LOG)
model_rf  = load_object(MODEL_RF)
model_vot = load_object(MODEL_VOT)
scaler    = load_object(SCALER)

try:
    defaults = load_object(DEFAULTS)
except:
    defaults = {"hemo": 0.0, "sg": 0.0}

features = ["hemo", "sg"]

feature_map = {
    "hemo": "Kadar Hemoglobin",
    "sg": "Konsentrasi Urin (SG)"
}

st.set_page_config(page_title="Prediksi Penyakit Ginjal (CKD)", layout="wide")

st.title("🩺 Prediksi Chronic Kidney Disease (CKD)")
st.write("""
Aplikasi ini memprediksi apakah pasien memiliki penyakit ginjal kronis *berdasarkan 2 indikator medis utama*:
- *Kadar Hemoglobin*
- *Konsentrasi Urin (Specific Gravity / SG)*

Menggunakan kombinasi 3 model:
*Logistic Regression, **Random Forest, dan **Voting Ensemble*.
""")

st.sidebar.header("⚙ Pilih Model")
mode = st.sidebar.selectbox(
    "Model yang digunakan:",
    ["Logistic Regression", "Random Forest", "Voting Ensemble"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Akurasi Model")

try:
    with open(SUMMARY, "r") as f:
        summary = json.load(f)

    st.sidebar.info(f"Logistic Regression : {summary['accuracy']['logistic']:.4f}")
    st.sidebar.info(f"Random Forest       : {summary['accuracy']['rf']:.4f}")
    st.sidebar.success(f"Voting Ensemble     : {summary['accuracy']['voting']:.4f}")

except:
    st.sidebar.warning("File summary.json tidak ditemukan.")

st.subheader("📥 Input Nilai Fitur Medis")

with st.form("input_form"):
    c1, c2 = st.columns(2)

    val1 = c1.number_input(
        feature_map["hemo"],
        value=float(defaults.get("hemo", 0.0)),
        format="%.2f"
    )

    val2 = c2.number_input(
        feature_map["sg"],
        value=float(defaults.get("sg", 0.0)),
        format="%.3f"
    )

    submit = st.form_submit_button("🔮 Prediksi CKD")

if submit:
    X = pd.DataFrame([[val1, val2]], columns=features)

    try:
        X_scaled = scaler.transform(X)
    except Exception as e:
        st.error(f"Error saat scaling: {e}")
        X_scaled = X.values

    pred = None
    if mode == "Logistic Regression":
        pred = model_log.predict(X_scaled)[0]
    elif mode == "Random Forest":
        pred = model_rf.predict(X_scaled)[0]
    else:
        pred = model_vot.predict(X_scaled)[0]

    hasil = "Memiliki CKD" if pred == 1 else "Tidak CKD"

    st.success(f"🔍 *Hasil Prediksi:* {hasil}")
    st.write("Label numerik:", pred)

st.markdown("---")
st.caption("Aplikasi Prediksi CKD — Dibuat khusus untuk Yang Mulia 👑")