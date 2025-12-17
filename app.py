import streamlit as st
import numpy as np
import joblib
import os
import pandas as pd

# CONFIG
st.set_page_config(
    page_title="Prediksi Diabetes",
    page_icon="🩺",
    layout="centered"
)

# HEADER
st.title("🩺 Prediksi Penyakit Diabetes")
st.caption("Aplikasi Machine Learning berbasis Random Forest")

st.image(
    "https://cdn-icons-png.flaticon.com/512/3048/3048122.png",
    width=140
)

st.divider()

# SIDEBAR
st.sidebar.title("ℹ️ Tentang Aplikasi")
st.sidebar.write(
    """
    Aplikasi ini menggunakan algoritma **Random Forest**
    untuk memprediksi risiko penyakit diabetes berdasarkan
    data medis pasien.
    """
)
st.sidebar.info("Dataset: Pima Indians Diabetes (Kaggle)") # https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database?resource=download

# LOAD MODEL
MODEL_PATH = "diabetes_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Model tidak ditemukan!")
    st.stop()

model = joblib.load(MODEL_PATH)

# INPUT USER
st.subheader("🧾 Input Data Pasien")

col1, col2 = st.columns(2)

with col1:
    preg = st.number_input("Jumlah Kehamilan", 0, 20, 0)
    glucose = st.number_input("Glukosa", 0, 200, 0)
    bp = st.number_input("Tekanan Darah", 0, 150, 0)
    skin = st.number_input("Ketebalan Kulit", 0, 100, 0)

with col2:
    insulin = st.number_input("Insulin", 0, 900, 0)
    bmi = st.number_input("BMI", 0.0, 70.0, 0.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.0)
    age = st.number_input("Usia", 0, 120, 0)

feature_names = [
    "Pregnancies", "Glucose", "BloodPressure",
    "SkinThickness", "Insulin", "BMI",
    "DPF", "Age"
]

input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])

# VISUAL INPUT
with st.expander("📊 Lihat Visualisasi Data Pasien"):
    df_input = pd.DataFrame(input_data, columns=feature_names)
    st.bar_chart(df_input.T)

# PREDIKSI
st.divider()

if st.button("🔍 Prediksi"):
    hasil = model.predict(input_data)
    prob = model.predict_proba(input_data)

    colA, colB = st.columns(2)

    with colA:
        if hasil[0] == 1:
            st.error("⚠️ Pasien Berisiko Diabetes")
        else:
            st.success("✅ Pasien Tidak Berisiko Diabetes")

    with colB:
        st.metric(
            label="Probabilitas Diabetes",
            value=f"{prob[0][1]*100:.2f}%"
        )

        # GRAFIK PROBABILITAS
        st.subheader("📈 Probabilitas Prediksi")

    prob_df = pd.DataFrame({
        "Kelas": ["Tidak Diabetes", "Diabetes"],
        "Probabilitas": prob[0]
    })

    st.bar_chart(prob_df.set_index("Kelas"))

# FEATURE IMPORTANCE
st.divider()
st.subheader("⭐ Feature Importance (Random Forest)")

importance = model.feature_importances_
importance_df = pd.DataFrame({
    "Fitur": feature_names,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

st.bar_chart(importance_df.set_index("Fitur"))

# FOOTER
st.caption("© 2025 | Machine Learning Deployment - Streamlit")
