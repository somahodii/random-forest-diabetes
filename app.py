import streamlit as st
import numpy as np
import joblib
import os
import pandas as pd

# ===============================
# KONFIGURASI HALAMAN
# ===============================
st.set_page_config(
    page_title="Prediksi Penyakit Diabetes",
    page_icon="🩺",
    layout="centered"
)

# ===============================
# CSS: TOMBOL BIRU
# ===============================
st.markdown("""
<style>
div.stButton > button {
    background-color: #1f77b4;
    color: white;
    border-radius: 8px;
    height: 3em;
    font-size: 16px;
    font-weight: bold;
}
div.stButton > button:hover {
    background-color: #155a8a;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ===============================
# SESSION STATE
# ===============================
if "predicted" not in st.session_state:
    st.session_state.predicted = False

# ===============================
# HEADER APLIKASI
# ===============================
st.title("🩺 Prediksi Penyakit Diabetes")
st.caption("Aplikasi Prediksi Risiko Diabetes Menggunakan Algoritma Random Forest")

st.image(
    "https://cdn-icons-png.flaticon.com/512/3048/3048122.png",
    width=140
)

st.divider()

# ===============================
# SIDEBAR INFORMASI
# ===============================
st.sidebar.title("ℹ️ Informasi Aplikasi")
st.sidebar.write(
    """
    Aplikasi ini menggunakan algoritma **Random Forest**
    untuk memprediksi risiko penyakit diabetes berdasarkan
    data medis pasien.
    """
)

st.sidebar.info(
    "📊 Dataset:\n"
    "Pima Indians Diabetes Dataset (Kaggle)\n\n"
    "📌 Output:\n"
    "Risiko Diabetes (Ya / Tidak)"
)

# ===============================
# MEMUAT MODEL
# ===============================
MODEL_PATH = "diabetes_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model tidak ditemukan. Pastikan file diabetes_model.pkl tersedia.")
    st.stop()

loaded = joblib.load(MODEL_PATH)

if isinstance(loaded, dict):
    model = loaded.get("model")
    accuracy = loaded.get("accuracy")
else:
    model = loaded
    accuracy = None

# ===============================
# INFORMASI NILAI NORMAL
# ===============================
def get_normal_ranges():
    return {
        "Jumlah Kehamilan": "0 – 3 kali (umum)",
        "Glukosa": "< 140 mg/dL (normal), ≥ 140 mg/dL (tinggi)",
        "Tekanan Darah": "< 90 mmHg (normal)",
        "Ketebalan Kulit": "10 – 50 mm (umum)",
        "Insulin": "16 – 166 µU/mL (normal)",
        "BMI": "18.5 – 24.9 (normal), 25–29.9 (berlebih), ≥ 30 (obesitas)",
        "Riwayat Diabetes Keluarga": "< 0.8 (rendah)",
        "Usia": "< 45 tahun (risiko rendah)"
    }

# ===============================
# FUNGSI PENJELASAN HASIL
# ===============================
def generate_explanation(glucose, bmi, age, bp):
    alasan = []

    if glucose >= 140:
        alasan.append("Kadar glukosa darah berada di atas batas normal sehingga meningkatkan risiko diabetes")
    else:
        alasan.append("Kadar glukosa darah masih berada dalam batas normal")

    if bmi >= 30:
        alasan.append("Nilai BMI menunjukkan obesitas yang berhubungan dengan resistensi insulin")
    elif bmi >= 25:
        alasan.append("Nilai BMI termasuk kelebihan berat badan yang dapat meningkatkan risiko diabetes")
    else:
        alasan.append("Nilai BMI berada pada rentang normal")

    if age >= 45:
        alasan.append("Usia termasuk kelompok dengan risiko diabetes lebih tinggi berdasarkan data historis")

    if bp >= 90:
        alasan.append("Tekanan darah cenderung tinggi dan sering berkaitan dengan gangguan metabolik")

    return alasan

# ===============================
# INPUT DATA PASIEN
# ===============================
st.subheader("📖 Input Data Pasien")

col1, col2 = st.columns(2)

with col1:
    preg = st.number_input("Jumlah Kehamilan", 0, 20, 0)
    glucose = st.number_input("Glukosa (mg/dL)", 0, 200, 0)
    bp = st.number_input("Tekanan Darah (mmHg)", 0, 150, 0)
    skin = st.number_input("Ketebalan Kulit (mm)", 0, 100, 0)

with col2:
    insulin = st.number_input("Insulin (µU/mL)", 0, 900, 0)
    bmi = st.number_input("Indeks Massa Tubuh (BMI)", 0.0, 70.0, 0.0)
    dpf = st.number_input("Faktor Riwayat Diabetes Keluarga", 0.0, 3.0, 0.0)
    age = st.number_input("Usia (tahun)", 0, 120, 0)

feature_names = [
    "Jumlah Kehamilan", "Glukosa", "Tekanan Darah",
    "Ketebalan Kulit", "Insulin", "BMI",
    "Riwayat Diabetes Keluarga", "Usia"
]

input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])

# ===============================
# INFORMASI NILAI NORMAL
# ===============================
with st.expander("📘 Informasi Nilai Normal & Batas Risiko"):
    for k, v in get_normal_ranges().items():
        st.write(f"**{k}** : {v}")

# ===============================
# VISUALISASI INPUT
# ===============================
with st.expander("📊 Visualisasi Nilai Input Pasien"):
    df_input = pd.DataFrame(input_data, columns=feature_names)
    st.bar_chart(df_input.T)

# ===============================
# PROSES PREDIKSI (TOMBOL HILANG SETELAH KLIK)
# ===============================
st.divider()

if not st.session_state.predicted:
    if st.button("🔍 Lakukan Prediksi"):
        st.session_state.predicted = True
        st.rerun()

# ===============================
# HASIL PREDIKSI
# ===============================
if st.session_state.predicted:
    hasil = model.predict(input_data)
    probabilitas = model.predict_proba(input_data)
    alasan = generate_explanation(glucose, bmi, age, bp)

    colA, colB = st.columns(2)

    with colA:
        if hasil[0] == 1:
            st.error("⚠️ **Pasien Berisiko Mengalami Diabetes**")
        else:
            st.success("✅ **Pasien Tidak Berisiko Diabetes**")

    with colB:
        st.metric(
            "Probabilitas Diabetes",
            f"{probabilitas[0][1]*100:.2f}%"
        )

    st.subheader("🧠 Penjelasan Hasil Prediksi")
    for a in alasan:
        st.write(f"- {a}")

    st.caption(
        "⚠️ Hasil ini bukan diagnosis medis. "
        "Jika hasil menunjukkan risiko diabetes, "
        "**disarankan untuk memeriksakan diri ke dokter atau tenaga medis profesional**."
    )

    st.subheader("📈 Grafik Probabilitas Prediksi")
    prob_df = pd.DataFrame({
        "Kategori": ["Tidak Diabetes", "Diabetes"],
        "Probabilitas": probabilitas[0]
    })
    st.bar_chart(prob_df.set_index("Kategori"))

    st.subheader("📊 Kinerja Model")
    if accuracy is not None:
        st.info(f"🎯 Akurasi Model: {accuracy*100:.2f}%")

# ===============================
# FEATURE IMPORTANCE
# ===============================
st.divider()
st.subheader("⭐ Tingkat Pengaruh Setiap Fitur")

importance_df = pd.DataFrame({
    "Fitur": feature_names,
    "Tingkat Pengaruh": model.feature_importances_
}).sort_values(by="Tingkat Pengaruh", ascending=False)

st.bar_chart(importance_df.set_index("Fitur"))

# ===============================
# FOOTER
# ===============================
st.caption("© 2025 | Aplikasi Prediksi Diabetes – Random Forest")
