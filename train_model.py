import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ===============================
# LOAD DATASET
# ===============================
# Pastikan diabetes.csv satu folder dengan file ini
data = pd.read_csv("diabetes.csv")

# ===============================
# SPLIT FEATURE & LABEL
# ===============================
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# ===============================
# TRAIN TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# MODEL RANDOM FOREST
# ===============================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ===============================
# EVALUASI
# ===============================
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Akurasi Model: {accuracy*100:.2f}%")

# ===============================
# SIMPAN MODEL + AKURASI
# ===============================
joblib.dump(
    {
        "model": model,
        "accuracy": accuracy
    },
    "diabetes_model.pkl"
)

print("Model berhasil disimpan sebagai diabetes_model.pkl")
