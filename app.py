"""Aplikasi web prediksi risiko stroke (Flask + model scikit-learn).

Jalankan:  python app.py   lalu buka http://127.0.0.1:5000
Model dimuat dari model/model_stroke.pkl (hasil unduhan dari Google Colab).
"""
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "model", "model_stroke.pkl"))
THRESHOLD = 0.5  # batas keputusan: probabilitas >= 0.5 dianggap risiko tinggi

app = Flask(__name__)

# Model dimuat sekali saat aplikasi dijalankan
try:
    model = joblib.load(MODEL_PATH)
    MODEL_ERROR = None
except Exception as e:  # file tidak ada / versi scikit-learn tidak cocok
    model, MODEL_ERROR = None, str(e)

FITUR_NUMERIK = {"age": (0, 120), "avg_glucose_level": (40, 400), "bmi": (10, 100)}
FITUR_KATEGORI = {
    "gender": ["Male", "Female"],
    "ever_married": ["Yes", "No"],
    "work_type": ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
    "Residence_type": ["Urban", "Rural"],
    "smoking_status": ["never smoked", "formerly smoked", "smokes", "Unknown"],
}
FITUR_BINER = ["hypertension", "heart_disease"]


def validasi(d):
    """Mengembalikan (data_bersih, pesan_error)."""
    row = {}
    for k, (lo, hi) in FITUR_NUMERIK.items():
        v = d.get(k)
        if v in (None, "") and k == "bmi":   # BMI boleh kosong (diisi median oleh pipeline)
            row[k] = float("nan"); continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None, f"Nilai '{k}' harus berupa angka."
        if not lo <= v <= hi:
            return None, f"Nilai '{k}' harus di antara {lo} dan {hi}."
        row[k] = v
    for k in FITUR_BINER:
        if d.get(k) not in (0, 1, "0", "1"):
            return None, f"Nilai '{k}' harus 0 atau 1."
        row[k] = int(d[k])
    for k, opsi in FITUR_KATEGORI.items():
        if d.get(k) not in opsi:
            return None, f"Nilai '{k}' tidak valid."
        row[k] = d[k]
    return row, None


@app.get("/")
def index():
    return render_template("index.html", model_ok=model is not None)


@app.get("/health")
def health():
    return jsonify({"model_dimuat": model is not None, "error": MODEL_ERROR})


@app.post("/predict")
def predict():
    if model is None:
        return jsonify({"error": f"Model belum dimuat: {MODEL_ERROR}"}), 500
    row, err = validasi(request.get_json(silent=True) or {})
    if err:
        return jsonify({"error": err}), 400
    p = float(model.predict_proba(pd.DataFrame([row]))[0][1])
    return jsonify({"berisiko": p >= THRESHOLD, "probabilitas": round(p * 100, 1)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
