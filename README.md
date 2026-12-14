# Prediksi Risiko Stroke

Aplikasi web sederhana untuk memprediksi risiko stroke dari data kesehatan pasien.
Dibuat untuk Tugas Besar Machine Learning (Part 1-3).

- **Nama:** AFIF ALHAADI QURAAHMAN
- **NPM:** 202343501411
- **Dataset:** [Stroke Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)
- **Model:** Random Forest hasil tuning (GridSearchCV), dilatih di Google Colab
- **Aplikasi:** Flask (backend) + Vue 3 (tampilan)

> Alat bantu skrining untuk tugas kuliah, bukan pengganti diagnosis dokter.

## Struktur proyek

```
stroke-app/
├── app.py                  # server Flask + pemuatan model + endpoint /predict
├── templates/index.html    # tampilan (User Interface) dengan Vue 3
├── model/model_stroke.pkl  # model hasil unduhan dari Google Colab
├── notebooks/              # notebook Google Colab (training model)
├── requirements.txt
└── README.md
```

## Cara menjalankan

```bash
# 1. (opsional) buat virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. install library
pip install -r requirements.txt

# 3. jalankan aplikasi
python app.py
```

Buka **http://127.0.0.1:5000** di browser, isi form, lalu klik **Prediksi**.

## Mengganti model dengan hasil Colab sendiri

1. Jalankan notebook di `notebooks/` pada Google Colab sampai sel terakhir.
2. File `model_stroke.pkl` otomatis terunduh. Salin ke folder `model/` (timpa file lama).
3. Jalankan ulang `python app.py`.

Catatan: model scikit-learn sebaiknya dimuat dengan versi scikit-learn yang sama dengan saat training.
Jika muncul pesan "Model belum dimuat", cek versi dengan `pip show scikit-learn` atau gunakan model dari Colab sendiri.
Cek status model di **http://127.0.0.1:5000/health**.

## Endpoint API

`POST /predict` dengan body JSON:

```json
{"gender": "Male", "age": 65, "hypertension": 1, "heart_disease": 0, "ever_married": "Yes",
 "work_type": "Private", "Residence_type": "Urban", "avg_glucose_level": 130,
 "bmi": 28, "smoking_status": "formerly smoked"}
```

Respons: `{"berisiko": true, "probabilitas": 83.7}`
