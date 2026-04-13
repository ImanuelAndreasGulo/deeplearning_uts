# Sentiment DL App (Refactor)

Struktur proyek:

- `app.py` → UI Streamlit (upload, train, save, load, predict)
- `model.py` → arsitektur CNN
- `preprocessing.py` → cleaning text + tokenizer + encoder
- `training.py` → split + training loop
- `io_utils.py` → save/load JSON + weights + assets preprocessing
- `config.py` → konfigurasi global

## Jalankan

1. Install dependency:
   - `pip install -r requirements.txt`
2. Jalankan UI:
   - `streamlit run app.py`

## Catatan

- Model disimpan dalam 2 file utama:
  - arsitektur: `sentiment_model.json`
  - bobot: `sentiment_weights.weights.h5`
- Asset preprocessing disimpan di `preprocess_assets.pkl` agar prediksi konsisten.
