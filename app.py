import nltk
import numpy as np
import pandas as pd
import streamlit as st
from time import perf_counter
from sklearn.metrics import classification_report

from config import (
    MAX_WORDS,
    MAX_LEN,
    DEFAULT_JSON_PATH,
    DEFAULT_WEIGHTS_PATH,
    DEFAULT_PREPROCESS_PATH,
)
from io_utils import (
    save_model_json_weights,
    load_model_json_weights,
    save_preprocess_assets,
    load_preprocess_assets,
)
from model import build_cnn_model
from preprocessing import prepare_dataframe, fit_text_pipeline, clean_text, transform_texts
from training import split_data, train_model


nltk.download("stopwords")

st.set_page_config(page_title="Sentiment DL UI", layout="wide")
st.title("Sentiment Deep Learning UI")

for key in ["model", "tokenizer", "le", "max_len", "history"]:
    if key not in st.session_state:
        st.session_state[key] = None

st.subheader("1) Upload dataset")
uploaded = st.file_uploader("Upload CSV", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.write(df.head())

    epochs = st.slider("Epoch", 1, 30, 10)
    batch_size = st.selectbox("Batch size", [16, 32, 64], index=1)

    if st.button("Train model"):
        data = prepare_dataframe(df)
        X, y, tokenizer, le = fit_text_pipeline(
            data["clean_text"], data["sentiment"], num_words=MAX_WORDS, max_len=MAX_LEN
        )
        X_train, X_test, y_train, y_test = split_data(X, y)

        model = build_cnn_model(vocab_size=MAX_WORDS, max_len=MAX_LEN, num_classes=3)
        t0 = perf_counter()
        history, loss, acc = train_model(
            model, X_train, y_train, X_test, y_test, epochs=epochs, batch_size=batch_size
        )
        train_seconds = perf_counter() - t0

        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

        st.session_state.model = model
        st.session_state.tokenizer = tokenizer
        st.session_state.le = le
        st.session_state.max_len = MAX_LEN
        st.session_state.history = history.history

        st.success("Training selesai")
        st.info(f"Durasi training: {train_seconds:.1f} detik")
        st.write(f"Loss: {loss:.4f}")
        st.write(f"Accuracy: {acc:.4f}")
        st.text(classification_report(y_test, y_pred, target_names=le.classes_))

        hist = pd.DataFrame(history.history)
        if "accuracy" in hist.columns and "val_accuracy" in hist.columns:
            st.line_chart(hist[["accuracy", "val_accuracy"]])
        if "loss" in hist.columns and "val_loss" in hist.columns:
            st.line_chart(hist[["loss", "val_loss"]])

st.subheader("2) Save model")
json_path = st.text_input("Model JSON path", DEFAULT_JSON_PATH)
weights_path = st.text_input("Weights path", DEFAULT_WEIGHTS_PATH)
assets_path = st.text_input("Preprocess assets path", DEFAULT_PREPROCESS_PATH)

if st.button("Save"):
    if st.session_state.model is None:
        st.warning("Belum ada model yang bisa disimpan.")
    else:
        save_model_json_weights(st.session_state.model, json_path, weights_path)
        save_preprocess_assets(
            st.session_state.tokenizer,
            st.session_state.le,
            st.session_state.max_len,
            assets_path,
        )
        st.success("Model + assets tersimpan.")

st.subheader("3) Load model")
if st.button("Load"):
    st.session_state.model = load_model_json_weights(json_path, weights_path)
    st.session_state.tokenizer, st.session_state.le, st.session_state.max_len = load_preprocess_assets(
        assets_path
    )
    st.success("Model berhasil di-load.")

st.subheader("4) Prediksi")
text_input = st.text_area("Masukkan teks")
if st.button("Predict"):
    if st.session_state.model is None:
        st.error("Load atau train model terlebih dulu.")
    else:
        cleaned = clean_text(text_input)
        X_infer = transform_texts([cleaned], st.session_state.tokenizer, st.session_state.max_len)
        pred = st.session_state.model.predict(X_infer, verbose=0)
        idx = int(np.argmax(pred, axis=1)[0])
        label = st.session_state.le.inverse_transform([idx])[0]
        st.write(f"Prediksi sentimen: {label}")
