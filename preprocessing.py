import re
from typing import Tuple

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from config import MAX_WORDS, MAX_LEN

try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    import nltk

    nltk.download("stopwords", quiet=True)
    try:
        STOP_WORDS = set(stopwords.words("english"))
    except LookupError:
        STOP_WORDS = set()


def label_sentiment(score: float) -> str:
    if score > 0:
        return "positive"
    if score < 0:
        return "negative"
    return "neutral"


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in STOP_WORDS]
    return " ".join(tokens)


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "sentiment" not in out.columns:
        if "polarity" not in out.columns:
            raise ValueError("Dataset butuh kolom 'sentiment' atau 'polarity'.")
        out["sentiment"] = out["polarity"].apply(label_sentiment)

    if "text" not in out.columns:
        raise ValueError("Dataset wajib punya kolom 'text'.")

    out["clean_text"] = out["text"].apply(clean_text)
    return out


def fit_text_pipeline(
    texts: pd.Series,
    labels: pd.Series,
    num_words: int = MAX_WORDS,
    max_len: int = MAX_LEN,
) -> Tuple[np.ndarray, np.ndarray, Tokenizer, LabelEncoder]:
    tokenizer = Tokenizer(num_words=num_words)
    tokenizer.fit_on_texts(texts)

    X = tokenizer.texts_to_sequences(texts)
    X = pad_sequences(X, maxlen=max_len)

    le = LabelEncoder()
    y = le.fit_transform(labels)

    return X, y, tokenizer, le


def transform_texts(texts, tokenizer: Tokenizer, max_len: int = MAX_LEN):
    seq = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seq, maxlen=max_len)
