from pathlib import Path
import pickle

from tensorflow.keras.models import model_from_json


def save_model_json_weights(model, json_path: str, weights_path: str):
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(model.to_json(), encoding="utf-8")
    model.save_weights(weights_path)


def load_model_json_weights(json_path: str, weights_path: str):
    model_json = Path(json_path).read_text(encoding="utf-8")
    model = model_from_json(model_json)
    model.load_weights(weights_path)
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


def save_preprocess_assets(tokenizer, label_encoder, max_len: int, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(
            {
                "tokenizer": tokenizer,
                "label_encoder": label_encoder,
                "max_len": max_len,
            },
            f,
        )


def load_preprocess_assets(path: str):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["tokenizer"], data["label_encoder"], data["max_len"]
