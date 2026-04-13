from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping

from config import TEST_SIZE, RANDOM_STATE


def split_data(X, y):
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def train_model(model, X_train, y_train, X_test, y_test, epochs=10, batch_size=32):
    callback = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[callback],
        verbose=1,
    )
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    return history, loss, acc
