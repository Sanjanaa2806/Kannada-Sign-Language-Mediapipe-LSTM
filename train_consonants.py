"""
train_consonants.py  -  LSTM Consonant Model (34 classes)
Optimizer  : RMSprop
Activation : LeakyReLU
Loss       : CategoricalCrossentropy with label smoothing 0.1
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, top_k_accuracy_score,
)

from config import (
    NUM_CONSONANT_CLASSES, CONSONANT_LABELS,
    CONSONANT_FRAME_FEATURES, SEQUENCE_LENGTH,
    CONSONANT_MODEL_PATH, CONSONANT_LABELS_PATH,
    CONSONANT_HISTORY_PLOT, CONSONANT_CONFUSION_PLOT,
    MODEL_DIR, BATCH_SIZE, EPOCHS, LEARNING_RATE,
    TEST_SIZE, VAL_SIZE, RANDOM_SEED,
    CONSONANT_INDEX_TO_LABEL,
)
from dataset import build_consonant_dataset
from utils import save_label_map, log


def build_consonant_lstm():
    inp = layers.Input(shape=(SEQUENCE_LENGTH, CONSONANT_FRAME_FEATURES),
                       name="consonant_input")
    x = layers.Masking(mask_value=0.0)(inp)

    # BiLSTM layers
    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True,
                    kernel_regularizer=regularizers.l2(1e-5)),
        name="bilstm_1"
    )(x)
    x = layers.Dropout(0.35)(x)

    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=False,
                    kernel_regularizer=regularizers.l2(1e-5)),
        name="bilstm_2"
    )(x)
    x = layers.Dropout(0.30)(x)

    # Dense with LeakyReLU
    x = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-5))(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)

    x = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-5))(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.30)(x)

    x = layers.Dense(64, kernel_regularizer=regularizers.l2(1e-5))(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.Dropout(0.20)(x)

    out = layers.Dense(NUM_CONSONANT_CLASSES, activation="softmax",
                       name="consonant_output")(x)

    model = models.Model(inp, out, name="ConsonantLSTM")
    model.compile(
        optimizer=tf.keras.optimizers.RMSprop(
            learning_rate=LEARNING_RATE, rho=0.9, clipnorm=1.0
        ),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    return model


def train():
    print("\n" + "="*60)
    print("  Consonant LSTM  |  RMSprop + LeakyReLU + Label Smoothing")
    print("="*60 + "\n")

    os.makedirs(MODEL_DIR, exist_ok=True)

    log("CONSONANTS", "Loading consonant sequences ...")
    X, y = build_consonant_dataset()

    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )
    val_frac = VAL_SIZE / (1.0 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_frac,
        stratify=y_tv, random_state=RANDOM_SEED
    )
    log("CONSONANTS", f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

    # One-hot encode
    lb = LabelBinarizer()
    lb.fit(np.arange(NUM_CONSONANT_CLASSES))
    y_train_oh = lb.transform(y_train)
    y_val_oh   = lb.transform(y_val)

    # Class weights
    present_classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=present_classes, y=y_train)
    class_weights = {i: 1.0 for i in range(NUM_CONSONANT_CLASSES)}
    for cls, w in zip(present_classes, weights):
        class_weights[cls] = w

    model = build_consonant_lstm()
    model.summary()

    cbs = [
        callbacks.ModelCheckpoint(
            CONSONANT_MODEL_PATH, monitor="val_accuracy",
            save_best_only=True, verbose=1
        ),
        callbacks.EarlyStopping(
            monitor="val_loss", patience=20,
            restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.4,
            patience=8, min_lr=1e-7, verbose=1
        ),
    ]

    log("CONSONANTS", f"Training for up to {EPOCHS} epochs ...")
    history = model.fit(
        X_train, y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cbs,
        class_weight=class_weights,
        verbose=1,
    )

    save_label_map(CONSONANT_INDEX_TO_LABEL, CONSONANT_LABELS_PATH)
    _plot_history(history)
    _evaluate(model, X_test, y_test)

    print("\n" + "="*60)
    log("CONSONANTS", f"Model saved -> '{CONSONANT_MODEL_PATH}'")
    log("CONSONANTS", "Done! Now run: python predict.py")
    print("="*60 + "\n")


def _plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history["accuracy"],     label="Train", lw=2)
    axes[0].plot(history.history["val_accuracy"], label="Val",   lw=2, ls="--")
    axes[0].set_title("Consonant LSTM - Accuracy"); axes[0].legend(); axes[0].grid(alpha=0.4)
    axes[1].plot(history.history["loss"],     label="Train", lw=2)
    axes[1].plot(history.history["val_loss"], label="Val",   lw=2, ls="--")
    axes[1].set_title("Consonant LSTM - Loss"); axes[1].legend(); axes[1].grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(CONSONANT_HISTORY_PLOT, dpi=150, bbox_inches="tight")
    plt.close()
    log("CONSONANTS", f"History plot -> '{CONSONANT_HISTORY_PLOT}'")


def _evaluate(model, X_test, y_test):
    y_proba = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    y_pred  = np.argmax(y_proba, axis=1)
    top1    = accuracy_score(y_test, y_pred)
    present = np.unique(y_test)
    y_test_remap  = np.searchsorted(present, y_test)
    y_proba_slice = y_proba[:, present]
    top5 = top_k_accuracy_score(y_test_remap, y_proba_slice,
                                k=min(5, len(present)))
    print("\n" + "="*50)
    print(f"  Consonant Top-1: {top1 * 100:.2f}%")
    print(f"  Consonant Top-5: {top5 * 100:.2f}%")
    print("="*50 + "\n")
    present_names = [CONSONANT_LABELS[i] for i in present]
    print(classification_report(y_test, y_pred,
                                 labels=list(present),
                                 target_names=present_names, zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=list(present))
    plt.figure(figsize=(16, 14))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=present_names, yticklabels=present_names)
    plt.title("Consonant LSTM - Confusion Matrix")
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(CONSONANT_CONFUSION_PLOT, dpi=150, bbox_inches="tight")
    plt.close()
    log("CONSONANTS", f"Confusion matrix -> '{CONSONANT_CONFUSION_PLOT}'")


if __name__ == "__main__":
    train()
