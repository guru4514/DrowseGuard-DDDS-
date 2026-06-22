"""
Train CNN on MRL Eye Dataset or similar.
Dataset structure:
  data/
    train/
      open/   <- alert eye images
      closed/ <- drowsy eye images
    val/
      open/
      closed/
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)
from cnn_model import build_cnn_model

# ── Config ──────────────────────────────────────────────
IMG_SIZE    = (24, 24)
BATCH_SIZE  = 32
EPOCHS      = 50
DATA_DIR    = "data"
MODEL_PATH  = "models/drowsiness_cnn.h5"
ACC_PLOT_PATH = "models/accuracy_curve.png"
CM_PLOT_PATH  = "models/confusion_matrix.png"
# ────────────────────────────────────────────────────────

os.makedirs("models", exist_ok=True)

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "train"),
    target_size=IMG_SIZE,
    color_mode="grayscale",
    class_mode="categorical",
    batch_size=BATCH_SIZE
)
val_gen = val_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "val"),
    target_size=IMG_SIZE,
    color_mode="grayscale",
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    shuffle=False
)

model = build_cnn_model(input_shape=(24, 24, 1), num_classes=2)

callbacks = [
    ModelCheckpoint(MODEL_PATH, monitor="val_accuracy",
                    save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1)
]

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks
)


def plot_accuracy_curve(hist, output_path):
    train_acc = hist.history.get("accuracy", [])
    val_acc = hist.history.get("val_accuracy", [])
    epochs_range = range(1, len(train_acc) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, train_acc, label="Train Accuracy", linewidth=2)
    plt.plot(epochs_range, val_acc, label="Validation Accuracy", linewidth=2)
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()


def compute_and_plot_confusion_matrix(trained_model, generator, output_path):
    generator.reset()
    y_prob = trained_model.predict(generator, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = generator.classes

    cm = np.zeros((2, 2), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    class_map = generator.class_indices
    labels = [None] * len(class_map)
    for name, idx in class_map.items():
        labels[idx] = name

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix (Validation Set)")
    plt.colorbar()

    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels)
    plt.yticks(tick_marks, labels)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    threshold = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=12,
                fontweight="bold"
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()
    return cm
    
plot_accuracy_curve(history, ACC_PLOT_PATH)
cm = compute_and_plot_confusion_matrix(model, val_gen, CM_PLOT_PATH)
print(f"\n✅ Model saved to {MODEL_PATH}")
print(f"   Best val_accuracy: {max(history.history['val_accuracy']):.4f}")
print("\nConfusion Matrix (rows=true, cols=pred):")
print(cm)
print(f"\nSaved plots:")
print(f" - {ACC_PLOT_PATH}")
print(f" - {CM_PLOT_PATH}")  