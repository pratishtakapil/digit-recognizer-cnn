# ============================================================
# train.py - Train CNN on MNIST and save model
# ============================================================

# Fix TensorFlow threading issues on macOS
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

print("=" * 50)
print("  Digit Recognizer - CNN Training Script")
print("=" * 50)
print(f"TensorFlow version: {tf.__version__}")

# ----------------------------------------------------------
# 1. Load and preprocess MNIST data
# ----------------------------------------------------------
print("\n[1/4] Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize pixel values to [0, 1]
x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32")  / 255.0

# Reshape to (samples, 28, 28, 1) — required by Conv2D
x_train = x_train.reshape(-1, 28, 28, 1)
x_test  = x_test.reshape(-1, 28, 28, 1)

# One-hot encode labels
y_train = to_categorical(y_train, 10)
y_test  = to_categorical(y_test,  10)

print(f"    Training samples : {x_train.shape[0]}")
print(f"    Test samples     : {x_test.shape[0]}")
print(f"    Input shape      : {x_train.shape[1:]}")

# ----------------------------------------------------------
# 2. Build CNN model
# ----------------------------------------------------------
print("\n[2/4] Building CNN model...")

model = models.Sequential([
    # --- Block 1: Feature extraction ---
    layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                  input_shape=(28, 28, 1), name="conv1"),
    layers.MaxPooling2D((2, 2), name="pool1"),

    # --- Block 2: Deeper features ---
    layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2"),
    layers.MaxPooling2D((2, 2), name="pool2"),

    # --- Block 3: Even deeper features ---
    layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv3"),

    # --- Classifier head ---
    layers.Flatten(name="flatten"),
    layers.Dense(128, activation="relu", name="dense1"),
    layers.Dropout(0.3, name="dropout"),          # Prevent overfitting
    layers.Dense(10,  activation="softmax", name="output"),  # 10 digit classes
])

model.summary()

# ----------------------------------------------------------
# 3. Compile and train
# ----------------------------------------------------------
print("\n[3/4] Compiling and training...")

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Train for 5 epochs (enough for ~99% accuracy on MNIST)
history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

# ----------------------------------------------------------
# 4. Evaluate and save
# ----------------------------------------------------------
print("\n[4/4] Evaluating model on test set...")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"    Test Accuracy : {test_acc * 100:.2f}%")
print(f"    Test Loss     : {test_loss:.4f}")

# Save in the modern .keras format
model.save("model.keras")
print("\n✅ Model saved as 'model.keras'")
print("   Run  →  streamlit run app.py  to launch the app!")
print("=" * 50)
