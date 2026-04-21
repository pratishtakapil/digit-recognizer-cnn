# ============================================================
# app.py - Streamlit UI for Digit Recognizer
# ============================================================

# Fix TensorFlow threading issues on macOS — MUST be set before importing TF
import os
import tempfile
import zipfile
import h5py
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas

# ----------------------------------------------------------
# Page configuration
# ----------------------------------------------------------
st.set_page_config(
    page_title="Digit Recognizer",
    page_icon="🔢",
    layout="centered"
)

# ----------------------------------------------------------
# Custom CSS for a clean look
# ----------------------------------------------------------
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        color: #4F8BF9;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #888;
        margin-bottom: 2rem;
        font-size: 1rem;
    }
    .result-box {
        background: #1e1e2e;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin-top: 1rem;
    }
    .digit-display {
        font-size: 5rem;
        font-weight: 900;
        color: #4F8BF9;
        line-height: 1;
    }
    .confidence-text {
        font-size: 1.2rem;
        color: #a0a0c0;
        margin-top: 0.5rem;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        font-size: 1rem;
        font-weight: 600;
        padding: 0.5rem 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------
# Load model (cached so it only loads once)
# ----------------------------------------------------------
def build_model():
    """Recreate the CNN architecture used by train.py."""
    return tf.keras.Sequential([
        tf.keras.layers.Conv2D(
            32, (3, 3), activation="relu", padding="same",
            input_shape=(28, 28, 1), name="conv1"
        ),
        tf.keras.layers.MaxPooling2D((2, 2), name="pool1"),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2"),
        tf.keras.layers.MaxPooling2D((2, 2), name="pool2"),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv3"),
        tf.keras.layers.Flatten(name="flatten"),
        tf.keras.layers.Dense(128, activation="relu", name="dense1"),
        tf.keras.layers.Dropout(0.3, name="dropout"),
        tf.keras.layers.Dense(10, activation="softmax", name="output"),
    ])


def load_compatible_model(model_path: str):
    """
    Load the saved Keras model, with a fallback for version-mismatched .keras files.
    """
    try:
        return tf.keras.models.load_model(model_path)
    except TypeError as exc:
        if not zipfile.is_zipfile(model_path):
            raise exc

        model = build_model()
        with tempfile.TemporaryDirectory() as temp_dir:
            with zipfile.ZipFile(model_path) as archive:
                weights_name = next(
                    (name for name in archive.namelist() if name.endswith(".weights.h5")),
                    None
                )
                if weights_name is None:
                    raise exc
                archive.extract(weights_name, path=temp_dir)

            weights_path = os.path.join(temp_dir, weights_name)
            with h5py.File(weights_path, "r") as weights_file:
                for layer_group in weights_file["layers"].values():
                    vars_group = layer_group.get("vars")
                    if vars_group is None:
                        continue

                    layer_name = vars_group.attrs.get("name")
                    if isinstance(layer_name, bytes):
                        layer_name = layer_name.decode()

                    layer_weights = [
                        vars_group[str(i)][()]
                        for i in range(len(vars_group.keys()))
                        if str(i) in vars_group
                    ]
                    if layer_name and layer_weights:
                        model.get_layer(layer_name).set_weights(layer_weights)

        return model


@st.cache_resource
def load_model():
    """Load the trained CNN model from disk."""
    model_path = "model.keras"
    if not os.path.exists(model_path):
        return None
    return load_compatible_model(model_path)

model = load_model()

# ----------------------------------------------------------
# Title & description
# ----------------------------------------------------------
st.markdown('<p class="main-title">🔢 Digit Recognizer</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Draw a digit (0–9) in the canvas below and click <b>Predict</b></p>',
    unsafe_allow_html=True
)

# ----------------------------------------------------------
# Model missing guard
# ----------------------------------------------------------
if model is None:
    st.error(
        "⚠️ **Model not found!**\n\n"
        "Please train the model first by running:\n\n"
        "```bash\npython train.py\n```"
    )
    st.stop()

# ----------------------------------------------------------
# Layout: canvas on left, results on right
# ----------------------------------------------------------
col1, col2 = st.columns([1.2, 1])

with col1:
    st.markdown("#### ✏️ Draw a digit here")

    # Drawable canvas — black background, white stroke (MNIST-aligned)
    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 1)",   # Black fill
        stroke_width=15,                  # Thick stroke for visibility
        stroke_color="#FFFFFF",           # White stroke (like MNIST)
        background_color="#000000",       # Black background (like MNIST)
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )

with col2:
    st.markdown("#### 🎯 Prediction")

    predict_btn = st.button("🔍 Predict Digit", use_container_width=True)
    clear_info  = st.empty()

    result_placeholder = st.empty()

    # Show placeholder before any prediction
    result_placeholder.markdown("""
    <div class="result-box">
        <div class="digit-display" style="color:#444;">?</div>
        <div class="confidence-text">Draw a digit and click Predict</div>
    </div>
    """, unsafe_allow_html=True)

    # Confidence bars placeholder
    bars_placeholder = st.empty()

# ----------------------------------------------------------
# Prediction logic
# ----------------------------------------------------------
def preprocess_image(image_data: np.ndarray) -> np.ndarray:
    """
    Convert canvas RGBA image data to MNIST-compatible input tensor.
    Canvas: white stroke on black background (already MNIST format).
    """
    # Use RGB mean to get grayscale — white stroke = 255, black bg = 0
    gray = image_data[:, :, :3].mean(axis=2).astype(np.float32)

    # Convert to PIL grayscale
    pil_img = Image.fromarray(gray.astype(np.uint8), mode="L")

    # Tight crop to remove empty black border
    bbox = pil_img.getbbox()
    if bbox:
        pil_img = pil_img.crop(bbox)

    # Pad to square + add margin (mimics MNIST centering)
    w, h = pil_img.size
    max_side = max(w, h)
    pad = max(int(max_side * 0.2), 4)
    canvas_size = max_side + pad * 2
    square = Image.new("L", (canvas_size, canvas_size), 0)
    square.paste(pil_img, (pad + (max_side - w) // 2, pad + (max_side - h) // 2))

    # Resize to 28x28 and normalize
    resized = square.resize((28, 28), Image.LANCZOS)
    img_array = np.array(resized, dtype=np.float32) / 255.0
    return img_array.reshape(1, 28, 28, 1)


if predict_btn:
    # Check if canvas has any drawing
    if canvas_result.image_data is None:
        st.warning("⚠️ Please draw a digit on the canvas first.")
    else:
        # Check if canvas is blank (all pixels near-zero)
        img_data = canvas_result.image_data
        if img_data[:, :, :3].sum() < 100:
            st.warning("⚠️ Canvas appears blank. Please draw a digit!")
        else:
            with st.spinner("Analyzing..."):
                # Preprocess the drawn image
                processed = preprocess_image(img_data)

                # Run inference
                predictions = model.predict(processed, verbose=0)  # shape: (1, 10)
                probabilities = predictions[0]                      # shape: (10,)

                predicted_digit = int(np.argmax(probabilities))
                confidence      = float(probabilities[predicted_digit]) * 100

            # Display result
            color = "#4F8BF9" if confidence >= 70 else ("#FFA500" if confidence >= 50 else "#FF4B4B")
            result_placeholder.markdown(f"""
            <div class="result-box">
                <div class="digit-display" style="color:{color};">{predicted_digit}</div>
                <div class="confidence-text">Confidence: <b style="color:{color};">{confidence:.1f}%</b></div>
            </div>
            """, unsafe_allow_html=True)

            # Display probability bars for all digits
            bars_placeholder.markdown("---")
            bars_placeholder.markdown("**Probability distribution:**")
            for digit_idx, prob in enumerate(probabilities):
                label = f"{'👉 ' if digit_idx == predicted_digit else '   '}Digit {digit_idx}"
                bars_placeholder.progress(float(prob), text=f"{label} — {prob*100:.1f}%")

# ----------------------------------------------------------
# Instructions at the bottom
# ----------------------------------------------------------
st.markdown("---")
with st.expander("ℹ️ How to use"):
    st.markdown("""
    1. **Draw** a single digit (0–9) in the black canvas above
    2. Use a **thick, clear stroke** for best accuracy
    3. Click **🔍 Predict Digit** to see the result
    4. To draw again, **refresh the page** or use the reset button on the canvas toolbar

    **Tips for better accuracy:**
    - Draw digits **large** and **centered** in the canvas
    - Avoid drawing near the edges
    - The model was trained on MNIST — simple, clean digits work best
    """)

st.markdown(
    "<p style='text-align:center; color:#555; font-size:0.85rem;'>"
    "Trained on MNIST · CNN with ~99% accuracy · Built with Streamlit + TensorFlow"
    "</p>",
    unsafe_allow_html=True
)
