# app.py
"""
Drone vs Bird Classifier - Streamlit App
Upload a sky-surveillance image and the model predicts Drone or Bird.
"""

import streamlit as st
import numpy as np
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.models import load_model

# --- Configuration ---
IMG_SIZE = (224, 224)
MODEL_PATH = "bird_vs_drone_model.h5"

st.set_page_config(
    page_title="Drone vs Bird Classifier",
    page_icon="📡",
    layout="centered",
)

# --- Load model once ---
@st.cache_resource
def load_trained_model():
    return load_model(MODEL_PATH)

try:
    model = load_trained_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"⚠️ Could not load model file '{MODEL_PATH}'. Details: {e}")

# --- Custom CSS ---
st.markdown("""
<style>
    #MainMenu, footer, header {visibility: hidden;}

    .stApp {
        background: radial-gradient(circle at top, #10121c 0%, #05060a 100%);
    }

    /* Make default body/label text readable on the dark background */
    .stApp, .stApp p, .stApp label, .stApp span {
        color: #d6dcf0;
    }

    .header-box {
        background: linear-gradient(120deg, #0b0f2b 0%, #171b4d 45%, #0b0f2b 100%);
        border: 1px solid rgba(0, 200, 255, 0.25);
        color: #eaf6ff;
        padding: 28px 24px;
        text-align: center;
        border-radius: 14px;
        margin-bottom: 26px;
        box-shadow: 0 0 24px rgba(0, 200, 255, 0.12), 0 8px 20px rgba(0,0,0,0.4);
    }
    .header-box .eyebrow {
        letter-spacing: 3px;
        font-size: 0.75em;
        color: #4fd1ff;
        text-transform: uppercase;
        margin-bottom: 6px;
        font-weight: 600;
    }
    .header-box h1 {
        font-size: 2.3em;
        margin: 0;
        font-weight: 800;
        color: #ffffff;
    }
    .header-box p {
        font-size: 1.02em;
        color: #a9b6d6 !important;
        margin: 10px 0 0;
    }
    .header-box p strong {
        color: #4fd1ff !important;
    }

    /* --- File uploader: fix contrast --- */
    section[data-testid="stFileUploaderDropzone"] {
        background: rgba(255,255,255,0.04) !important;
        border: 1.5px dashed rgba(0, 200, 255, 0.4) !important;
        border-radius: 12px;
    }
    section[data-testid="stFileUploaderDropzone"] span,
    section[data-testid="stFileUploaderDropzone"] small,
    section[data-testid="stFileUploaderDropzone"] div {
        color: #d6dcf0 !important;
    }
    section[data-testid="stFileUploaderDropzone"] button {
        background: rgba(79, 209, 255, 0.15) !important;
        color: #4fd1ff !important;
        border: 1px solid rgba(79, 209, 255, 0.4) !important;
    }
    /* Uploaded file chip */
    [data-testid="stFileUploaderFile"] {
        background: rgba(255,255,255,0.06) !important;
        border-radius: 8px;
    }
    [data-testid="stFileUploaderFile"] span,
    [data-testid="stFileUploaderFile"] small,
    [data-testid="stFileUploaderFile"] div {
        color: #eaf0ff !important;
    }
    [data-testid="stFileUploaderFile"] svg {
        fill: #d6dcf0 !important;
    }
    [data-testid="baseButton-secondary"] svg {
        fill: #d6dcf0 !important;
    }

    .result-box {
        padding: 22px;
        border-radius: 14px;
        font-size: 1.3em;
        font-weight: 700;
        text-align: center;
        margin: 22px 0 10px;
        box-shadow: 0 6px 20px rgba(0,0,0,0.35);
    }
    .bird-result {
        background: linear-gradient(135deg, rgba(34,197,94,0.18), rgba(34,197,94,0.05));
        color: #4ade80;
        border: 1.5px solid rgba(74,222,128,0.4);
    }
    .drone-result {
        background: linear-gradient(135deg, rgba(239,68,68,0.20), rgba(239,68,68,0.06));
        color: #f87171;
        border: 1.5px solid rgba(248,113,113,0.45);
    }
    .result-sub {
        font-size: 0.6em;
        font-weight: 500;
        opacity: 0.85;
        display: block;
        margin-top: 6px;
    }

    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #4fd1ff, #7c5cff);
    }

    .footer-note {
        text-align: center;
        font-size: 0.85em;
        color: #5b6482;
        margin-top: 34px;
        padding-top: 14px;
        border-top: 1px solid rgba(255,255,255,0.08);
    }

    [data-testid="stSidebar"] {
        background: #0b0e1c;
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    [data-testid="stSidebar"] * { color: #cdd6f4 !important; }
    [data-testid="stSidebar"] h3 { color: #4fd1ff !important; }
</style>
""", unsafe_allow_html=True)

# --- Header (single markdown call so the box actually wraps its content) ---
st.markdown(
    '''
    <div class="header-box">
        <div class="eyebrow">Aerial Surveillance Intelligence</div>
        <h1>📡 Drone vs Bird Classifier</h1>
        <p>Upload an image from sky surveillance to detect whether it contains a
        <strong>Drone</strong> or a <strong>Bird</strong>.</p>
    </div>
    ''',
    unsafe_allow_html=True,
)

# --- Sidebar: general project info (no raw metrics) ---
with st.sidebar:
    st.markdown("### 🧠 About this project")
    st.write(
        "A transfer-learning image classifier built on **MobileNetV2**, "
        "trained to distinguish drones from birds in aerial/sky imagery — "
        "a common early step in airspace-monitoring and surveillance systems."
    )
    st.markdown("### 💡 Tips for best results")
    st.markdown(
        "- Use a clear, well-lit sky image\n"
        "- Keep the drone or bird reasonably visible/in-frame\n"
        "- JPG or PNG, ideally under 5 MB"
    )
    st.markdown("---")
    st.caption(
        "This is a demonstration model and may not generalize to every "
        "real-world scenario. Runs entirely on-device — no images are "
        "stored or uploaded elsewhere."
    )

# --- File Uploader ---
uploaded_file = st.file_uploader(
    "📁 Upload an image (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None and model_loaded:
    try:
        input_image = Image.open(uploaded_file)
    except UnidentifiedImageError:
        st.error("That file doesn't look like a valid image. Please upload a JPG/PNG.")
        st.stop()

    st.image(input_image, caption="Uploaded Image", use_container_width=True)

    # Preprocess image (must match training preprocessing)
    img = input_image.convert("RGB")
    img = img.resize(IMG_SIZE)
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Predict
    with st.spinner("Analyzing image..."):
        try:
            prediction = model.predict(img_array, verbose=0)[0][0]
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

    label = "Drone" if prediction > 0.5 else "Bird"
    confidence = prediction if prediction > 0.5 else 1 - prediction

    st.progress(int(confidence * 100))
    st.write(f"📊 Confidence: **{confidence * 100:.2f}%**")

    if label == "Drone":
        st.markdown(f'''
            <div class="result-box drone-result">
                🛩️ DRONE DETECTED
                <span class="result-sub">Confidence: {confidence * 100:.2f}%</span>
            </div>
        ''', unsafe_allow_html=True)
        st.warning("⚠️ Potential drone detected — alert security team.")
    else:
        st.markdown(f'''
            <div class="result-box bird-result">
                🐦 BIRD DETECTED
                <span class="result-sub">Confidence: {confidence * 100:.2f}%</span>
            </div>
        ''', unsafe_allow_html=True)
        st.success("🕊️ No threat — natural wildlife.")

elif uploaded_file is not None and not model_loaded:
    st.info("Fix the model loading error above before uploading an image.")

# --- Footer ---
st.markdown(
    '<div class="footer-note">Powered by TensorFlow &amp; Streamlit • Built for Surveillance Intelligence</div>',
    unsafe_allow_html=True,
)
