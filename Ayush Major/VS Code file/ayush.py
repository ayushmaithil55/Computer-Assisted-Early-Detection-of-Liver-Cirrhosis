# liver_cirrhosis_app.py
import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# ---------- CONFIG ----------
MODEL_PATH = "liver_Split_cirrhosis_model.h5"  # Replace with your model path
IMG_SIZE = (128, 128)  # Replace with your model's input size
CLASS_NAMES = ["Mild", "Moderate", "Severe"]

# Provisions dictionary
PROVISIONS = {
    "Mild": "Lifestyle adjustments, regular monitoring, healthy diet, avoid alcohol, consult doctor for early interventions.",
    "Moderate": "Strict medical supervision, medications as prescribed, possible hospitalization, monitor liver functions closely.",
    "Severe": "Immediate medical intervention, hospitalization, consider transplant evaluation, intensive care monitoring."
}

# ---------- LOAD MODEL ----------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# ---------- STREAMLIT UI ----------
st.title("Liver Cirrhosis Stage Prediction")
st.write("Upload an image of a liver scan to predict stage & get provisions.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Display uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=350)

    # Preprocess image
    img_resized = image.resize(IMG_SIZE)
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # shape (1, H, W, 3)

    # Predict
    preds = model.predict(img_array)[0]
    predicted_class = CLASS_NAMES[np.argmax(preds)]
    confidence = np.max(preds) * 100

    # Show results
    st.subheader(f"Predicted Stage: **{predicted_class}** ({confidence:.2f}% confidence)")
    st.write(f"**Provisions:** {PROVISIONS[predicted_class]}")
