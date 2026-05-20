import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
import threading
import pyttsx3
from config import MODEL_PATH

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_my_model():
    return load_model(MODEL_PATH)

model = load_my_model()

# ---------------- UI ----------------
st.title("😷 Face Mask Detection System")

option = st.radio("Choose Mode", ["Upload Image", "Capture from Camera"])

class_names = [
    "Mask Proper 😷",
    "No Mask ❌",
    "Mask Incorrect 😕"
]

# ---------------- VOICE ----------------
def speak(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

# ---------------- PREDICTION FUNCTION ----------------
def predict_image(image):
    img = image.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)
    label_index = np.argmax(pred)
    confidence = np.max(pred) * 100

    return label_index, confidence

# ---------------- UPLOAD MODE ----------------
if option == "Upload Image":
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image")

        label_index, confidence = predict_image(image)

        st.success(class_names[label_index])
        st.metric("Confidence", f"{confidence:.2f}%")

# ---------------- CAMERA CAPTURE MODE ----------------
elif option == "Capture from Camera":

    st.write("📸 Capture your face")

    img_file = st.camera_input("Take a picture")

    if img_file:
        image = Image.open(img_file).convert("RGB")
        st.image(image, caption="Captured Image")

        label_index, confidence = predict_image(image)

        if label_index == 0:
            st.success("✅ MASK WORN PROPERLY")

        elif label_index == 1:
            st.error("❌ NOT WEARING MASK")
            threading.Thread(target=speak, args=("Please wear a mask",)).start()

        else:
            st.warning("⚠️ MASK WORN INCORRECTLY")
            threading.Thread(target=speak, args=("Please wear your mask properly",)).start()

        st.metric("Confidence", f"{confidence:.2f}%")