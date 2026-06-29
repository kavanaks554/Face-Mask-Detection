import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model (same folder, so simple name)
model = load_model("face_mask_model.keras", compile=False)

st.title("😷 Face Mask Detection App")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    st.image(img, channels="BGR", caption="Uploaded Image")

    # Preprocess
    img_resized = cv2.resize(img, (100, 100))
    img_resized = img_resized / 255.0
    img_input = np.reshape(img_resized, (1, 100, 100, 3))

    prediction = model.predict(img_input)[0]

    if prediction[0] > prediction[1]:
        st.error(f"❌ No Mask ({prediction[0]*100:.2f}%)")
    else:
        st.success(f"😷 Mask ({prediction[1]*100:.2f}%)")