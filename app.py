import streamlit as st
import cv2
import numpy as np
from detector import StoneCrackDetector

st.title("Stone Crack Detection 🪨")

detector = StoneCrackDetector()

uploaded_file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])

if uploaded_file:

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    cracks, pre = detector.detect_cracks(image)

    # overlay
    overlay = image.copy()
    overlay[cracks > 0] = [0,0,255]

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Original", channels="BGR")
        st.image(pre, caption="Preprocessed")

    with col2:
        st.image(cracks, caption="Cracks Mask")
        st.image(overlay, caption="Overlay (Result)", channels="BGR")

    st.success("Done ✅")
