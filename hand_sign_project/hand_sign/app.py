import os
import joblib
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
from hands import load_detector, detect, count_fingers, features

st.title("Hand Sign Classifier (1–10)")
st.write("Show 1–5 with one hand. For 6–10, show one open hand plus fingers on the other.")

detector = st.cache_resource(load_detector)()

source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
file = (st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])
        if source == "Upload" else st.camera_input("Take a photo"))

if file:
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    image.thumbnail((1280, 1280))
    hands = detect(detector, image)

    draw = ImageDraw.Draw(image)
    for hand in hands:
        for x, y, _ in hand:
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(0, 255, 0))
    st.image(image)

    if not hands:
        st.error("No hand found. Use good light and keep the whole hand in the frame.")
    elif os.path.exists("model.pkl"):  # your own trained model
        model = joblib.load("model.pkl")
        probs = model.predict_proba([features(hands)])[0]
        best = probs.argmax()
        st.success(f"Sign: {model.classes_[best]}  (confidence {probs[best]:.0%})")
    else:                              # built-in finger counting
        total = sum(count_fingers(h) for h in hands)
        if total:
            st.success(f"Sign: {total}")
        else:
            st.warning("No raised fingers detected.")
