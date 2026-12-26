"""Live web app for Streamlit Community Cloud."""
import io
import time

import streamlit as st
from PIL import Image, ImageDraw
from ultralytics import YOLO

from detector import predict_tiled

Image.MAX_IMAGE_PIXELS = 50_000_000


@st.cache_resource
def load_model():
    return YOLO("best.pt")


@st.cache_data(max_entries=3, show_spinner="Searching the photo...")
def detect(data):
    """Detect once at a low threshold; the slider then only filters."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    start = time.time()
    det = predict_tiled(load_model(), img, 0.05, batch=4)
    return det, time.time() - start


st.title("Search and Rescue Person Detection")
file = st.file_uploader("Upload a drone photo", type=["jpg", "jpeg", "png"])
conf = st.slider("Confidence threshold", 0.05, 0.90, 0.10, 0.05)

if file:
    data = file.getvalue()
    det, seconds = detect(data)
    det = det[det[:, 4] >= conf]
    img = Image.open(io.BytesIO(data)).convert("RGB")
    out = img.copy()
    draw = ImageDraw.Draw(out)
    for x1, y1, x2, y2, _ in det:
        draw.rectangle((x1 - 4, y1 - 4, x2 + 4, y2 + 4), outline="red", width=max(3, img.width // 600))

    st.metric("People found", len(det))
    st.caption(f"Processed in {seconds:.1f} s")
    st.image(out)

    st.subheader("Zoomed view of every detection")
    cols = st.columns(4)
    for i, (x1, y1, x2, y2, score) in enumerate(det):
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        crop = img.crop((cx - 60, cy - 60, cx + 60, cy + 60)).resize((360, 360))
        cols[i % 4].image(crop, caption=f"#{i + 1}  confidence {score:.2f}")
