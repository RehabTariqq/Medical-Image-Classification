import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import streamlit as st
import pandas as pd
from src.model import CHECKPOINT, CLASSES, load_model, predict, predict_proba
from src.preprocess import decode, resize

st.set_page_config(page_title="Chest X-ray Classifier", layout="wide")
WARNING = "Educational research prototype. Not clinically validated. Do not use for diagnosis or medical decisions."
model = st.cache_resource(load_model)() if CHECKPOINT.exists() else None
page = st.sidebar.radio("Section", ["Dashboard", "Image Classification", "Image Processing", "Model Performance", "About"])
st.title(page)
st.warning(WARNING)

def upload():
    f = st.file_uploader("Upload a chest X-ray (PNG or JPEG)", type=["png", "jpg", "jpeg"])
    if f:
        try:
            return decode(f.getvalue())
        except ValueError as e:
            st.error(str(e))

if page == "Dashboard":
    st.write("A convolutional neural network that sorts chest X-rays into Normal or Pneumonia.")
    a, b, c = st.columns(3)
    a.metric("Training images", "4,708")
    b.metric("Validation images", "524")
    c.metric("Test images", "624")
    st.write("Dataset: PneumoniaMNIST (MedMNIST v2), 28×28 grayscale. Use the sidebar to classify an image, view preprocessing or check test results.")
elif page == "Image Classification":
    if model is None:
        st.error("No trained model found. Run: python -m src.train")
    else:
        img = upload()
        if img is not None:
            label, confidence = predict(model, img)
            a, b = st.columns(2)
            a.image(img, caption="Uploaded image", width="stretch")
            b.metric("Predicted category", label)
            b.metric("Model confidence", f"{confidence:.1%}")
            p = predict_proba(model, img)
            b.bar_chart(pd.DataFrame({"probability": [1 - p, p]}, index=CLASSES))
            b.caption("Confidence is the network's score, not the probability that a patient has a disease. Non-X-ray images also get a label.")
elif page == "Image Processing":
    img = upload()
    if img is not None:
        a, b = st.columns(2)
        a.image(img, caption=f"Grayscale {img.shape[1]}×{img.shape[0]}", width="stretch")
        b.image(resize(img), caption="Model input, 28×28", width="stretch")
        st.write("Steps: decode to grayscale with OpenCV, resize to 28×28 by area averaging, scale pixels to the range -1 to 1.")
elif page == "Model Performance":
    path = ROOT / "reports" / "metrics.json"
    if not path.exists():
        st.info("No results yet. Run: python -m src.train")
    else:
        m = json.loads(path.read_text())
        for col, (k, v) in zip(st.columns(len(m)), m.items()):
            col.metric(k.upper() if k == "auc" else k.title(), f"{v:.1%}" if k != "auc" else f"{v:.3f}")
        for name in ["confusion_matrix", "roc", "loss", "classes", "samples"]:
            if (ROOT / "reports" / f"{name}.png").exists():
                st.image(str(ROOT / "reports" / f"{name}.png"))
else:
    st.markdown("""
**Computer vision** lets software extract information from images.

**A CNN** learns small filters that detect edges and textures, then combines them into larger patterns.

**Architecture:** three blocks of convolution, batch normalization, ReLU and max pooling, then two fully connected layers with dropout.

**Dataset:** PneumoniaMNIST from MedMNIST v2, derived from pediatric chest X-rays (CC BY 4.0).

**Limitations:** very low resolution, one patient population, no check that an upload is really a chest X-ray, and no clinical validation.
""")
