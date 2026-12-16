# Medical Image Classification System
A PyTorch CNN that classifies chest X-rays as Normal or Pneumonia, with a Streamlit interface.

> Educational research prototype. Not a clinically validated diagnostic tool.

## Problem and objectives
Show a complete, reproducible computer vision workflow: data, preprocessing, training, evaluation and a web app.

## Stack
Python, PyTorch, OpenCV, NumPy, Pandas, Matplotlib, scikit-learn, Streamlit.

## Data
PneumoniaMNIST (MedMNIST v2, Yang et al., 2023), CC BY 4.0, official splits: 4,708 train, 524 validation, 624 test. Downloaded automatically.

## Method
Grayscale, 28x28, pixels scaled to -1..1. Three convolution blocks and two dense layers. Weighted binary cross-entropy, Adam (0.001), batch 64, 15 epochs, best validation loss checkpoint.

## Run
    python -m venv .venv
    .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    python -m src.train
    python -m pytest
    streamlit run app/streamlit_app.py

## Deploy
On share.streamlit.io choose this repository, branch `main`, file `app/streamlit_app.py`, Python 3.12. Commit `models/` and `reports/` first.

## Results, screenshots, live link
To be added after training and deployment.

## Limitations and future work
Low resolution, single pediatric dataset, no out-of-distribution detection. Next: higher resolution, Grad-CAM, threshold tuning on validation data.
