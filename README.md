# Medical Image Classification System

2A convolutional neural network, built with PyTorch, that classifies chest X-ray images as **Normal** or **Pneumonia**, with an interactive Streamlit app.

**Live app:** https://medicalimages.streamlit.app/

> **Educational research prototype. Not clinically validated. Do not use for diagnosis or any medical decision.**


## Problem statement
Medical imaging is a common application of computer vision. This project walks through the full machine learning workflow on a public dataset: data preparation, preprocessing, training, honest evaluation and deployment.

## Objectives
- Train a real CNN on PneumoniaMNIST, with no pretrained or hosted models and no paid APIs.
- Use one consistent preprocessing pipeline for training and for uploaded images..
- Report metrics measured on the held-out test set.
- Deliver a tested, deployed web app.

## Technologies
Python, PyTorch, OpenCV, NumPy, Matplotlib, scikit-learn, MedMNIST, Streamlit, pytest, GitHub Actions.

## Dataset
[PneumoniaMNIST](https://medmnist.com/) from MedMNIST v2 (Yang et al., *Scientific Data*, 2023), derived from pediatric chest X-rays (Kermany et al., 2018). Licensed CC BY 4.0. Images are 28x28 grayscale, and the official splits are used: 4,708 train, 524 validation and 624 test. The dataset downloads automatically and is not stored in this repository. Pneumonia is the majority class, so the loss is weighted to compensate.

![Class distribution](reports/classes.png)

## Model architecture
Three convolution blocks (3x3 convolution, batch normalization, ReLU, 2x2 max pooling) with 16, 32 and 64 filters, followed by a 64-unit dense layer, dropout (0.3) and one output logit.

## Image preprocessing
OpenCV decodes any uploaded PNG or JPEG to grayscale and resizes it to 28x28 with area interpolation. Pixel values are then scaled to the range -1 to 1. Blank images and unreadable files are rejected. Training and inference use the same functions in `src/preprocess.py`.

## Training
Binary cross-entropy with a positive-class weight, Adam (learning rate 0.001), batch size 64, 15 epochs and seed 42. The checkpoint with the lowest validation loss is saved. Training runs on CPU or GPU automatically.

![Training curves](reports/loss.png)

## Results (test set, 624 images)
| Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|
| 88.3% | 85.6% | 97.7% | 91.3% | 0.960 |

The model rarely misses pneumonia (high recall) but raises more false alarms (lower precision). Validation loss was lowest around epoch 4 and fluctuated afterwards, a sign of overfitting, so the saved checkpoint is the best-validation one rather than the last epoch.

![Confusion matrix](reports/confusion_matrix.png)
![ROC curve](reports/roc.png)

## Screenshots
![Dashboard](docs/screenshots/1.png)
![Image classification](docs/screenshots/2.png)
![Model performance](docs/screenshots/3.png)
![Image processing](docs/screenshots/4.png)
![About page](docs/screenshots/5.png)

## Installation and usage
```bash
git clone https://github.com/RehabTariqq/Medical-Image-Classification.git
cd Medical-Image-Classification
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.train           # downloads data, trains, writes models/ and reports/
python -m pytest
streamlit run app/streamlit_app.py
```

## Project structure
`app/` Streamlit interface, `src/` preprocessing, model, metrics and training, `tests/` automated tests, `models/` trained checkpoint, `reports/` metrics and figures, `docs/` model card and screenshots.

## Deployment
Deployed on Streamlit Community Cloud from the `main` branch, entry point `app/streamlit_app.py`. See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for intended use and limitations.

## Limitations
- 28x28 resolution discards fine detail.
- Single pediatric data source, so results may not transfer to other populations or equipment.
- The app cannot tell whether an upload is really a chest X-ray; any image gets a label.
- Confidence is the network's output, not a calibrated clinical probability.
- Overfitting is visible in the validation curve.

## Future improvements
Grad-CAM heatmaps, higher-resolution data (for example the 224x224 MedMNIST+ variants), probability calibration, data augmentation, and out-of-distribution detection.

## License
MIT. See `LICENSE`.
