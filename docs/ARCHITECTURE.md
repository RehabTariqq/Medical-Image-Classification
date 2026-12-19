# Architecture

| Module | Responsibility |
|---|---|
| `src/preprocess.py` | Decode, resize and normalize images (shared by training and inference) |
| `src/model.py` | CNN definition, checkpoint loading, prediction |
| `src/metrics.py` | Accuracy, precision, recall, F1 and AUC |
| `src/train.py` | Data loading, training, validation, test evaluation, figures |
| `app/streamlit_app.py` | Web interface |
| `tests/` | Automated tests |

**Training flow:** MedMNIST download, normalize, DataLoader, train and validate each epoch, save the best-validation checkpoint, evaluate once on the test set, write `reports/`.
**Inference flow:** upload, OpenCV grayscale decode, 28x28 resize, normalize, CNN, sigmoid, label and confidence.