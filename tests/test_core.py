import cv2
import numpy as np
import pytest
import torch
from streamlit.testing.v1 import AppTest
from src.model import CNN, load_model, predict
from src.preprocess import decode, normalize, resize

IMG = np.random.default_rng(0).integers(0, 256, (100, 80), dtype=np.uint8)

def test_decode_and_validation():
    assert decode(cv2.imencode(".png", IMG)[1].tobytes()).shape == (100, 80)
    for bad in (b"", b"not an image"):
        with pytest.raises(ValueError):
            decode(bad)

def test_preprocessing():
    out = normalize(resize(IMG))
    assert out.shape == (28, 28) and out.min() >= -1 and out.max() <= 1

def test_model_save_load_predict(tmp_path):
    torch.save(CNN().state_dict(), tmp_path / "m.pt")
    label, conf = predict(load_model(tmp_path / "m.pt"), IMG)
    assert label in ("Normal", "Pneumonia") and 0.5 <= conf <= 1

def test_every_page_renders():
    app = AppTest.from_file("../app/streamlit_app.py", default_timeout=30).run()
    for page in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception

def test_compute_metrics_known_values():
    from src.metrics import compute_metrics
    m = compute_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.6, 0.4, 0.9]))
    assert m["accuracy"] == 0.5 and m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["auc"] == 0.75

def test_predict_proba_range():
    from src.model import predict_proba
    assert 0 <= predict_proba(CNN().eval(), IMG) <= 1

def test_blank_image_rejected():
    blank = cv2.imencode(".png", np.full((50, 50), 128, np.uint8))[1].tobytes()
    with pytest.raises(ValueError):
        decode(blank)
