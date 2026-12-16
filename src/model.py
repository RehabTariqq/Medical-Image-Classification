from pathlib import Path
import torch
from torch import nn
from src.preprocess import normalize, resize

CLASSES = ["Normal", "Pneumonia"]
CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "cnn.pt"

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 3 * 3, 64), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)

def load_model(path=CHECKPOINT):
    model = CNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()

def predict_proba(model, gray):
    """Probability of pneumonia."""
    x = torch.from_numpy(normalize(resize(gray)))[None, None]
    with torch.no_grad():
        return torch.sigmoid(model(x)).item()

def predict(model, gray):
    p = predict_proba(model, gray)
    label = int(p >= 0.5)
    return CLASSES[label], p if label else 1 - p
