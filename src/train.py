"""Run from the project root: python -m src.train"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from medmnist import PneumoniaMNIST
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve
from src.metrics import compute_metrics
from torch.utils.data import DataLoader, TensorDataset
from src.model import CHECKPOINT, CLASSES, CNN
from src.preprocess import normalize

REPORTS = CHECKPOINT.parents[1] / "reports"

def load(split):
    d = PneumoniaMNIST(split=split, download=True)  # official splits
    return d.imgs, d.labels.ravel()

def loader(imgs, labels, shuffle=False):
    x = torch.from_numpy(normalize(imgs))[:, None]
    return DataLoader(TensorDataset(x, torch.from_numpy(labels).float()), 64, shuffle=shuffle)

def run(model, data, loss_fn, device, opt=None):
    model.train(opt is not None)
    total, probs = 0.0, []
    with torch.set_grad_enabled(opt is not None):
        for x, y in data:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if opt:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.item() * len(y)
            probs += torch.sigmoid(out).detach().cpu().tolist()
    return total / len(data.dataset), np.array(probs)

def save_data_plots(imgs, labels):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for c, row in enumerate(axes):
        for ax, i in zip(row, np.where(labels == c)[0]):
            ax.imshow(imgs[i], cmap="gray")
            ax.set_title(CLASSES[c])
            ax.axis("off")
    fig.savefig(REPORTS / "samples.png", bbox_inches="tight")
    fig, ax = plt.subplots()
    ax.bar(CLASSES, np.bincount(labels), color="#4a86c5")
    ax.set_title("Training class distribution")
    fig.savefig(REPORTS / "classes.png", bbox_inches="tight")

def main(epochs=15):
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    REPORTS.mkdir(exist_ok=True)
    CHECKPOINT.parent.mkdir(exist_ok=True)
    (xtr, ytr), (xva, yva), (xte, yte) = load("train"), load("val"), load("test")
    save_data_plots(xtr, ytr)
    train, val, test = loader(xtr, ytr, True), loader(xva, yva), loader(xte, yte)
    model = CNN().to(device)
    # Weight the positive class to counter imbalance
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((ytr == 0).sum() / (ytr == 1).sum()).to(device))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history, best = {"train": [], "val": []}, float("inf")
    for e in range(epochs):
        tl, _ = run(model, train, loss_fn, device, opt)
        vl, _ = run(model, val, loss_fn, device)
        history["train"].append(tl)
        history["val"].append(vl)
        print(f"epoch {e + 1}/{epochs} train={tl:.4f} val={vl:.4f}")
        if vl < best:
            best = vl
            torch.save(model.state_dict(), CHECKPOINT)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    _, probs = run(model, test, loss_fn, device)
    pred = (probs >= 0.5).astype(int)
    metrics = compute_metrics(yte, probs)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)
    ConfusionMatrixDisplay(confusion_matrix(yte, pred), display_labels=CLASSES).plot(cmap="Blues")
    plt.savefig(REPORTS / "confusion_matrix.png", bbox_inches="tight")
    fpr, tpr, _ = roc_curve(yte, probs)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC curve (AUC = {metrics['auc']:.3f})")
    fig.savefig(REPORTS / "roc.png", bbox_inches="tight")
    fig, ax = plt.subplots()
    for name, values in history.items():
        ax.plot(range(1, epochs + 1), values, label=name)
    ax.set(xlabel="Epoch", ylabel="Loss")
    ax.legend()
    fig.savefig(REPORTS / "loss.png", bbox_inches="tight")

if __name__ == "__main__":
    main()
