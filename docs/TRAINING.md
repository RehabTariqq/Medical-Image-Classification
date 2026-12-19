# Training

Run from the project root:

    python -m src.train

| Setting | Value |
|---|---|
| Loss | Binary cross-entropy with positive-class weight |
| Optimizer | Adam, learning rate 0.001 |
| Batch size | 64 |
| Epochs | 15 |
| Seed | 42 |
| Device | GPU if available, otherwise CPU |

The checkpoint with the lowest validation loss is saved to `models/cnn.pt`. Outputs in `reports/`: `metrics.json`, `confusion_matrix.png`, `roc.png`, `loss.png`, `classes.png`, `samples.png`. Results can vary slightly between machines.