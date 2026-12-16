# Model card: PneumoniaMNIST CNN

**Task:** binary classification of chest X-rays (Normal vs Pneumonia).
**Data:** PneumoniaMNIST (MedMNIST v2), 28x28 grayscale, official train/validation/test splits.
**Model:** three convolution blocks (conv, batch norm, ReLU, max pool) and two dense layers, trained with weighted binary cross-entropy.
**Metrics:** accuracy, precision, recall, F1 and AUC on the held-out test set. See `reports/metrics.json`.

## Intended use
Learning and demonstration only.

## Not intended for
Diagnosis, screening, triage or any medical decision.

## Known limitations
- 28x28 resolution discards fine detail.
- One pediatric data source, so results may not transfer to other populations or scanners.
- The app cannot tell whether an upload is really a chest X-ray.
- The confidence score is the network's output, not a calibrated clinical probability.
