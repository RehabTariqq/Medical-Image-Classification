# Evaluation

All metrics are computed on the 624-image test set, with pneumonia as the positive class.

- **Accuracy:** share of all images classified correctly.
- **Precision:** of images predicted Pneumonia, the share that really were.
- **Recall:** of real Pneumonia images, the share the model found.
- **F1:** the balance of precision and recall.
- **AUC:** how well the model ranks pneumonia above normal across all thresholds (0.5 is chance, 1.0 is perfect).

Published checkpoint: accuracy 88.3%, precision 85.6%, recall 97.7%, F1 91.3%, AUC 0.960. High recall with lower precision means few missed pneumonia cases but more false alarms.