# Dataset

PneumoniaMNIST is part of MedMNIST v2 and is built from pediatric chest X-rays (Kermany et al., 2018). Images are 28x28 grayscale. Labels: 0 = Normal, 1 = Pneumonia.

| Split | Images |
|---|---|
| Train | 4,708 |
| Validation | 524 |
| Test | 624 |

The official splits are used unchanged, and the test set is touched only once, after training. The data downloads automatically through the `medmnist` package and is not stored in this repository. Pneumonia is the majority class in training data, so the loss is weighted.

**Attribution:** Yang et al., "MedMNIST v2", *Scientific Data*, 2023. License: CC BY 4.0.