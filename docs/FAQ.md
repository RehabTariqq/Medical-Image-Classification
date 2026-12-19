# FAQ

**Can this diagnose pneumonia?** No. It is an educational prototype and has not been clinically validated.

**Why 28x28?** PneumoniaMNIST is small by design, which keeps training fast on a laptop.

**Why is recall higher than precision?** The loss weights the positive class, which favors catching pneumonia over avoiding false alarms.

**Does it check that an upload is an X-ray?** No. Any readable, non-blank image gets a label.

**Why is the validation loss noisy?** The validation set is small (524 images), and the model overfits after a few epochs.