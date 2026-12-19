# Image preprocessing

1. **Decode** the PNG or JPEG to grayscale with OpenCV.
2. **Validate**: reject unreadable files and blank images.
3. **Resize** to 28x28 using area interpolation.
4. **Normalize** pixels from 0..255 to -1..1.

The same `resize` and `normalize` functions are used when training and when predicting, so uploaded images reach the model in the format it learned from.

Note: PneumoniaMNIST images were already center-cropped and downscaled by the dataset authors, so a full-size photograph of an X-ray will look different to the model.