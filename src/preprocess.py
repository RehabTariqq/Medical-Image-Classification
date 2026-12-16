import cv2
import numpy as np

SIZE = 28

def decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
    if img is None:
        raise ValueError("This file is not a readable PNG or JPEG image.")
    if img.std() < 2:
        raise ValueError("This image is blank or almost one colour. Upload a real X-ray.")
    return img

def resize(gray: np.ndarray) -> np.ndarray:
    return cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

def normalize(img: np.ndarray) -> np.ndarray:
    """Scale 0..255 to -1..1. Used by both training and inference."""
    return (img.astype(np.float32) / 255.0 - 0.5) / 0.5
