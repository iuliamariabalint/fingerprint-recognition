from pathlib import Path

import cv2 
import numpy as np

def load_fingerprint(image_path:str | Path) -> np.ndarray:
    """Load fingerprint image in grayscale."""

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    return image

def normalize_fingerprint(
        image: np.ndarray,
        target_mean: float = 128.0,
        target_std: float = 50.0
)-> np.ndarray:
    """Normalize fingerprint image intensity."""

    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    image_float = image.astype(np.float32)

    mean = np.mean(image_float)
    std = np.std(image_float)

    if std == 0:
        raise ValueError("Cannot normalize an image with zero variance.")

    normalized = (
        (image_float - mean) / std * target_std
        + target_mean
    )

    normalized = np.clip(normalized, 0, 255)
    
    return normalized.astype(np.uint8)