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