
from pathlib import Path

import cv2
import numpy as np


def load_fingerprint(image_path: str | Path) -> np.ndarray:
    """Load a fingerprint image as a grayscale NumPy array."""

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Read the image as a single-channel grayscale image.
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    return image


def normalize_fingerprint(
    image: np.ndarray,
    target_mean: float = 128.0,
    target_std: float = 50.0
) -> np.ndarray:
    """Normalize image intensities to a target mean and standard deviation."""

    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    # Use floating-point values to avoid errors during calculations.
    image_float = image.astype(np.float32)

    # Calculate the mean and standard deviation of pixel intensities.
    mean = np.mean(image_float)
    std = np.std(image_float)

    if std == 0:
        raise ValueError("Cannot normalize an image with zero variance.")

    # Adjust the intensity distribution to the target values.
    normalized = (
        (image_float - mean) / std * target_std
        + target_mean
    )

    # Keep pixel values within the valid grayscale range [0, 255].
    normalized = np.clip(normalized, 0, 255)

    return normalized.astype(np.uint8)


def segment_fingerprint(
    image: np.ndarray,
    window_size: int = 16,
    std_threshold: float = 15.0
) -> np.ndarray:
    """Create a binary ROI mask using local intensity variation."""

    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    # Convert the image to floating point for local statistical calculations.
    image_float = image.astype(np.float32)

    # Calculate the local mean and mean squared intensity.
    local_mean = cv2.blur(
        image_float, (window_size, window_size)
    )
    local_mean_squared = cv2.blur(
        image_float ** 2, (window_size, window_size)
    )

    # Compute local standard deviation to distinguish ridges from background.
    local_variance = np.maximum(
        local_mean_squared - local_mean ** 2, 0
    )
    local_std = np.sqrt(local_variance)

    # Create a binary mask based on the local intensity variation.
    mask = (local_std > std_threshold).astype(np.uint8) * 255

    # Create an elliptical kernel for morphological operations.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (21, 21)
    )

    # Remove small noise regions and close gaps in the fingerprint area.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Find the contours of the remaining foreground regions.
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        raise ValueError("No fingerprint region detected.")

    # Keep the largest detected region as the fingerprint ROI.
    roi_mask = np.zeros_like(mask)
    largest_contour = max(contours, key=cv2.contourArea)

    # Fill the selected contour to produce the final binary ROI mask.
    cv2.drawContours(
        roi_mask, [largest_contour], -1, 255, cv2.FILLED
    )

    return roi_mask


def estimate_ridge_orientation(
    image: np.ndarray,
    window_size: int = 16
) -> np.ndarray:
    """Estimate local ridge orientation using Sobel image gradients."""

    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    if window_size <= 0:
        raise ValueError("Window size must be positive.")

    # Convert the image to floating point for gradient calculations.
    image_float = image.astype(np.float32)

    # Compute horizontal and vertical intensity gradients using Sobel filters.
    grad_x = cv2.Sobel(image_float, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(image_float, cv2.CV_32F, 0, 1, ksize=3)

    # Calculate local averages of squared gradients and their product.
    gx2 = cv2.boxFilter(
        grad_x ** 2, -1, (window_size, window_size)
    )
    gy2 = cv2.boxFilter(
        grad_y ** 2, -1, (window_size, window_size)
    )
    gxy = cv2.boxFilter(
        grad_x * grad_y, -1, (window_size, window_size)
    )

    # Estimate the ridge direction, perpendicular to the image gradient.
    orientation = 0.5 * np.arctan2(
        2 * gxy, gx2 - gy2
    ) + np.pi / 2

    # Restrict orientations to [0, pi), since ridges have no arrow direction.
    orientation = np.mod(orientation, np.pi)

    return orientation


def estimate_ridge_frequency(
    image: np.ndarray,
    roi_mask: np.ndarray,
    orientation: np.ndarray,
    block_size: int = 32,
    min_wavelength: int = 5,
    max_wavelength: int = 18
) -> np.ndarray:
    """Estimate local ridge frequency from distances between ridges."""

    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    if image.shape != roi_mask.shape or image.shape != orientation.shape:
        raise ValueError("Image, ROI mask and orientation must have the same shape.")

    # Initialize the frequency map with zeros for unknown regions.
    height, width = image.shape
    frequency = np.zeros(image.shape, dtype=np.float32)
    image_float = image.astype(np.float32)

    # Define a sampling window across and along the ridge direction.
    distance = np.arange(
        -block_size // 2, block_size // 2, dtype=np.float32
    )
    across = np.arange(
        -block_size // 4, block_size // 4, dtype=np.float32
    )

    # Process the fingerprint in non-overlapping blocks.
    for y0 in range(0, height, block_size):
        for x0 in range(0, width, block_size):
            y1 = min(y0 + block_size, height)
            x1 = min(x0 + block_size, width)

            # Skip blocks containing mostly background pixels.
            block_mask = roi_mask[y0:y1, x0:x1]

            if np.mean(block_mask > 0) < 0.8:
                continue

            # Obtain the ridge orientation at the block center.
            y = (y0 + y1) // 2
            x = (x0 + x1) // 2
            angle = orientation[y, x]

            # Sample intensities perpendicular to the ridge direction.
            map_x = (
                x
                - np.sin(angle) * distance[None, :]
                + np.cos(angle) * across[:, None]
            ).astype(np.float32)

            map_y = (
                y
                + np.cos(angle) * distance[None, :]
                + np.sin(angle) * across[:, None]
            ).astype(np.float32)

            samples = cv2.remap(
                image_float,
                map_x,
                map_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101
            )

            # Average samples along the ridges to obtain a 1D profile.
            profile = np.mean(samples, axis=0)

            # Smooth the profile to reduce small intensity fluctuations.
            profile = cv2.GaussianBlur(
                profile[None, :], (5, 1), sigmaX=1
            ).ravel()

            # Find local minima corresponding approximately to dark ridges.
            minima = np.where(
                (profile[1:-1] < profile[:-2])
                & (profile[1:-1] <= profile[2:])
            )[0] + 1

            # Measure distances between consecutive detected ridges.
            spacings = np.diff(minima)

            # Keep only distances within the expected ridge spacing range.
            valid_spacings = spacings[
                (spacings >= min_wavelength)
                & (spacings <= max_wavelength)
            ]

            # Estimate frequency only when enough valid distances exist.
            if len(valid_spacings) >= 2:
                frequency[y0:y1, x0:x1] = (
                    1.0 / np.mean(valid_spacings)
                )

    return frequency
