
import numpy as np

from algorithm.preprocessing import (
    normalize_fingerprint,
    segment_fingerprint,
    estimate_ridge_orientation,
    estimate_ridge_frequency,
    enhance_fingerprint,
    binarize_fingerprint,
    skeletonize_fingerprint
)

from algorithm.minutiae import (
    Minutia,
    extract_minutiae,
    filter_minutiae_by_roi,
    filter_minutiae_by_proximity,
    filter_minutiae_by_short_ridges
)


def generate_template(image: np.ndarray) -> list[Minutia]:
    """Generate a minutiae-based template from a grayscale fingerprint."""

    # Normalize the image and identify the fingerprint region.
    normalized = normalize_fingerprint(image)
    roi_mask = segment_fingerprint(normalized)

    # Estimate local ridge orientation and frequency.
    orientation = estimate_ridge_orientation(normalized)
    frequency = estimate_ridge_frequency(
        normalized, roi_mask, orientation
    )

    # Enhance the ridges and generate a one-pixel-wide skeleton.
    enhanced = enhance_fingerprint(
        normalized, roi_mask, orientation, frequency
    )
    binary = binarize_fingerprint(enhanced, roi_mask)
    skeleton = skeletonize_fingerprint(binary, roi_mask)

    # Extract ridge endings and bifurcations using Crossing Number.
    minutiae = extract_minutiae(skeleton, orientation)

    # Remove minutiae near the ROI boundary.
    minutiae = filter_minutiae_by_roi(
        minutiae, roi_mask
    )

    # Remove closely spaced minutiae of the same type.
    minutiae = filter_minutiae_by_proximity(
        minutiae
    )

    # Remove endings associated with short ridge fragments.
    minutiae = filter_minutiae_by_short_ridges(
        minutiae, skeleton
    )

    return minutiae
