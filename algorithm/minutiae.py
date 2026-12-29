
from dataclasses import dataclass

import numpy as np
import cv2


@dataclass(frozen=True)
class Minutia:
    """Represent a fingerprint minutia by its geometric features."""

    x: int
    y: int
    theta: float
    kind: str


def extract_minutiae(
    skeleton: np.ndarray,
    orientation: np.ndarray
) -> list[Minutia]:
    """Detect ridge endings and bifurcations using Crossing Number."""

    if skeleton.ndim != 2 or orientation.ndim != 2:
        raise ValueError("Expected two-dimensional arrays.")

    if skeleton.shape != orientation.shape:
        raise ValueError("Skeleton and orientation must have the same shape.")

    # Convert white skeleton pixels to binary values (0 or 1).
    ridges = (skeleton > 0).astype(np.uint8)

    # Add a black border to safely examine pixels near image edges.
    padded = np.pad(ridges, 1, mode="constant")

    # Extract the eight neighboring pixels in clockwise order.
    neighbors = [
        padded[:-2, :-2],    # Top-left
        padded[:-2, 1:-1],   # Top
        padded[:-2, 2:],     # Top-right
        padded[1:-1, 2:],    # Right
        padded[2:, 2:],      # Bottom-right
        padded[2:, 1:-1],    # Bottom
        padded[2:, :-2],     # Bottom-left
        padded[1:-1, :-2]    # Left
    ]

    # Count transitions between consecutive neighboring pixels.
    crossing_number = np.zeros_like(ridges)

    for i in range(8):
        crossing_number += np.bitwise_xor(
            neighbors[i],
            neighbors[(i + 1) % 8]
        )

    # Each ridge crossing produces two binary transitions.
    crossing_number //= 2

    # Identify ridge endings (CN = 1) and bifurcations (CN = 3).
    ending_y, ending_x = np.where(
        (ridges == 1) & (crossing_number == 1)
    )

    bifurcation_y, bifurcation_x = np.where(
        (ridges == 1) & (crossing_number == 3)
    )

    minutiae = []

    # Store ridge endings with their position and local orientation.
    for y, x in zip(ending_y, ending_x):
        minutiae.append(
            Minutia(
                x=int(x),
                y=int(y),
                theta=float(orientation[y, x]),
                kind="ending"
            )
        )

    # Store ridge bifurcations with their position and local orientation.
    for y, x in zip(bifurcation_y, bifurcation_x):
        minutiae.append(
            Minutia(
                x=int(x),
                y=int(y),
                theta=float(orientation[y, x]),
                kind="bifurcation"
            )
        )

    return minutiae


def filter_minutiae_by_roi(
    minutiae: list[Minutia],
    roi_mask: np.ndarray,
    min_distance: float = 15.0
) -> list[Minutia]:
    """Remove minutiae located too close to the fingerprint ROI boundary."""

    if roi_mask.ndim != 2:
        raise ValueError("Expected a two-dimensional ROI mask.")

    if min_distance < 0:
        raise ValueError("Minimum distance cannot be negative.")

    # Convert the ROI mask into binary foreground and background values.
    binary_mask = (roi_mask > 0).astype(np.uint8)

    # Add a black border to also consider the image boundaries.
    padded_mask = np.pad(
        binary_mask, 1, mode="constant", constant_values=0
    )

    # Calculate the distance of each ROI pixel to the nearest background pixel.
    distance_map = cv2.distanceTransform(
        padded_mask,
        cv2.DIST_L2,
        cv2.DIST_MASK_5
    )[1:-1, 1:-1]

    height, width = roi_mask.shape

    # Keep only minutiae located sufficiently far from the ROI boundary.
    filtered_minutiae = [
        m for m in minutiae
        if 0 <= m.x < width
        and 0 <= m.y < height
        and distance_map[m.y, m.x] >= min_distance
    ]

    return filtered_minutiae


def filter_minutiae_by_proximity(
    minutiae: list[Minutia],
    min_distance: float = 8.0
) -> list[Minutia]:
    """Remove closely spaced minutiae of the same type."""

    if min_distance < 0:
        raise ValueError("Minimum distance cannot be negative.")

    filtered_minutiae = []
    min_distance_squared = min_distance ** 2

    # Check each minutia against previously accepted minutiae.
    for minutia in minutiae:
        is_duplicate = False

        for existing in filtered_minutiae:
            # Compare only minutiae of the same type.
            if minutia.kind != existing.kind:
                continue

            # Calculate the squared Euclidean distance between minutiae.
            distance_squared = (
                (minutia.x - existing.x) ** 2
                + (minutia.y - existing.y) ** 2
            )

            # Reject minutiae located too close to an accepted one.
            if distance_squared < min_distance_squared:
                is_duplicate = True
                break

        if not is_duplicate:
            filtered_minutiae.append(minutia)

    return filtered_minutiae

def filter_minutiae_by_short_ridges(
    minutiae: list[Minutia],
    skeleton: np.ndarray,
    min_length: float = 12.0
) -> list[Minutia]:
    """Remove ridge endings associated with short ridge segments."""

    if skeleton.ndim != 2:
        raise ValueError("Expected a two-dimensional skeleton image.")

    if min_length < 0:
        raise ValueError("Minimum ridge length cannot be negative.")

    # Convert the skeleton into a binary ridge map.
    ridges = skeleton > 0
    height, width = ridges.shape

    filtered_minutiae = []

    for minutia in minutiae:
        # Keep bifurcations unchanged at this filtering stage.
        if minutia.kind != "ending":
            filtered_minutiae.append(minutia)
            continue

        # Ignore invalid minutiae outside the skeleton.
        if not (
            0 <= minutia.x < width
            and 0 <= minutia.y < height
            and ridges[minutia.y, minutia.x]
        ):
            continue

        # Start tracing the ridge from its detected ending.
        current = (minutia.y, minutia.x)
        previous = None
        visited = {current}
        ridge_length = 0.0

        # Follow the ridge until it becomes long enough or reaches a junction.
        while ridge_length < min_length:
            y, x = current
            neighbors = []

            # Find connected ridge pixels in the 8-neighborhood.
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue

                    ny, nx = y + dy, x + dx

                    if (
                        0 <= ny < height
                        and 0 <= nx < width
                        and ridges[ny, nx]
                        and (ny, nx) != previous
                    ):
                        neighbors.append((ny, nx))

            # Stop at another ending, a junction, or an ambiguous connection.
            if len(neighbors) != 1:
                break

            next_pixel = neighbors[0]

            if next_pixel in visited:
                break

            # Accumulate the distance along the skeleton.
            ridge_length += np.hypot(
                next_pixel[0] - y,
                next_pixel[1] - x
            )

            previous = current
            current = next_pixel
            visited.add(current)

        # Keep endings whose traced ridge length reaches the minimum.
        if ridge_length >= min_length:
            filtered_minutiae.append(minutia)

    return filtered_minutiae