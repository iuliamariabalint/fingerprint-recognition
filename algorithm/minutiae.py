
from dataclasses import dataclass

import numpy as np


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
