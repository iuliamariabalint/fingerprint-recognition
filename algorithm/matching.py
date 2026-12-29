
from dataclasses import dataclass
import numpy as np

from algorithm.minutiae import Minutia


@dataclass(frozen=True)
class AlignedMinutia:
    """Represent a minutia after geometric transformation."""

    x: float
    y: float
    theta: float
    kind: str


def align_template(
    template: list[Minutia],
    input_anchor: Minutia,
    reference_anchor: Minutia
) -> list[AlignedMinutia]:
    """Align a minutiae template using rotation and translation."""

    if input_anchor.kind != reference_anchor.kind:
        raise ValueError("Anchor minutiae must have the same type.")

    # Calculate the rotation needed to align the anchor orientations.
    # Ridge orientations are equivalent modulo pi.
    rotation = (
        reference_anchor.theta - input_anchor.theta + np.pi / 2
    ) % np.pi - np.pi / 2

    cos_angle = np.cos(rotation)
    sin_angle = np.sin(rotation)

    aligned_template = []

    for minutia in template:
        # Express the minutia position relative to the input anchor.
        dx = minutia.x - input_anchor.x
        dy = minutia.y - input_anchor.y

        # Rotate the position and translate it to the reference anchor.
        aligned_x = (
            cos_angle * dx - sin_angle * dy
            + reference_anchor.x
        )
        aligned_y = (
            sin_angle * dx + cos_angle * dy
            + reference_anchor.y
        )

        # Update the minutia orientation after rotation.
        aligned_theta = (minutia.theta + rotation) % np.pi

        aligned_template.append(
            AlignedMinutia(
                x=float(aligned_x),
                y=float(aligned_y),
                theta=float(aligned_theta),
                kind=minutia.kind
            )
        )

    return aligned_template
