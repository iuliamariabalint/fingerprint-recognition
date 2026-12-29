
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

def match_minutiae(
    aligned_template: list[AlignedMinutia],
    reference_template: list[Minutia],
    distance_threshold: float = 15.0,
    angle_threshold: float = np.deg2rad(20)
) -> list[tuple[int, int]]:
    """Find one-to-one minutiae correspondences using vectorized calculations."""

    if distance_threshold <= 0 or angle_threshold <= 0:
        raise ValueError("Matching thresholds must be positive.")

    if not aligned_template or not reference_template:
        return []

    # Extract minutiae positions, orientations and types into NumPy arrays.
    input_positions = np.array(
        [(m.x, m.y) for m in aligned_template],
        dtype=np.float64
    )
    reference_positions = np.array(
        [(m.x, m.y) for m in reference_template],
        dtype=np.float64
    )

    input_angles = np.array(
        [m.theta for m in aligned_template]
    )
    reference_angles = np.array(
        [m.theta for m in reference_template]
    )

    input_types = np.array(
        [m.kind for m in aligned_template]
    )
    reference_types = np.array(
        [m.kind for m in reference_template]
    )

    # Calculate distances between all possible minutiae pairs.
    differences = (
        input_positions[:, None, :]
        - reference_positions[None, :, :]
    )
    distances = np.hypot(
        differences[:, :, 0],
        differences[:, :, 1]
    )

    # Calculate angular differences modulo pi.
    angle_differences = np.abs(
        (input_angles[:, None] - reference_angles[None, :]
         + np.pi / 2) % np.pi - np.pi / 2
    )

    # Identify pairs satisfying type, distance and orientation constraints.
    valid_pairs = (
        (input_types[:, None] == reference_types[None, :])
        & (distances <= distance_threshold)
        & (angle_differences <= angle_threshold)
    )

    input_indices, reference_indices = np.where(valid_pairs)

    if len(input_indices) == 0:
        return []

    # Rank valid pairs by their normalized geometric difference.
    costs = (
        distances[input_indices, reference_indices] / distance_threshold
        + angle_differences[input_indices, reference_indices] / angle_threshold
    )

    # Sort by cost, using the indices to resolve equal-cost pairs.
    sorted_indices = np.lexsort(
        (reference_indices, input_indices, costs)
    )

    matched_input = set()
    matched_reference = set()
    matches = []

    # Select pairs greedily, ensuring one-to-one correspondence.
    for index in sorted_indices:
        i = int(input_indices[index])
        j = int(reference_indices[index])

        if i in matched_input or j in matched_reference:
            continue

        matches.append((i, j))
        matched_input.add(i)
        matched_reference.add(j)

    return matches

def calculate_similarity_score(
    num_matches: int,
    num_input: int,
    num_reference: int
) -> float:
    """Calculate the normalized minutiae matching similarity score."""

    if num_input < 0 or num_reference < 0 or num_matches < 0:
        raise ValueError("Minutiae counts cannot be negative.")

    if num_matches > min(num_input, num_reference):
        raise ValueError("Number of matches exceeds template size.")

    # Return zero if one of the templates contains no minutiae.
    if num_input == 0 or num_reference == 0:
        return 0.0

    # Normalize the squared number of matches by both template sizes.
    score = num_matches ** 2 / (num_input * num_reference)

    return float(score)

def compare_templates(
    input_template: list[Minutia],
    reference_template: list[Minutia],
    distance_threshold: float = 15.0,
    angle_threshold: float = np.deg2rad(20)
) -> float:
    """Compare two fingerprint templates using geometric matching."""

    if distance_threshold <= 0 or angle_threshold <= 0:
        raise ValueError("Matching thresholds must be positive.")

    # Empty templates cannot produce valid minutiae matches.
    if not input_template or not reference_template:
        return 0.0

    best_score = 0.0

    # Try all possible anchor pairs of the same minutia type.
    for input_anchor in input_template:
        for reference_anchor in reference_template:

            if input_anchor.kind != reference_anchor.kind:
                continue

            # Align the input template using the selected anchor pair.
            aligned_template = align_template(
                input_template,
                input_anchor,
                reference_anchor
            )

            # Find one-to-one correspondences after alignment.
            matches = match_minutiae(
                aligned_template,
                reference_template,
                distance_threshold,
                angle_threshold
            )

            # Calculate the similarity score for this alignment.
            score = calculate_similarity_score(
                len(matches),
                len(input_template),
                len(reference_template)
            )

            # Keep the highest score across all tested alignments.
            best_score = max(best_score, score)

            # A perfect score cannot be improved.
            if best_score == 1.0:
                return best_score

    return best_score

def verify_templates(
    input_template: list[Minutia],
    reference_template: list[Minutia],
    threshold: float
) -> tuple[bool, float]:
    """Verify whether two fingerprint templates match."""

    if not 0 <= threshold <= 1:
        raise ValueError("Verification threshold must be between 0 and 1.")

    # Calculate the similarity between the two fingerprint templates.
    score = compare_templates(input_template, reference_template)

    # Accept the claimed identity if the score reaches the threshold.
    accepted = score >= threshold

    return accepted, score

def identify_template(
    input_template: list[Minutia],
    reference_templates: dict[str, list[Minutia]],
    threshold: float
) -> tuple[str | None, float]:
    """Identify a fingerprint against multiple enrolled templates."""

    if not 0 <= threshold <= 1:
        raise ValueError("Identification threshold must be between 0 and 1.")

    # An empty input or reference collection cannot be identified.
    if not input_template or not reference_templates:
        return None, 0.0

    best_identity = None
    best_score = 0.0

    # Compare the input fingerprint against each reference template.
    for identity, reference_template in reference_templates.items():

        # Ignore reference templates without extracted minutiae.
        if not reference_template:
            continue

        score = compare_templates(
            input_template,
            reference_template
        )

        # Keep the identity with the highest similarity score.
        if best_identity is None or score > best_score:
            best_identity = identity
            best_score = score

    # Report an unknown identity if no valid match reaches the threshold.
    if best_identity is None or best_score < threshold:
        return None, best_score

    return best_identity, best_score
