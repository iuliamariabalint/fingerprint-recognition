
from pathlib import Path

from algorithm.preprocessing import load_fingerprint
from algorithm.template import generate_template
from algorithm.matching import compare_templates


DATASET_DIR = Path("dataset/DB1_B")
FINGERS = range(101, 111)
TUNING_IMPRESSIONS = range(2, 5)


def calculate_error_rates(
    genuine_scores: list[float],
    impostor_scores: list[float],
    threshold: float
) -> tuple[float, float]:
    """Calculate FMR and FNMR for a given decision threshold."""

    # FMR: proportion of impostor comparisons incorrectly accepted.
    fmr = sum(
        score >= threshold for score in impostor_scores
    ) / len(impostor_scores)

    # FNMR: proportion of genuine comparisons incorrectly rejected.
    fnmr = sum(
        score < threshold for score in genuine_scores
    ) / len(genuine_scores)

    return fmr, fnmr


def select_threshold(
    genuine_scores: list[float],
    impostor_scores: list[float]
) -> tuple[float, float, float]:
    """Select a threshold minimizing the average verification error."""

    # Collect all distinct similarity scores.
    scores = sorted(set(genuine_scores + impostor_scores))

    # Test thresholds between consecutive scores, including the extremes.
    thresholds = [0.0, 1.0]

    for i in range(len(scores) - 1):
        thresholds.append((scores[i] + scores[i + 1]) / 2)

    best_threshold = 0.0
    best_fmr = 1.0
    best_fnmr = 1.0
    best_error = float("inf")
    best_difference = float("inf")

    for threshold in thresholds:
        fmr, fnmr = calculate_error_rates(
            genuine_scores,
            impostor_scores,
            threshold
        )

        # Minimize balanced error, then the difference between error rates.
        error = (fmr + fnmr) / 2
        difference = abs(fmr - fnmr)

        if (
            error < best_error
            or (error == best_error and difference < best_difference)
        ):
            best_threshold = threshold
            best_fmr = fmr
            best_fnmr = fnmr
            best_error = error
            best_difference = difference

    return best_threshold, best_fmr, best_fnmr


def main():
    # Generate enrollment templates from the first impression of each finger.
    reference_templates = {}

    for finger in FINGERS:
        image_path = DATASET_DIR / f"{finger}_1.tif"
        image = load_fingerprint(image_path)
        reference_templates[finger] = generate_template(image)

    genuine_scores = []
    impostor_scores = []

    # Use impressions 2-4 exclusively for parameter selection.
    for finger in FINGERS:
        for impression in TUNING_IMPRESSIONS:
            image_path = DATASET_DIR / f"{finger}_{impression}.tif"

            # Generate the input template only once per test impression.
            image = load_fingerprint(image_path)
            input_template = generate_template(image)

            # Compare the input against all ten enrolled templates.
            for reference_finger, reference_template in reference_templates.items():
                score = compare_templates(
                    input_template,
                    reference_template
                )

                if finger == reference_finger:
                    genuine_scores.append(score)
                else:
                    impostor_scores.append(score)

        print(f"Processed finger {finger}", flush=True)

    # Select the decision threshold using only the tuning scores.
    threshold, fmr, fnmr = select_threshold(
        genuine_scores,
        impostor_scores
    )

    print("\n--- Threshold Selection Results ---")
    print("Genuine comparisons:", len(genuine_scores))
    print("Impostor comparisons:", len(impostor_scores))
    print(f"Selected threshold: {threshold:.6f}")
    print(f"Tuning FMR: {fmr:.4f}")
    print(f"Tuning FNMR: {fnmr:.4f}")


if __name__ == "__main__":
    main()
