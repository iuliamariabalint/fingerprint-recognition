
from pathlib import Path
from time import perf_counter

import numpy as np

from algorithm.preprocessing import load_fingerprint
from algorithm.template import generate_template
from algorithm.matching import compare_templates
from evaluation.tune_threshold import calculate_error_rates


DATASET_DIR = Path("dataset/DB1_B")
FINGERS = range(101, 111)
TEST_IMPRESSIONS = range(5, 9)

# Decision threshold selected using impressions 2-4.
THRESHOLD = 0.095202


def estimate_eer(
    genuine_scores: list[float],
    impostor_scores: list[float]
) -> tuple[float, float]:
    """Estimate EER by varying the decision threshold."""

    # Test the observed similarity scores and their midpoints.
    scores = sorted(set(genuine_scores + impostor_scores))
    thresholds = [0.0, 1.0]

    thresholds.extend(scores)

    for i in range(len(scores) - 1):
        thresholds.append((scores[i] + scores[i + 1]) / 2)

    best_difference = float("inf")
    best_eer = 1.0
    best_threshold = 0.0

    # Find the threshold where FMR and FNMR are closest.
    for threshold in thresholds:
        fmr, fnmr = calculate_error_rates(
            genuine_scores,
            impostor_scores,
            threshold
        )

        difference = abs(fmr - fnmr)

        if difference < best_difference:
            best_difference = difference
            best_eer = (fmr + fnmr) / 2
            best_threshold = threshold

    return best_eer, best_threshold


def main():
    reference_templates = {}
    genuine_scores = []
    impostor_scores = []

    template_times = []
    matching_times = []

    correct_identifications = 0
    total_identifications = 0

    # Generate one enrollment template for each finger.
    for finger in FINGERS:
        image_path = DATASET_DIR / f"{finger}_1.tif"
        image = load_fingerprint(image_path)

        start = perf_counter()
        reference_templates[finger] = generate_template(image)
        template_times.append(perf_counter() - start)

    # Evaluate using only impressions 5-8.
    for finger in FINGERS:
        for impression in TEST_IMPRESSIONS:
            image_path = DATASET_DIR / f"{finger}_{impression}.tif"
            image = load_fingerprint(image_path)

            # Measure template generation time.
            start = perf_counter()
            input_template = generate_template(image)
            template_times.append(perf_counter() - start)

            identification_scores = {}

            # Compare the input against all enrolled templates.
            for reference_finger, reference_template in reference_templates.items():

                # Measure the time required for geometric matching.
                start = perf_counter()
                score = compare_templates(
                    input_template,
                    reference_template
                )
                matching_times.append(perf_counter() - start)

                identification_scores[reference_finger] = score

                # Separate genuine and impostor comparisons.
                if finger == reference_finger:
                    genuine_scores.append(score)
                else:
                    impostor_scores.append(score)

            # Rank-1: check whether the highest-scoring finger is correct.
            predicted_finger = max(
                identification_scores,
                key=identification_scores.get
            )

            if predicted_finger == finger:
                correct_identifications += 1

            total_identifications += 1

        print(f"Evaluated finger {finger}", flush=True)

    # Calculate verification errors at the fixed tuning threshold.
    fmr, fnmr = calculate_error_rates(
        genuine_scores,
        impostor_scores,
        THRESHOLD
    )

    # Estimate EER for reporting, without changing the fixed threshold.
    eer, eer_threshold = estimate_eer(
        genuine_scores,
        impostor_scores
    )

    # Calculate rank-1 identification accuracy.
    rank1_accuracy = (
        correct_identifications / total_identifications
    )

    # Calculate average processing times.
    avg_template_time = np.mean(template_times)
    avg_matching_time = np.mean(matching_times)

    print("\n--- Final Evaluation Results ---")
    print("Genuine comparisons:", len(genuine_scores))
    print("Impostor comparisons:", len(impostor_scores))
    print("Identification attempts:", total_identifications)

    print(f"\nFixed threshold: {THRESHOLD:.6f}")
    print(f"FMR: {fmr:.4f} ({fmr * 100:.2f}%)")
    print(f"FNMR: {fnmr:.4f} ({fnmr * 100:.2f}%)")
    print(f"Estimated EER: {eer:.4f} ({eer * 100:.2f}%)")
    print(f"EER operating threshold: {eer_threshold:.6f}")

    print(
        f"\nRank-1 identification accuracy: "
        f"{rank1_accuracy:.4f} ({rank1_accuracy * 100:.2f}%)"
    )
    print(
        f"Correct identifications: "
        f"{correct_identifications}/{total_identifications}"
    )

    print(f"\nAverage template generation time: {avg_template_time:.4f} s")
    print(f"Average matching time: {avg_matching_time:.4f} s")


if __name__ == "__main__":
    main()
