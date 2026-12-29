
import cProfile
import pstats
from time import perf_counter

from algorithm.preprocessing import load_fingerprint
from algorithm.template import generate_template
from algorithm.matching import compare_templates


def main():
    # Generate templates using enrollment and tuning impressions.
    reference_image = load_fingerprint("dataset/DB1_B/101_1.tif")
    input_image = load_fingerprint("dataset/DB1_B/101_2.tif")

    reference_template = generate_template(reference_image)
    input_template = generate_template(input_image)

    print("Reference minutiae:", len(reference_template))
    print("Input minutiae:", len(input_template))

    # Profile only geometric matching, excluding template generation.
    profiler = cProfile.Profile()

    start = perf_counter()
    profiler.enable()

    score = compare_templates(input_template, reference_template)

    profiler.disable()
    elapsed = perf_counter() - start

    print(f"\nSimilarity score: {score:.4f}")
    print(f"Matching time: {elapsed:.4f} s")

    # Display the functions consuming the most execution time.
    print("\n--- Matching Performance Profile ---")

    stats = pstats.Stats(profiler)
    stats.strip_dirs()
    stats.sort_stats("cumtime")
    stats.print_stats(15)


if __name__ == "__main__":
    main()
