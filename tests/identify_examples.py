
from algorithm.preprocessing import load_fingerprint
from algorithm.template import generate_template
from algorithm.matching import identify_template


THRESHOLD = 0.095202


def main():
    reference_templates = {}

    # Generate one enrolled template for each of the ten fingers.
    for finger in range(101, 111):
        image = load_fingerprint(
            f"dataset/DB1_B/{finger}_1.tif"
        )

        reference_templates[str(finger)] = generate_template(image)

    print("Enrolled fingerprints:", len(reference_templates))

    # Test identification using impressions reserved for tuning.
    for finger in (101, 102):
        image = load_fingerprint(
            f"dataset/DB1_B/{finger}_2.tif"
        )
        input_template = generate_template(image)

        # Search for the most similar enrolled fingerprint.
        identity, score = identify_template(
            input_template,
            reference_templates,
            threshold=THRESHOLD
        )

        print(f"\nInput fingerprint: {finger}_2")
        print(f"Expected identity: {finger}")
        print(f"Identified identity: {identity}")
        print(f"Similarity score: {score:.4f}")
        print(f"Correct identification: {identity == str(finger)}")


if __name__ == "__main__":
    main()
