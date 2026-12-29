
from algorithm.preprocessing import load_fingerprint
from algorithm.template import generate_template
from algorithm.matching import compare_templates


def main():
    # Generate the enrolled reference template.
    reference_image = load_fingerprint("dataset/DB1_B/101_1.tif")
    reference_template = generate_template(reference_image)

    # Generate a template from another impression of the same finger.
    genuine_image = load_fingerprint("dataset/DB1_B/101_5.tif")
    genuine_template = generate_template(genuine_image)

    # Generate a template from a different finger.
    impostor_image = load_fingerprint("dataset/DB1_B/102_1.tif")
    impostor_template = generate_template(impostor_image)

    # Compare each input template against the reference.
    genuine_score = compare_templates(
        genuine_template, reference_template
    )

    impostor_score = compare_templates(
        impostor_template, reference_template
    )

    # Display the template sizes and similarity scores.
    print("Reference minutiae:", len(reference_template))
    print("Genuine minutiae:", len(genuine_template))
    print("Impostor minutiae:", len(impostor_template))

    print(f"\nGenuine score: {genuine_score:.4f}")
    print(f"Impostor score: {impostor_score:.4f}")


if __name__ == "__main__":
    main()
