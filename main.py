
import matplotlib.pyplot as plt

from algorithm.preprocessing import load_fingerprint, normalize_fingerprint



def main():
    # Load and normalize a fingerprint from FVC2002 DB1_B.
    image = load_fingerprint("fingerprint-recognition/dataset/DB1_B/101_1.tif")
    normalized = normalize_fingerprint(image)

    # Compare intensity statistics before and after normalization.
    print("Original mean:", image.mean())
    print("Original std:", image.std())
    print("Normalized mean:", normalized.mean())
    print("Normalized std:", normalized.std())

    # Display both images to visualize the effect of normalization.
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original image")

    axes[1].imshow(normalized, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Normalized image")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
