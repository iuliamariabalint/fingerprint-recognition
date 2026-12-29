
import matplotlib.pyplot as plt
import numpy as np
from algorithm.preprocessing import (
    load_fingerprint, 
    normalize_fingerprint, 
    segment_fingerprint
)



def main():
    # Load and normalize a fingerprint from FVC2002 DB1_B.
    image = load_fingerprint("fingerprint-recognition/dataset/DB1_B/102_1.tif")
    normalized = normalize_fingerprint(image)

    # Generate the binary mask of the fingerprint region.
    roi_mask = segment_fingerprint(normalized)

    # Preserve the fingerprint region and replace the background with white.
    segmented = np.where(
        roi_mask > 0, normalized, 255
    ).astype(np.uint8)

    # Display the results of each preprocessing stage.
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    images = [image, normalized, roi_mask, segmented]
    titles = [
        "Original Image",
        "Normalized Image",
        "ROI Mask",
        "Segmented Fingerprint"
    ]

    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
