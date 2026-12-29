
import matplotlib.pyplot as plt
import numpy as np

from algorithm.preprocessing import (
load_fingerprint, 
	normalize_fingerprint, 
	segment_fingerprint,
	estimate_ridge_orientation,
	estimate_ridge_frequency,
	enhance_fingerprint,
	binarize_fingerprint,
	skeletonize_fingerprint
)
from algorithm.minutiae import (
    extract_minutiae,
    filter_minutiae_by_roi,
    filter_minutiae_by_proximity,
    filter_minutiae_by_short_ridges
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

	# Estimate the local orientation of fingerprint ridges.
	orientation = estimate_ridge_orientation(normalized)

	# Estimate local ridge frequency using the orientation and ROI mask.
	frequency = estimate_ridge_frequency(
			normalized, roi_mask, orientation
	)

	# Enhance fingerprint ridges using adaptive Gabor filtering.
	enhanced = enhance_fingerprint(
		normalized, roi_mask, orientation, frequency
	)

	# Convert the enhanced fingerprint into a binary ridge map.
	binary = binarize_fingerprint(enhanced, roi_mask)

	# Thin the binary fingerprint ridges to one-pixel-wide lines.
	skeleton = skeletonize_fingerprint(binary, roi_mask)

	# Extract ridge endings and bifurcations from the skeleton.
	minutiae = extract_minutiae(skeleton, orientation)

	# Separate the detected minutiae by type.
	endings = [m for m in minutiae if m.kind == "ending"]
	bifurcations = [m for m in minutiae if m.kind == "bifurcation"]

	# Remove minutiae located too close to the ROI boundary.
	filtered_minutiae = filter_minutiae_by_roi(
		minutiae, roi_mask
	)

	# Remove redundant minutiae located too close to each other.
	proximity_filtered_minutiae = filter_minutiae_by_proximity(
		filtered_minutiae,
		min_distance=8.0
	)

	# Remove ridge endings associated with short ridge fragments.
	short_ridge_filtered_minutiae = filter_minutiae_by_short_ridges(
		proximity_filtered_minutiae,
		skeleton,
		min_length=12.0
	)

	print("Raw minutiae:", len(minutiae))
	print("ROI-filtered minutiae:", len(filtered_minutiae))
	print("Proximity-filtered minutiae:", len(proximity_filtered_minutiae))
	print("Short-ridge-filtered minutiae:", len(short_ridge_filtered_minutiae))
	print("Removed by short ridge filtering:",len(proximity_filtered_minutiae) - len(short_ridge_filtered_minutiae))

	# Display the intermediate preprocessing results.
	fig, axes = plt.subplots(3, 3, figsize=(15, 14))
	axes = axes.ravel()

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

	# Visualize local ridge orientations over the normalized image.
	axes[4].imshow(normalized, cmap="gray", vmin=0, vmax=255)
	axes[4].set_title("Local Ridge Orientation")

	height, width = normalized.shape

	# Draw orientation lines every 16 pixels inside the fingerprint ROI.
	for y in range(8, height, 16):
		for x in range(8, width, 16):
			if roi_mask[y, x] > 0:
				angle = orientation[y, x]

				dx = 6 * np.cos(angle)
				dy = 6 * np.sin(angle)

				axes[4].plot(
					[x - dx, x + dx],
					[y - dy, y + dy],
					color="red",
					linewidth=1
				)

	# Display the local ridge frequency in the sixth subplot.
	axes[5].imshow(normalized, cmap="gray", vmin=0, vmax=255)

	# Hide regions where the frequency could not be estimated.
	frequency_display = np.ma.masked_where(
		(roi_mask == 0) | (frequency == 0),
		frequency
	)

	frequency_plot = axes[5].imshow(
		frequency_display,
		cmap="viridis",
		vmin=1 / 18,
		vmax=1 / 5,
		alpha=0.8
	)

	axes[5].set_title("Local Ridge Frequency")

	fig.colorbar(
		frequency_plot,
		ax=axes[5],
		fraction=0.046,
		pad=0.04
	)
	# Display the fingerprint after Gabor enhancement.
	axes[6].imshow(enhanced, cmap="gray", vmin=0, vmax=255)
	axes[6].set_title("Gabor Enhanced Image")

	# Display the binarized fingerprint with white ridges on a black background.
	axes[7].imshow(binary, cmap="gray", vmin=0, vmax=255)
	axes[7].set_title("Binarized Fingerprint")

	# Display the skeletonized fingerprint.
	axes[8].imshow(
		skeleton,
		cmap="gray",
		vmin=0,
		vmax=255,
		interpolation="nearest"
	)
	axes[8].set_title("Skeletonized Fingerprint")

	for ax in axes:
			ax.axis("off")

	plt.tight_layout()

	# Compare minutiae before and after each filtering stage.
	fig2, axes2 = plt.subplots(2, 2, figsize=(14, 12))
	axes2 = axes2.ravel()

	results = [
		(minutiae, "Raw Minutiae"),
		(filtered_minutiae, "ROI-Filtered Minutiae"),
		(proximity_filtered_minutiae, "Proximity-Filtered Minutiae"),
		(short_ridge_filtered_minutiae, "Short-Ridge-Filtered Minutiae")
	]

	for ax, (points, title) in zip(axes2, results):
		# Display the skeletonized fingerprint.
		ax.imshow(
			skeleton,
			cmap="gray",
			vmin=0,
			vmax=255,
			interpolation="nearest"
		)

		# Separate ridge endings and bifurcations.
		endings = [m for m in points if m.kind == "ending"]
		bifurcations = [m for m in points if m.kind == "bifurcation"]

		# Mark ridge endings with red circles.
		ax.scatter(
			[m.x for m in endings],
			[m.y for m in endings],
			color="red",
			s=18,
			label="Ridge Endings"
		)

		# Mark bifurcations with blue circles.
		ax.scatter(
			[m.x for m in bifurcations],
			[m.y for m in bifurcations],
			color="deepskyblue",
			s=18,
			label="Ridge Bifurcations"
		)

		ax.set_title(f"{title} ({len(points)})")
		ax.legend(loc="lower left")
		ax.axis("off")

	fig2.tight_layout()
	plt.show()

if __name__ == "__main__":
	main()
