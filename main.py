import matplotlib.pyplot as plt

from algorithm.preprocessing import load_fingerprint

def main():
        image = load_fingerprint("fingerprint-recognition/dataset/DB1_B/101_1.tif")

        print("Image shape:", image.shape)
        print("Image dtype:", image.dtype)
        print("Pixel range:", image.min(), "-", image.max())

        plt.imshow(image, cmap="gray", vmin=0, vmax=255)
        plt.title("Fingerprint 101_1")
        plt.axis("off")
        plt.show()

if __name__ == "__main__":
        main()
          