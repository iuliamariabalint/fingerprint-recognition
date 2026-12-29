# Fingerprint Recognition

A fingerprint recognition system based on image processing and minutiae-based geometric matching.

The project supports fingerprint verification (1:1) and identification (1:N). The current implementation focuses on the recognition algorithm, while database integration and a desktop graphical user interface are planned for later development stages.

## Features

The fingerprint recognition pipeline includes:

1. **Image Preprocessing**
   - Grayscale image loading and normalization
   - Region of Interest (ROI) segmentation
   - Ridge orientation and frequency estimation
   - Gabor filtering for ridge enhancement
   - Adaptive binarization and skeletonization

2. **Minutiae Extraction**
   - Ridge ending and bifurcation detection using the Crossing Number method
   - Filtering based on ROI boundaries, proximity, and short ridges
   - Biometric template generation

3. **Fingerprint Matching**
   - Geometric alignment using rotation and translation
   - One-to-one minutiae correspondence based on type, position, and orientation
   - Similarity score calculation
   - Fingerprint verification (1:1)
   - Fingerprint identification (1:N)

## Project Structure

```text
fingerprint-recognition/
├── algorithm/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── minutiae.py
│   ├── template.py
│   └── matching.py
├── dataset/
│   └── DB1_B/
├── evaluation/
│   ├── __init__.py
│   ├── tune_threshold.py
│   ├── evaluate.py
│   └── profile_matching.py
├── tests/
│   ├── __init__.py
│   ├── test_matching.py
│   ├── compare_examples.py
│   └── identify_examples.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

- `algorithm/` contains the fingerprint preprocessing, minutiae extraction, template generation, and matching implementations.
- `evaluation/` contains scripts for threshold tuning, final performance evaluation, and profiling.
- `tests/` contains unit tests and recognition examples.
- `main.py` provides visualizations of the fingerprint processing stages.

## Installation

The project was developed using Python 3.11.

Clone the repository:

```bash
git clone https://github.com/iuliamariabalint/fingerprint-recognition.git
cd fingerprint-recognition
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

The main dependencies are NumPy, OpenCV, scikit-image, and Matplotlib.

## Dataset

The project uses the **FVC2002 DB1_B** fingerprint dataset, containing 80 images corresponding to 10 fingers with 8 impressions each.

The dataset can be downloaded from the official FVC2002 website:

**[Download FVC2002 Dataset](http://bias.csr.unibo.it/fvc2002/download.asp)**

The dataset is not included in the repository.

Place the fingerprint images in the following directory:

```text
dataset/DB1_B/
```

The expected filenames follow the format:

```text
101_1.tif
101_2.tif
...
110_8.tif
```
```

## Usage

Run all commands from the project root directory.

### Fingerprint Processing Visualization

To visualize the preprocessing and minutiae extraction stages:

```bash
python main.py
```

### Recognition Examples

To compare genuine and impostor fingerprint pairs:

```bash
python -m tests.compare_examples
```

To test fingerprint identification against enrolled templates:

```bash
python -m tests.identify_examples
```

### Unit Tests

Run the unit tests:

```bash
python -m unittest discover -s tests -v
```

The matching module includes 18 unit tests covering alignment, minutiae correspondence, similarity scoring, verification, and identification.

### Experimental Evaluation

Run threshold tuning:

```bash
python -m evaluation.tune_threshold
```

Run the final evaluation:

```bash
python -m evaluation.evaluate
```

Profile the geometric matching implementation:

```bash
python -m evaluation.profile_matching
```

## Evaluation Methodology

The dataset is divided according to the following protocol:

- **Enrollment:** Impression 1 of each finger, used to generate reference templates.
- **Threshold tuning:** Impressions 2–4, used to select the verification decision threshold.
- **Final evaluation:** Impressions 5–8, used to measure recognition performance.

Threshold tuning uses 30 genuine and 270 impostor comparisons.

The final evaluation consists of:
- 40 genuine verification comparisons
- 360 impostor verification comparisons
- 40 identification attempts against 10 enrolled templates

The selected verification threshold is **0.095202**.

## Experimental Results

The following results were obtained on the final evaluation set:

| Metric | Result |
|---|---:|
| False Match Rate (FMR) | 1.11% |
| False Non-Match Rate (FNMR) | 10.00% |
| Estimated Equal Error Rate (EER) | 2.50% |
| Rank-1 Identification Accuracy | 97.50% |
| Correct Identifications | 39/40 |
| Average Template Generation Time | 0.0729 s |
| Average Matching Time | 0.4272 s |

FMR and FNMR are calculated using the threshold selected during tuning. EER is estimated separately by finding the operating threshold where the two error rates are closest.

Rank-1 identification accuracy measures whether the correct identity receives the highest similarity score, independently of the verification threshold.

The reported results use a project-specific evaluation protocol rather than the official FVC2002 competition protocol. Execution times may vary depending on the hardware and runtime environment.

## Future Development

The following components are planned for subsequent development stages:

- SQLite database integration for storing enrolled biometric templates and associated identities
- Desktop graphical user interface using CustomTkinter
- Integration of fingerprint enrollment, verification, identification, and identity management into a complete desktop application