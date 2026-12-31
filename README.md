# Fingerprint Recognition

A minutiae-based fingerprint recognition system that supports biometric verification (1:1) and identification (1:N). The project combines image processing and geometric matching with an SQLite database for persistent storage of enrolled fingerprint templates.

**Current stage: O2 — Recognition Algorithm + SQLite Database.** A desktop graphical user interface will be added in a later stage.

## Features

### Fingerprint Recognition (O1)

1. **Image preprocessing**
   - Grayscale image loading and normalization
   - Region of Interest (ROI) segmentation
   - Ridge orientation and frequency estimation
   - Gabor enhancement, adaptive binarization and skeletonization
2. **Minutiae extraction**
   - Ridge ending and bifurcation detection using the Crossing Number method
   - Filtering near ROI boundaries, by proximity and by short ridges
   - Biometric template generation
3. **Geometric matching**
   - Alignment using rotation and translation
   - One-to-one minutiae correspondence based on type, position and orientation
   - Similarity scoring, verification (1:1) and identification (1:N)

### Database Integration (O2)

- SQLite storage of fingerprint templates and associated identity labels
- JSON serialization and deserialization of minutiae templates
- Enrollment of fingerprints from image files
- Verification against a stored fingerprint ID
- Identification against all enrolled templates
- Listing and deletion of enrolled identities
- Automatic database initialization and managed database connections

## Architecture

```text
                  Service Layer
                 /             \
   Recognition Module       Database Module
        (algorithm/)           (database/)
                                  |
                                SQLite
```

The `service/` module coordinates image processing and matching with persistent template storage. The database stores **identity labels and biometric templates**, not the original fingerprint images.

## Project Structure

```text
fingerprint-recognition/
├── algorithm/
│   ├── preprocessing.py
│   ├── minutiae.py
│   ├── template.py
│   └── matching.py
├── database/
│   └── storage.py
├── service/
│   └── fingerprint_service.py
├── data/                 # Local SQLite database (ignored by Git)
├── dataset/
│   └── DB1_B/            # Local FVC2002 images (ignored by Git)
├── evaluation/
│   ├── tune_threshold.py
│   ├── evaluate.py
│   └── profile_matching.py
├── tests/
│   ├── test_matching.py
│   ├── test_storage.py
│   ├── test_service.py
│   ├── compare_examples.py
│   ├── identify_examples.py
│   └── service_examples.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

The `algorithm/`, `database/`, `service/`, `evaluation/` and `tests/` directories are Python packages. `main.py` visualizes fingerprint processing stages.

## Installation

Python **3.11** is recommended.

Clone the repository:

```bash
git clone https://github.com/iuliamariabalint/fingerprint-recognition.git
cd fingerprint-recognition
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The direct dependencies are NumPy, OpenCV, scikit-image and Matplotlib. SQLite support is provided by Python's built-in `sqlite3` module.

## Dataset

The project uses **FVC2002 DB1_B**, containing 80 fingerprint images (10 fingers, 8 impressions per finger).

**[Download the FVC2002 dataset](http://bias.csr.unibo.it/fvc2002/download.asp)**

The dataset is not included in the repository. Place the DB1_B images in `dataset/DB1_B/` with filenames such as:

```text
101_1.tif
101_2.tif
...
110_8.tif
```

## SQLite Database

The database is created automatically at `data/fingerprints.db` when a service operation initializes it. The local database file is excluded from Git.

The `fingerprints` table contains:

| Column | SQLite type | Purpose |
|---|---|---|
| `id` | `INTEGER PRIMARY KEY AUTOINCREMENT` | Unique enrollment ID |
| `name` | `TEXT NOT NULL` | Person name or identity label |
| `template` | `TEXT NOT NULL` | JSON-serialized minutiae template |
| `created_at` | `TEXT NOT NULL` | Enrollment timestamp, generated in UTC |

Each stored minutia contains its `x`, `y`, `theta` and `kind` attributes. Original images and image filenames are not stored in the database.

### Service Layer API

The functions are defined in `service/fingerprint_service.py`:

| Function | Description |
|---|---|
| `enroll_fingerprint(image_path, name)` | Generate a template, store it and return its database ID |
| `verify_fingerprint(image_path, fingerprint_id)` | Return whether the image matches the stored identity, plus its score |
| `identify_fingerprint(image_path)` | Return the best accepted identity ID, name and score |
| `list_enrollments()` | Return the IDs and names of all enrolled identities |
| `delete_enrollment(fingerprint_id)` | Delete an enrollment and return whether it existed |

These functions also accept an optional `db_path` argument for selecting a different SQLite database. Verification and identification use a default decision threshold of **0.095202**.

## Usage

Run commands from the project root, after activating the virtual environment and placing the dataset in the expected directory.

### Fingerprint Processing Visualization

```bash
python main.py
```

### Recognition Examples (O1)

```bash
python -m tests.compare_examples
python -m tests.identify_examples
```

### SQLite Integration Example (O2)

```bash
python -m tests.service_examples
```

This example uses a temporary SQLite database to enroll Finger 101 and Finger 102, verify and identify a fingerprint, list enrollments, delete one enrollment and identify the remaining fingerprint. The temporary database is removed after the example completes.

### Automated Tests

```bash
python -m unittest discover -s tests -v
```

The project includes **34 automated tests** covering geometric matching, SQLite storage and the service layer.

### Experimental Evaluation (O1)

```bash
python -m evaluation.tune_threshold
python -m evaluation.evaluate
python -m evaluation.profile_matching
```

## Evaluation Methodology

The FVC2002 DB1_B dataset is divided as follows:

- **Enrollment:** Impression 1 of each finger, used as the reference template.
- **Threshold tuning:** Impressions 2–4 (30 genuine and 270 impostor comparisons).
- **Final evaluation:** Impressions 5–8 (40 genuine and 360 impostor comparisons, plus 40 identification attempts against 10 enrolled templates).

The decision threshold selected during tuning is **0.095202**.

## Experimental Results

The recognition algorithm (O1) achieved the following results on the final evaluation set:

| Metric | Result |
|---|---:|
| False Match Rate (FMR) | 1.11% |
| False Non-Match Rate (FNMR) | 10.00% |
| Estimated Equal Error Rate (EER) | 2.50% |
| Rank-1 Identification Accuracy | 97.50% |
| Correct Identifications | 39/40 |
| Average Template Generation Time | 0.0729 s |
| Average Matching Time | 0.4272 s |

FMR and FNMR use the fixed threshold selected during tuning. EER is estimated separately at the operating threshold where these error rates are closest. Rank-1 accuracy measures whether the correct identity has the highest score, independently of threshold-based rejection.

The O2 SQLite integration was additionally checked using a real-image end-to-end example and automated tests. The numerical recognition results above refer to the **O1 evaluation**, not to a separate database performance benchmark.

These results use a project-specific protocol rather than the official FVC2002 competition protocol. Execution times may vary depending on hardware and runtime conditions.

## Future Development

- Desktop graphical user interface using CustomTkinter (O3)
- Complete desktop application integrating fingerprint enrollment, verification, identification and identity management (O4)

This is a development-stage academic project; database encryption and access-control mechanisms are not implemented in the current version.
