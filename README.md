# AI Sign Language Reader — V3

**Real-time hybrid fingerspelling recognition using computer vision, machine learning, deep learning and Explainable AI.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Tracking-0097A7) ![TensorFlow](https://img.shields.io/badge/TensorFlow-TCN-FF6F00?logo=tensorflow) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Random%20Forest-F7931E) ![SHAP](https://img.shields.io/badge/XAI-SHAP-7952B3)

## Project Overview

AI Sign Language Reader is an English-first research prototype for Sri Lankan fingerspelling using a configurable BSL-based alphabet. It converts webcam hand gestures into text by combining learned predictions with predefined A–Z gesture geometry. Static signs are classified using Random Forest, while dynamic signs are classified using a Temporal Convolutional Network (TCN).

The objective is to improve discrimination between visually similar signs through sign-specific features and soft rule-based evidence, and to evaluate whether these additions improve recognition on unseen signers.

## Key Features

- Real-time one- and two-hand landmark tracking with MediaPipe and OpenCV.
- Static and dynamic alphabet recognition (24 static letters and H/J dynamic in the default profile).
- Advanced feature engineering: coordinates, joint angles, finger extension, orientation, contact distances, palm geometry and motion.
- Hybrid AI and A–Z rule-based recognition with validation-selected fusion weights.
- Automatic character accumulation, space, deletion and text clearing.
- Confidence and hand-count checks, optional UNKNOWN class and face-aware rejection.
- SHAP explanations for Random Forest and separate rule audit reports.
- Participant-disjoint evaluation and configurable vocabulary profiles.

## System Architecture

```mermaid
flowchart TD
    A[Webcam / OpenCV] --> B[MediaPipe hand tracking]
    B --> C[Raw landmarks and hand presence masks]
    C --> D[Advanced sign-specific feature extraction]
    C --> G[A-Z geometric gesture rules]
    D --> E[Static: Random Forest]
    D --> F[Dynamic: TCN - 30 frames]
    E --> H[AI prediction scores]
    F --> H
    G --> I[Soft rule fusion]
    H --> I
    I --> J[Confidence and hand-count validation]
    J --> K[Recognized character]
    K --> L[Text output]
    E -. Offline explanation .-> M[TreeSHAP reports]
    G -. Offline audit .-> N[Rule evidence reports]
```

### Training pipeline

```mermaid
flowchart LR
    A[Labelled gesture collection] --> B[Raw landmark dataset]
    B --> C[Feature extraction]
    C --> D[Participant-disjoint split]
    D --> E[Model training]
    E --> F[Validation and rule weight selection]
    F --> G[Held-out evaluation]
    G --> H[Saved models and reports]
```

### Recognition models

| Component | Input | Purpose |
|---|---|---|
| Random Forest | 289 features per static frame | Classify hand shape and finger positions |
| TCN | 30 × 586 features | Learn temporal movement patterns with causal dilated residual convolutions |
| Rule-based recognition | Hand geometry and contact cues | Supply soft evidence for A–Z classification |
| SHAP | Random Forest features | Explain feature contributions offline |

### Feature engineering

| Representation | Static | Dynamic (per frame) |
|---|---:|---:|
| Advanced (V2) | 217 | 442 |
| Sign-specific (V3) | 289 | 586 |

Raw data stores 128 values: two hands × 21 landmarks × 3 coordinates, plus two presence masks. V3 adds 72 static features for finger extension, palm orientation, fingertip contact, palm locations, spread and projected crossing. Dynamic features also include frame differences and wrist motion.

For example, A, E, I, O and U are distinguished using the proximity of the dominant index fingertip to the other hand's thumb, index, middle, ring and little fingertips respectively. Contact is estimated from projected geometry, not directly measured.

## Technology Stack

| Technology | Role |
|---|---|
| Python 3.11 (64-bit) | Development environment |
| OpenCV | Camera capture and live interface |
| MediaPipe | Hand landmark extraction |
| NumPy | Numerical feature processing |
| Scikit-learn | Random Forest and evaluation |
| TensorFlow / Keras | TCN and LSTM baseline |
| SHAP | Explainable AI |
| Git / GitHub | Version control |

## Repository Structure

```text
AI-Sign-Language-Reader/
├── dataset/
│   └── english/
│       ├── static/                 # Static samples (local)
│       ├── dynamic/                # Motion sequences (local)
│       └── words/                  # Reserved word dataset directory
├── models/
│   └── english/                    # Generated models and reports
├── profiles/
│   ├── english.json                # Default alphabet configuration
│   └── custom.example.json         # Custom vocabulary template
├── src/
│   ├── __init__.py
│   ├── camera.py                   # Camera utilities
│   ├── config.py                   # Settings and thresholds
│   ├── data_collector.py           # Labelled gesture collection
│   ├── explain.py                  # SHAP and rule audits
│   ├── features.py                 # Feature engineering
│   ├── gesture_rules.py            # A–Z gesture definitions
│   ├── hand_tracking.py            # MediaPipe tracking
│   ├── live_inference.py           # Live recognition entry point
│   ├── models.py                   # Neural network architectures
│   ├── predict.py                  # Prediction and text output
│   ├── rule_based_recognition.py   # Geometry scoring and fusion
│   ├── test_camera.py              # Camera diagnostics
│   ├── train.py                    # Model training and evaluation
│   └── training_data.py            # Dataset loading and splitting
├── tests/
│   ├── test_pipeline.py
│   └── test_rules.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

Datasets and trained model artifacts are kept locally and are not distributed with the repository. The tree shows the current GitHub layout, with comments indicating local/generated content.

## How to Run Locally

### 1. Prerequisites

- Python 3.11 (64-bit), Git, webcam and VS Code.
- Windows PowerShell commands below; run from the repository root.
- CPU is sufficient for initial experiments.

### 2. Clone the repository

```powershell
git clone https://github.com/Ravindi373/AI-Sign-Language-Reader.git
cd AI-Sign-Language-Reader
code .
```

If you already cloned the repository, open the existing folder instead.

### 3. Create and activate a virtual environment

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

For Windows CMD, use `venv\Scripts\activate.bat` instead.

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Use the pinned dependencies; avoid independently upgrading TensorFlow, Keras, NumPy or protobuf.

### 5. Test the webcam

```powershell
python -m src.test_camera
```

### 6. Collect gesture data

```powershell
python -m src.data_collector
```

Alternatively, select the collection mode explicitly:

```powershell
python -m src.data_collector --mode static
python -m src.data_collector --mode dynamic
```

Enter the sign label, participant ID and sample count. Use the same ID for the same person. Follow the countdown and movement prompts. Press P to pause/resume and Q to quit.

Collect every configured class from at least three different participants; 10–20 diverse signers is preferable. Start with 100–200 varied static samples and 30–50 independent dynamic clips per class per participant. Include UNKNOWN gestures in both modes to help reject non-signs. Obtain consent before recording and keep raw images and videos private.

### 7. Train the models

For a preliminary experiment with one participant:

```powershell
python -m src.train --demo
```

For participant-independent evaluation, after collecting complete datasets from at least three people:

```powershell
python -m src.train
```

To train only one model:

```powershell
python -m src.train --mode static --demo
python -m src.train --mode dynamic --demo
```

Remove `--demo` when sufficient participant coverage is available. Both-mode training requires complete static and dynamic datasets. Demo results may overestimate performance on unseen people.

Default model output directories:

- `models/english/static/rf_sign/`
- `models/english/dynamic/tcn_sign/`

### 8. Start live recognition

```powershell
python -m src.live_inference
```

| Key | Action |
|---|---|
| S | Static mode |
| D | Dynamic mode (requires trained model) |
| Space | Insert space |
| B | Delete last character |
| C | Clear text |
| Q | Quit |

Click the camera window before using keyboard controls. The documented default policy accepts a stable static sign after four seconds with a score of at least 60%; dynamic recognition uses a 30-frame window and a score of at least 75%. Correct hand count and non-UNKNOWN output are also required. Lower both hands briefly to rearm dynamic recognition. Thresholds can be adjusted in `src/config.py`; scores are not calibrated probabilities.

### 9. Generate Explainable AI reports

```powershell
python -m src.explain --letter E
```

Replace E with another trained static letter. TreeSHAP generates class-specific feature attribution plots and JSON reports. The separate rule audit records rule evidence and AI/hybrid scores. TCN SHAP is not implemented.

## Model Evaluation and Research Contribution

The system saves evaluation metrics, confusion matrices and metadata, including the selected rule weight. Compare coordinate-only, advanced and sign-specific features on the same participant splits. Compare LSTM against TCN and AI-only against hybrid recognition.

```powershell
python -m src.train --mode static --features coordinates
python -m src.train --mode static --features advanced
python -m src.train --mode static --features sign
python -m src.train --mode dynamic --dynamic-model lstm
python -m src.train --mode dynamic
python -m src.live_inference --no-rules
```

Use accuracy, macro F1, per-class precision/recall, confusion matrices and independently measured live latency. Rule fusion is selected on validation macro F1, including a zero-weight AI-only option. Do not tune repeatedly on test data. No verified real-world accuracy improvement is claimed here.

## Testing

```powershell
python -m unittest discover -s tests
python -m compileall -q src
```

## Limitations and Future Work

- Verify the configured alphabet and H/J movement and S overlap with a qualified local signer.
- Occlusion and palm front/back ambiguity can affect landmark geometry; face-aware filtering can reject genuine signs near the face.
- Dynamic recognition uses fixed windows, not automatic continuous sign segmentation.
- Custom profiles provide a path toward isolated word and Sinhala recognition; these are not completed bilingual translation features.
- Future work includes broader signer evaluation, continuous signing, automatic mode selection and additional body/face cues.

## Repository

[AI-Sign-Language-Reader on GitHub](https://github.com/Ravindi373/AI-Sign-Language-Reader)
