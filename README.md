# AI Sign Language Reader

A Python prototype for Sri Lankan Sign Language English fingerspelling, with Sinhala support planned. Uses MediaPipe two-hand landmarks, Random Forest for static signs and LSTM for dynamic signs.

## Setup (Windows, Python 3.11)

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run in order

```bash
python src/test_camera.py
python src/collect_static.py
python src/collect_dynamic.py
python src/train_static.py
python src/train_dynamic.py
python app.py
```

Static letters: A B C D E F G I K L M N O P Q R S T U V W X. Dynamic: H J Y Z. This classification is provisional, based on the supplied chart; verify with a qualified signer. C is treated as single-handed. Collect each letter from multiple participants, using consistent participant IDs across classes. Static collection: S starts/pauses. Dynamic collection: R records one 30-frame sequence. Q exits. Raw images/videos and NumPy features are saved locally. Obtain participant consent before recording or sharing data.

Training uses participant-disjoint splits; dynamic training requires at least three participants and all classes in each split. More diverse participants are strongly recommended. Existing image-only datasets need a separate preprocessing pipeline.

## Reader controls

S: static mode; D: dynamic mode; A: append predicted letter; Space: add space; B: delete; C: clear; Q: exit. Either trained model can be used independently.

## Limitations

Prototype only; no trained models or datasets included. Camera and dependency installation have not been tested in the target environment. Manual mode switching and letter confirmation are intentional. Confidence threshold is provisional and does not reliably reject unknown gestures. Shared per-frame normalization can remove global motion; dynamic features may need improvement. Sinhala recognition, automatic segmentation and continuous translation are future work. Dataset and model files are excluded from Git by default.
