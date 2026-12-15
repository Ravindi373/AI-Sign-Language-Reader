# AI Sign Language Reader V3 — hybrid recognition
English-first research prototype for Sri Lankan fingerspelling, using the user's BSL-based alphabet configuration. Verify signs and the static/dynamic classification with a qualified local signer before large-scale collection. The default is 24 static letters and H/J dynamic. No YOLO.

## Start on Windows (CMD)
New users can extract into a new folder. Existing V2 users should read UPGRADE_V3.md first: V3 preserves the V2 raw dataset schema, so compatible V2 data can be reused. Do not mix in older V1 data. Back up your existing project and dataset.

```bat
cd /d "D:\Sign-Language-Reader-v3"
py -3.11 -m venv venv
venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m src.test_camera
```

Use PowerShell activation `.\venv\Scripts\Activate.ps1` if preferred. Use a fresh environment with 64-bit Python 3.11; do not upgrade TensorFlow, Keras, NumPy or protobuf individually. These pins follow the previous Windows working environment plus SHAP. CPU is sufficient for the first experiments.

## Collect
```bat
python -m src.data_collector --mode static
python -m src.data_collector --mode dynamic
```
Enter a sign ID, participant ID (e.g. P001), sample/sequence count. Same person always gets the same ID. Countdown: 5 seconds, P pause/resume, Q quit. Static capture starts automatically after the required hands remain detected for 0.5 s. Dynamic capture: hold the starting pose, then move on MOVE NOW, perform one complete gesture during the 30-frame window, then prepare for the next attempt. Target sampling rate 20 FPS; actual rate depends on camera/processing and may be slower. Check raw AVI clips for complete motion; collection validates hand count, not sign correctness. Vary lighting, orientation, distance and session; do not batch hundreds of near-identical frames. Obtain consent before recording participants (raw images/videos include faces).

Start with 3+ participants covering ALL configured classes in each mode; 10–20 diverse signers is preferable. Start with 100–200 varied static frames and 30–50 independent movement clips per class per participant, then expand based on evaluation. Collect UNKNOWN in both modes (random non-sign hand shapes, transitions and non-sign movements). UNKNOWN accepts any detected hand count; for face false positives the collection face filter is disabled only for UNKNOWN. Negative samples are optional in code but strongly recommended; a closed-set model otherwise predicts a known label for arbitrary input. Empty scenes are rejected before classification. Actual target accuracy is unverified.

## Train
```bat
python -m src.train
python -m src.train --mode static
python -m src.train --mode dynamic
```
Default: Random Forest for static and residual TCN for dynamic, both with the new sign-specific features. English models select a soft rule-fusion weight on validation macro F1 (including zero, the AI-only baseline). Both require every configured class. Train, validation and test are participant-disjoint by default, with all classes in each. If incomplete coverage, console shows per-participant class counts. Collect missing labels instead of renaming participant IDs. For preliminary testing only, use `--demo` which permits sample-based splits when necessary; such metrics may be inflated. Model files and metrics go to models/english/static/rf_sign and models/english/dynamic/tcn_sign. Model save/load is checked for TensorFlow. Each folder has evaluation.json comparing AI-only and hybrid scores, both confusion matrices, and metadata.json recording the selected weight. Closed-set test metrics do not measure the live hold-time/rejection policy. Batch latency is not live FPS.

## Controlled comparison

Compare V2 advanced features against the new sign-specific features as well as the coordinate baseline. Use `--features advanced` and `--features sign` with the same dataset; the default is sign.
```bat
python -m src.train --mode static --features coordinates
python -m src.train --mode dynamic --features coordinates --dynamic-model lstm
python -m src.train --mode dynamic --dynamic-model lstm
python -m src.train --mode dynamic --features coordinates
```
Compare each experiment on the same unchanged dataset using the deterministic split, report accuracy and macro F1 per task, and include independent signer testing. Do not tune on test results repeatedly; collect a separate final holdout cohort after model selection.

## Explainable AI
```bat
python -m src.explain --letter E
python -m src.explain --letter W
```
TreeSHAP provides class-specific mean absolute attributions for Random Forest on up to 128 held-out samples, saved as PNG and JSON. This explains the Random Forest, not the complete hybrid decision or physical sign correctness. V3 also exports rule_audit_<label>.json for the selected class, with separate rule evidence and AI/hybrid scores on held-out samples. TCN SHAP is not implemented.

## Live inference
```bat
python -m src.live_inference
```
The panel shows the AI label, final label, and selected rule weight. Run `python -m src.live_inference --no-rules` to disable the rule stage. S switches static; D switches dynamic (only if trained); click webcam window first. Static sign is added after 4 continuous seconds, final score >= 60%, correct hand count and not UNKNOWN. Dynamic sequence is added after 30 frames, final score >= 75%, correct final hand count and not UNKNOWN; lower both hands briefly to rearm. Static duplicates require release or another accepted letter. SPACE, B, C, Q: space, delete, clear, quit. Scores are not calibrated probabilities of correctness. Thresholds are configurable in src/config.py; disabling them may increase false positives. Face-aware rejection is conservative but can block genuine signs in front of the face; no guarantee of eliminating all false positives. Dynamic is a prompted fixed-window classifier, not automatic movement segmentation; collect UNKNOWN stationary sequences too.

Optional baseline: `python -m src.live_inference --features coordinates --dynamic-model lstm`.
## Features

V3 adds 72 features: finger extension, palm-plane view/orientation, fingertip-specific contact, palm center/edge/web locations, finger spread and projected crossing. Static sign features: 289; dynamic sign features: 586 per frame (30 frames). Rules support all A–Z as soft scores, mirrored across dominant hands. H/J pose cues and S overlap are provisional; TCN handles motion. Cross-hand contact is inferred from projected XY proximity, not actual skin contact; palm front/back cannot always be distinguished. Rules apply to the English alphabet profile only and cannot guarantee higher accuracy.

Raw 128 values: 2 hands x 21 x 3 plus presence masks, stored before normalization, x/y in image-width units and z relative to each hand wrist. Static features: 128 normalized coordinates and masks + 30 joint angles, 20 fingertip distances, 12 palm/orientation vector components, 25 cross-hand XY distances, 2 wrist XY offsets = 217. Dynamic advanced: 217 + 217 frame differences + 4 wrist displacement + 4 wrist velocity = 442 per frame. Motion is in normalized image units per sampled frame, not calibrated physical units. Cross-hand z is not comparable. TCN uses causal dilated residual convolutions (1,2,4,8). Training uses class weights for imbalance.

## Extending to words and Sinhala
This is English-first, not a completed bilingual translator. Copy profiles/custom.example.json to e.g. profiles/english_words.json or profiles/sinhala.json. Ask a signer to verify vocabulary, static/dynamic labels, and hand counts. Use uppercase ASCII IDs, e.g. WATER, and optional output mapping {"WATER":"වතුර"}. Use --profile english_words (or sinhala) on collection, training, explanation and inference. Distinct static and dynamic labels only. The current hand-only models cannot represent every sign involving body/face cues; add pose/face features and retrain when needed. For custom word profiles face filtering defaults off. Unicode output is printed to the terminal while the OpenCV preview is ASCII only. Fully bilingual UI, continuous signing, automatic mode switching and full sentence translation are future work. No trained models, datasets or hardware claims included.

## Tests and Git
```bat
python -m unittest discover -s tests
python -m compileall -q src
git init
git add src tests profiles README.md UPGRADE_V3.md requirements.txt .gitignore app.py dataset/.gitkeep models/.gitkeep
git commit -m "Add Add sign-specific features and hybrid recognition V3"
```
Create a new branch or repository rather than overwriting your previous work. Dataset, trained models and venv are gitignored. The unit tests and synthetic Random Forest training were run in a separate environment. Real webcam, TensorFlow training and SHAP execution require testing on your machine.
