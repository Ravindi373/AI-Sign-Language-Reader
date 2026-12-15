# Upgrade your existing V2 project

V3 builds on the original Sign-Language-Reader-v2 ZIP. It does not include your
local changes, camera recordings, trained models or virtual environment.

## What to replace

1. Back up your existing project (including dataset, models, and any local edits).
2. Extract the ZIP somewhere separate. Open the extracted `Sign-Language-Reader-v3/src`.
3. Copy these eight files into your existing `D:\Sign-Language-Reader\src`:

   - gesture_rules.py (new)
   - rule_based_recognition.py (new)
   - features.py
   - train.py
   - live_inference.py
   - predict.py (actual camera loop and fusion)
   - config.py
   - explain.py

4. Keep your existing dataset, profiles, models and virtual environment. Optionally
   copy the updated README, UPGRADE_V3.md and tests/test_rules.py as documentation
   and a test suite. If you modified V2 tracking or configuration, compare changes
   before replacing files. V3 intentionally keeps V2 hand tracking and collection unchanged.

V2 data can be reused only if it has the original V2 raw schema marker and shape
(128-value static vectors, 30 x 128 dynamic sequences). Do not rename or fabricate
a marker for older data. V3 extracts features from the V2 raw data at training and
inference. Trained V2 advanced models cannot be used with V3 sign features, so
retrain. Old baseline models remain in their own directories.

## Commands (Windows CMD)

```bat
cd /d "D:\Sign-Language-Reader"
venv\Scripts\activate.bat
python -m unittest discover -s tests
```

If you have only one participant and all 24 configured static letters, preliminary
static testing:

```bat
python -m src.train --mode static --demo
python -m src.live_inference
python -m src.explain --letter E
```

For further collection:

```bat
python -m src.data_collector
```

The common command below trains both static and dynamic (requires both datasets).
For a one-participant demo with both complete datasets, use `--demo`. For a
research evaluation, collect all classes from at least 3 distinct participants
(including UNKNOWN if used), then leave off `--demo`.

```bat
python -m src.train
python -m src.live_inference
python -m src.explain --letter E
```

If dynamic has not yet been collected, train static only with `--mode static`.
If the sample-based demo split is used, reported scores may be inflated by data
leakage from similar frames. Do not report them as independent-signer accuracy.

## What changed

- 24 static letters: Random Forest with normalized landmarks, V2 advanced
  features and 72 new numerical geometry features (289 total).
- H/J: TCN with 30 x 586 inputs, combining pose and motion. The H/J rule scores
  use pose cues only; verify the actual movement with a qualified local signer.
- A/E/I/O/U: index-to-thumb/index/middle/ring/little contact distances.
- L/M/N/R/T/V: palm contact, number of extended fingers, curved index, spacing.
- All A–Z: approximate soft geometry rules based on the user's reference.
  Both left- and right-dominant configurations are considered.
- Rule evidence can only re-rank plausible AI candidates. Validation selects
  the weight, and may select 0. UNKNOWN predictions are respected. Contact
  features infer projected proximity and do not measure real touch.
- SHAP: explains the RF contributions including the named new features; a
  separate rule audit compares pure AI and hybrid scores. No TCN SHAP.

## Compare results

Use the same dataset and participant splits for these comparisons:

```bat
python -m src.train --mode static --features advanced
python -m src.train --mode static --features sign
python -m src.live_inference --features advanced
python -m src.live_inference --no-rules
```

Add `--demo` to training ONLY for preliminary testing with inadequate participants.
In models/english/static/rf_sign/evaluation.json, compare ai_only_macro_f1 with
macro_f1. Similar dynamic outputs are in models/english/dynamic/tcn_sign.
If weight is 0 the hand rules did not improve validation macro F1, so the model
uses AI alone (with the sign-specific features). No guarantee of improvement.
Do not change rule thresholds or repeatedly tune against the final test set.
For meaningful comparison use a separate unseen signer cohort and live rejection
tests; record recognition errors and elapsed time.

Live: S = static, D = dynamic, Q = quit; 4-second static confirmation. Dynamic
uses the existing fixed 30-frame recording, not a 4-second static hold. Do not
set confidence thresholds to zero to work around false positives.

For Sinhala and word profiles, collect and train separately. English alphabet
rules are not applied to those profiles. Sinhala and body/face-based signs need
their own verified data and features.
