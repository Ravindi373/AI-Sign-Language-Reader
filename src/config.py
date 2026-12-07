from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'dataset' / 'english'
STATIC_DIR = DATA_DIR / 'static'
DYNAMIC_DIR = DATA_DIR / 'dynamic'
UNKNOWN_DIR = DATA_DIR / 'unknown'
MODEL_DIR = BASE_DIR / 'models' / 'english'
STATIC_LETTERS = list('ABCDEFGIKLMNOPQRSTUVWX')
DYNAMIC_LETTERS = list('HJYZ')
FEATURE_SIZE = 128
SEQUENCE_LENGTH = 30
CAMERA_INDEX = 0
for path in (STATIC_DIR, DYNAMIC_DIR, UNKNOWN_DIR, MODEL_DIR):
    path.mkdir(parents=True, exist_ok=True)
