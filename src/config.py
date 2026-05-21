from pathlib import Path


APP_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = APP_ROOT / "artifacts"
DEFAULT_CHECKPOINT = ARTIFACTS_DIR / "best_model.pt"
DEFAULT_CLASS_JSON = ARTIFACTS_DIR / "class_names.json"
DEFAULT_TRAIN_MANIFEST = ARTIFACTS_DIR / "train_manifest.csv"
DEFAULT_DISEASE_INFO = ARTIFACTS_DIR / "disease_info.json"

IMAGE_SIZE = 224
TOP_K = 5

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
