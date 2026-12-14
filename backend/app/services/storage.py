from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parents[2]
UPLOAD_DIR, MODEL_DIR = BASE_DIR / "uploads", BASE_DIR / "models"
for folder in (UPLOAD_DIR, MODEL_DIR):
    folder.mkdir(parents=True, exist_ok=True)


def dataset_path(dataset_id: str) -> Path:
    return UPLOAD_DIR / f"{dataset_id}.csv"


def metadata_path(dataset_id: str) -> Path:
    return UPLOAD_DIR / f"{dataset_id}.json"


def model_path(model_id: str) -> Path:
    return MODEL_DIR / f"{model_id}.joblib"


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, default=str, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
