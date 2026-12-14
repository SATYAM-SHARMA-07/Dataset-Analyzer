from io import BytesIO
from pathlib import Path
from uuid import uuid4
import pandas as pd
from fastapi import HTTPException, UploadFile
from .storage import dataset_path, metadata_path, save_json, load_json

MAX_BYTES = 10 * 1024 * 1024


def clean(value):
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def analyse(df: pd.DataFrame, file_name: str | None = None) -> dict:
    if df.empty:
        raise HTTPException(422, "The CSV contains no data rows.")
    if len(df.columns) < 2:
        raise HTTPException(422, "The dataset needs at least two columns.")
    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise HTTPException(422, "Column names must be unique.")
    numeric = df.select_dtypes(include="number")
    return {
        "file_name": file_name, "rows": len(df), "column_count": len(df.columns),
        "columns": list(df.columns), "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "preview": [{k: clean(v) for k, v in row.items()} for row in df.head(8).to_dict("records")],
        "statistics": {c: {k: clean(v) for k, v in d.items()} for c, d in df.describe(include="all").fillna("").to_dict().items()},
        "correlations": numeric.corr().round(3).fillna(0).to_dict() if not numeric.empty else {},
        "category_values": {c: [str(v) for v in df[c].dropna().astype(str).value_counts().head(25).index] for c in df.columns if c not in numeric.columns},
        "numeric_distributions": {c: [float(v) for v in df[c].dropna().head(100)] for c in numeric.columns[:8]},
    }


async def save_upload(file: UploadFile) -> dict:
    name = Path(file.filename or "dataset.csv").name
    if not name.lower().endswith(".csv"):
        raise HTTPException(415, "Please upload a CSV file.")
    raw = await file.read()
    if not raw:
        raise HTTPException(422, "The uploaded file is empty.")
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "CSV files must be 10 MB or smaller.")
    try:
        df = pd.read_csv(BytesIO(raw), sep=None, engine="python")
    except Exception as exc:
        raise HTTPException(422, "Unable to parse the CSV. Check the delimiter and encoding.") from exc
    meta, dataset_id = analyse(df, name), uuid4().hex
    meta["dataset_id"] = dataset_id
    df.to_csv(dataset_path(dataset_id), index=False)
    save_json(metadata_path(dataset_id), meta)
    return meta


def get_dataset(dataset_id: str) -> tuple[pd.DataFrame, dict]:
    csv, meta = dataset_path(dataset_id), metadata_path(dataset_id)
    if not csv.exists() or not meta.exists():
        raise HTTPException(404, "Dataset not found. Please upload it again.")
    return pd.read_csv(csv), load_json(meta)
