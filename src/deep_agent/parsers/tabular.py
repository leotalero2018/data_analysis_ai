import json
from pathlib import Path
import pandas as pd


def parse_tabular_schema(path: str) -> dict:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(p, nrows=10_000)
    elif ext == ".tsv":
        df = pd.read_csv(p, sep="\t", nrows=10_000)
    elif ext in {".xlsx", ".xls"}:
        df = pd.read_excel(p, nrows=10_000)
    elif ext == ".json":
        df = pd.read_json(p)
    else:
        raise ValueError(f"Unsupported tabular extension: {ext}")

    return {
        "row_count": int(len(df)),
        "columns": {c: str(df[c].dtype) for c in df.columns},
        "sample": df.head(3).to_dict(orient="records"),
    }


def write_schema_sidecar(storage_path: str, hint: dict) -> str:
    from deep_agent.storage.files import sidecar_path
    sp = sidecar_path(storage_path, ".meta.json")
    Path(sp).write_text(json.dumps(hint, default=str))
    return sp
