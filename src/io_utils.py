from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.schemas import SubNiche


SUPPORTED_EXTENSIONS = {".csv", ".json", ".jsonl", ".parquet"}


def load_dataset(path: str | Path) -> pd.DataFrame:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    suffix = dataset_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported dataset format: {suffix}")

    if suffix == ".csv":
        return pd.read_csv(dataset_path)
    if suffix == ".parquet":
        return pd.read_parquet(dataset_path)
    if suffix == ".json":
        return pd.read_json(dataset_path)
    return pd.read_json(dataset_path, lines=True)


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_json(path: str | Path, items: Iterable[SubNiche]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = [item.model_dump() for item in items]
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_dataframe(path: str | Path, frame: pd.DataFrame) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".csv":
        frame.to_csv(output_path, index=False)
        return
    if output_path.suffix.lower() == ".parquet":
        frame.to_parquet(output_path, index=False)
        return
    raise ValueError(f"Unsupported output format: {output_path.suffix}")
