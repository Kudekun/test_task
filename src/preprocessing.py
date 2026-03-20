from __future__ import annotations

import ast
import html
import re
from typing import Any

import pandas as pd

from src.config import PipelineConfig


HTML_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")
NON_WORD_SEP_RE = re.compile(r"[\r\n\t]+")
MARKETING_NOISE_RE = re.compile(
    r"\b(download now|subscribe now|terms of use|privacy policy|in-app purchases?)\b",
    flags=re.IGNORECASE,
)


def safe_to_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, tuple):
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                parsed = None
            if isinstance(parsed, list):
                return [str(item) for item in parsed if str(item).strip()]
        if "|" in stripped:
            return [part.strip() for part in stripped.split("|") if part.strip()]
        if ";" in stripped:
            return [part.strip() for part in stripped.split(";") if part.strip()]
        return [stripped]
    return [str(value)]


def clean_text(value: Any, max_chars: int | None = None) -> str:
    if value is None:
        return ""

    if isinstance(value, (list, tuple)):
        value = " ".join(str(item) for item in value)

    text = html.unescape(str(value))
    text = HTML_RE.sub(" ", text)
    text = NON_WORD_SEP_RE.sub(" ", text)
    text = MARKETING_NOISE_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text).strip()

    if max_chars and len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0].strip()

    return text


def normalize_features(value: Any, max_items: int) -> list[str]:
    features = safe_to_list(value)
    cleaned = [clean_text(feature, max_chars=180) for feature in features]
    deduped: list[str] = []
    seen: set[str] = set()
    for feature in cleaned:
        key = feature.lower()
        if feature and key not in seen:
            deduped.append(feature)
            seen.add(key)
    return deduped[:max_items]


def preprocess_dataframe(frame: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    processed = frame.copy()

    for column in ("trackName", "overview", "description"):
        if column not in processed.columns:
            processed[column] = ""

    # Робимо сирий текст компактним і порівнюваним між апками перед побудовою embeddings.
    processed["trackName"] = processed["trackName"].map(lambda value: clean_text(value, max_chars=120))
    processed["overview"] = processed["overview"].map(
        lambda value: clean_text(value, max_chars=config.text.overview_max_chars)
    )
    processed["description"] = processed["description"].map(
        lambda value: clean_text(value, max_chars=config.text.description_max_chars)
    )
    processed["features_list"] = processed.get("features", pd.Series([""] * len(processed), index=processed.index)).map(
        lambda value: normalize_features(value, max_items=config.text.features_max_items)
    )
    processed["features_text"] = processed["features_list"].map(lambda items: "; ".join(items))

    # Відсікаємо рядки майже без текстового сигналу, інакше вони потрапляють у випадкові сусіди під час кластеризації.
    processed["has_minimum_text"] = (
        processed["trackName"].str.len().fillna(0)
        + processed["overview"].str.len().fillna(0)
        + processed["features_text"].str.len().fillna(0)
    ) >= config.text.min_text_length

    processed["source_row_id"] = processed.index.astype(int)
    return processed
