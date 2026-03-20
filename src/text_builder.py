from __future__ import annotations

import pandas as pd


def build_composite_text(row: pd.Series) -> str:
    parts: list[str] = []

    name = str(row.get("trackName", "")).strip()
    overview = str(row.get("overview", "")).strip()
    features_text = str(row.get("features_text", "")).strip()
    description = str(row.get("description", "")).strip()

    if name:
        parts.append(f"App name: {name}.")
    if overview:
        parts.append(f"Overview: {overview}")
    if features_text:
        parts.append(f"Core features: {features_text}")
    # Description корисний як fallback-контекст, але overview/features зазвичай краще передають сам use case.
    if description and (len(overview) + len(features_text) < 180):
        parts.append(f"Description context: {description}")

    return " ".join(parts).strip()


def add_composite_text(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    enriched["composite_text"] = enriched.apply(build_composite_text, axis=1)
    return enriched
