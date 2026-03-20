from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import QualityConfig


COMMON_CLUSTER_WORDS = {
    "app",
    "apps",
    "mobile",
    "users",
    "features",
    "tool",
    "tools",
    "create",
    "generate",
    "best",
    "smart",
    "simple",
    "daily",
}

GENERIC_TERMS = {
    "app",
    "apps",
    "photo",
    "photos",
    "video",
    "videos",
    "chat",
    "social",
    "design",
    "maker",
    "makers",
    "friends",
    "content",
}


def cluster_cohesion(vectors: np.ndarray) -> float:
    if len(vectors) < 2:
        return 1.0
    sims = cosine_similarity(vectors)
    mask = ~np.eye(len(vectors), dtype=bool)
    if not mask.any():
        return 1.0
    return float(sims[mask].mean())


def _candidate_terms(texts: list[str], top_terms: int = 5) -> list[str]:
    if not texts:
        return []
    vectorizer = TfidfVectorizer(
        stop_words=list(ENGLISH_STOP_WORDS.union(COMMON_CLUSTER_WORDS)),
        ngram_range=(1, 2),
        max_features=1500,
    )
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        return []

    scores = matrix.mean(axis=0).A1
    terms = vectorizer.get_feature_names_out()
    ranked = sorted(zip(terms, scores), key=lambda item: item[1], reverse=True)

    selected: list[str] = []
    seen: set[str] = set()
    for term, _ in ranked:
        compact = term.strip().lower()
        if len(compact) < 3:
            continue
        root = " ".join(word.rstrip("s") for word in compact.split())
        if root in seen:
            continue
        seen.add(root)
        selected.append(compact)
        if len(selected) >= top_terms:
            break
    return selected


def _nearest_cluster_distances(frame: pd.DataFrame, vectors: np.ndarray) -> dict[int, float]:
    cluster_ids = sorted({int(value) for value in frame["cluster_id"].unique() if int(value) >= 0})
    if len(cluster_ids) < 2:
        return {cluster_id: math.inf for cluster_id in cluster_ids}

    centroids: dict[int, np.ndarray] = {}
    for cluster_id in cluster_ids:
        indices = frame.index[frame["cluster_id"] == cluster_id].to_numpy()
        centroids[cluster_id] = vectors[indices].mean(axis=0)

    distances: dict[int, float] = {}
    for cluster_id, centroid in centroids.items():
        current = centroid.reshape(1, -1)
        best_distance = math.inf
        for other_id, other_centroid in centroids.items():
            if other_id == cluster_id:
                continue
            similarity = float(cosine_similarity(current, other_centroid.reshape(1, -1))[0][0])
            best_distance = min(best_distance, 1 - similarity)
        distances[cluster_id] = best_distance
    return distances


def build_cluster_quality(frame: pd.DataFrame, vectors: np.ndarray, config: QualityConfig) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    nearest_distances = _nearest_cluster_distances(frame, vectors)

    for cluster_id in sorted(frame["cluster_id"].dropna().unique()):
        cluster_id = int(cluster_id)
        if cluster_id < 0:
            continue

        cluster_frame = frame[frame["cluster_id"] == cluster_id]
        cluster_vectors = vectors[cluster_frame.index.to_numpy()]
        dominant_terms = _candidate_terms(cluster_frame["composite_text"].fillna("").tolist())
        generic_terms = sum(1 for term in dominant_terms[:3] if term.split()[0] in GENERIC_TERMS)
        cohesion = cluster_cohesion(cluster_vectors)
        nearest_distance = float(nearest_distances.get(cluster_id, math.inf))

        # Ці перевірки працюють як практичний quality gate:
        # великі, слабкі або занадто generic-кластери все одно експортуються,
        # але явно позначаються для ручної перевірки.
        review_reasons: list[str] = []
        if len(cluster_frame) > config.max_cluster_size_for_auto_accept:
            review_reasons.append("cluster_too_large")
        if cohesion < config.min_cluster_cohesion_for_auto_accept:
            review_reasons.append("low_cohesion")
        if nearest_distance < config.min_nearest_cluster_distance_for_auto_accept:
            review_reasons.append("too_close_to_neighbor")
        if generic_terms > config.max_generic_terms:
            review_reasons.append("generic_keywords")
        if bool(cluster_frame["generic_name_flag"].iloc[0]):
            review_reasons.append("generic_name")

        rows.append(
            {
                "cluster_id": cluster_id,
                "sub_niche_name": cluster_frame["sub_niche_name"].iloc[0],
                "size": int(len(cluster_frame)),
                "cohesion": cohesion,
                "nearest_cluster_distance": nearest_distance,
                "dominant_terms": ", ".join(dominant_terms),
                "sample_apps": ", ".join(cluster_frame["trackName"].head(6).tolist()),
                "needs_review": bool(review_reasons),
                "review_reason": ", ".join(review_reasons) if review_reasons else "auto_accept",
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "cluster_id",
                "sub_niche_name",
                "size",
                "cohesion",
                "nearest_cluster_distance",
                "dominant_terms",
                "sample_apps",
                "needs_review",
                "review_reason",
            ]
        )
    return pd.DataFrame(rows).sort_values(["needs_review", "size", "cohesion"], ascending=[False, False, True])


def summarize_clusters(cluster_quality: pd.DataFrame) -> pd.DataFrame:
    if cluster_quality.empty:
        return pd.DataFrame(columns=["cluster_id", "size", "cohesion", "sample_apps"])
    columns = ["cluster_id", "size", "cohesion", "sample_apps"]
    return cluster_quality[columns].sort_values(["size", "cohesion"], ascending=[False, False])


def build_manual_review(cluster_quality: pd.DataFrame, config: QualityConfig) -> pd.DataFrame:
    if cluster_quality.empty:
        return pd.DataFrame(columns=["cluster_id", "sub_niche_name", "sample_apps", "verdict", "why"])

    review = cluster_quality.copy()
    flagged = review[review["needs_review"]]
    if len(flagged) < config.manual_review_clusters:
        remaining = review[~review["needs_review"]].head(config.manual_review_clusters - len(flagged))
        review = pd.concat([flagged, remaining], ignore_index=True)
    else:
        review = flagged.head(config.manual_review_clusters).copy()

    review["verdict"] = review["needs_review"].map(
        lambda value: "manual_review_required" if value else "spot_check"
    )
    review["why"] = review["review_reason"]
    return review[["cluster_id", "sub_niche_name", "sample_apps", "verdict", "why"]]
