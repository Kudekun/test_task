from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as sk_normalize

from src.config import EmbeddingsConfig

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        ...


@dataclass
class TfIdfEmbedder:
    config: EmbeddingsConfig
    name: str = "tfidf-fallback"

    def __post_init__(self) -> None:
        self.vectorizer = TfidfVectorizer(
            max_features=self.config.fallback_vectorizer_max_features,
            ngram_range=(1, 2),
            stop_words="english",
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = self.vectorizer.fit_transform(texts).astype(np.float32)
        dense = matrix.toarray()
        return sk_normalize(dense) if self.config.normalize else dense


@dataclass
class SentenceTransformerEmbedder:
    config: EmbeddingsConfig

    def __post_init__(self) -> None:
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers is not installed.")
        self.model = SentenceTransformer(self.config.model_name)
        self.name = self.config.model_name

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            show_progress_bar=True,
            normalize_embeddings=self.config.normalize,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)


def create_embedder(config: EmbeddingsConfig, prefer_fallback: bool = False) -> Embedder:
    if prefer_fallback:
        return TfIdfEmbedder(config=config)

    try:
        # Віддаємо перевагу semantic encoder, щоб краще ловити схожість по use case; TF-IDF лишається як fallback.
        return SentenceTransformerEmbedder(config=config)
    except Exception:
        return TfIdfEmbedder(config=config)
