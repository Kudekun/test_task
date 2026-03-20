from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

from src.config import ClusteringConfig, ReductionConfig

try:
    import umap
except ImportError:  # pragma: no cover
    umap = None

try:
    import hdbscan
except ImportError:  # pragma: no cover
    hdbscan = None


@dataclass
class ClusteringArtifacts:
    reduced_vectors: np.ndarray
    labels: np.ndarray
    membership_strengths: np.ndarray
    projection_2d: np.ndarray
    reduction_method: str
    clustering_method: str


def reduce_vectors(vectors: np.ndarray, config: ReductionConfig, random_seed: int) -> tuple[np.ndarray, str]:
    if not config.enabled or vectors.shape[0] < 5:
        return vectors, "identity"

    target_components = min(config.n_components, max(2, vectors.shape[0] - 1), vectors.shape[1])

    if umap is not None:
        reducer = umap.UMAP(
            n_neighbors=min(config.n_neighbors, max(2, vectors.shape[0] - 1)),
            n_components=target_components,
            min_dist=config.min_dist,
            metric=config.metric,
            random_state=random_seed,
        )
        return reducer.fit_transform(vectors), "umap"

    pca = PCA(n_components=target_components, random_state=random_seed)
    return pca.fit_transform(vectors), "pca"


def project_to_2d(vectors: np.ndarray, random_seed: int) -> tuple[np.ndarray, str]:
    if vectors.shape[0] == 0:
        return np.empty((0, 2), dtype=float), "identity"

    if vectors.shape[0] <= 3:
        projection = vectors[:, : min(2, vectors.shape[1])]
        if projection.shape[1] == 1:
            projection = np.hstack([projection, np.zeros((projection.shape[0], 1), dtype=projection.dtype)])
        return projection, "identity"

    if umap is not None:
        try:
            reducer = umap.UMAP(
                n_neighbors=min(15, max(2, vectors.shape[0] - 1)),
                n_components=2,
                min_dist=0.0,
                metric="cosine",
                random_state=random_seed,
            )
            return reducer.fit_transform(vectors), "umap"
        except Exception:
            pass

    pca = PCA(n_components=min(2, vectors.shape[1]), random_state=random_seed)
    projection = pca.fit_transform(vectors)
    if projection.shape[1] == 1:
        projection = np.hstack([projection, np.zeros((projection.shape[0], 1), dtype=projection.dtype)])
    return projection, "pca"


def cluster_vectors(vectors: np.ndarray, config: ClusteringConfig) -> tuple[np.ndarray, np.ndarray, str]:
    if vectors.shape[0] == 0:
        return np.array([], dtype=int), np.array([], dtype=float), "none"

    if hdbscan is not None and vectors.shape[0] >= config.min_cluster_size:
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=config.min_cluster_size,
            min_samples=config.min_samples,
            metric=config.metric,
            cluster_selection_method=config.cluster_selection_method,
            prediction_data=False,
        )
        labels = clusterer.fit_predict(vectors)
        strengths = getattr(clusterer, "probabilities_", np.ones(len(labels), dtype=float))
        return labels.astype(int), strengths.astype(float), "hdbscan"

    similarities = cosine_similarity(vectors)
    distances = 1 - similarities
    clusterer = DBSCAN(eps=0.35, min_samples=max(2, config.min_samples), metric="precomputed")
    labels = clusterer.fit_predict(distances)
    strengths = np.where(labels >= 0, 1.0, 0.0)
    return labels.astype(int), strengths.astype(float), "dbscan-fallback"


def build_clustering_artifacts(
    vectors: np.ndarray,
    reduction_config: ReductionConfig,
    clustering_config: ClusteringConfig,
    random_seed: int,
) -> ClusteringArtifacts:
    reduced_vectors, reduction_method = reduce_vectors(vectors, reduction_config, random_seed)
    labels, strengths, clustering_method = cluster_vectors(reduced_vectors, clustering_config)
    projection_2d, _ = project_to_2d(vectors, random_seed)
    return ClusteringArtifacts(
        reduced_vectors=reduced_vectors,
        labels=labels,
        membership_strengths=strengths,
        projection_2d=projection_2d,
        reduction_method=reduction_method,
        clustering_method=clustering_method,
    )
