from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

from src.config import ClusteringConfig, RefinementConfig
from src.evaluation import cluster_cohesion

try:
    import hdbscan
except ImportError:  # pragma: no cover
    hdbscan = None


def _cluster_centroids(frame: pd.DataFrame, vectors: np.ndarray) -> dict[int, np.ndarray]:
    centroids: dict[int, np.ndarray] = {}
    for cluster_id in sorted(frame["cluster_id"].unique()):
        cluster_id = int(cluster_id)
        if cluster_id < 0:
            continue
        idx = frame.index[frame["cluster_id"] == cluster_id].to_numpy()
        centroids[cluster_id] = vectors[idx].mean(axis=0)
    return centroids


def merge_small_clusters(frame: pd.DataFrame, vectors: np.ndarray, config: RefinementConfig) -> pd.DataFrame:
    updated = frame.copy()
    cluster_sizes = updated["cluster_id"].value_counts().to_dict()
    centroids = _cluster_centroids(updated, vectors)

    # Дуже малі кластери часто є уламками сусідньої ніші, а не окремими реальними конкурентами.
    for cluster_id, size in cluster_sizes.items():
        if cluster_id < 0 or size > config.small_cluster_max_size or cluster_id not in centroids:
            continue

        current = centroids[int(cluster_id)].reshape(1, -1)
        best_target = None
        best_similarity = -1.0

        for target_id, target_centroid in centroids.items():
            if target_id == cluster_id:
                continue
            similarity = float(cosine_similarity(current, target_centroid.reshape(1, -1))[0][0])
            if similarity > best_similarity:
                best_similarity = similarity
                best_target = target_id

        if best_target is not None and best_similarity >= config.merge_similarity_threshold:
            updated.loc[updated["cluster_id"] == cluster_id, "cluster_id"] = int(best_target)

    return updated


def _recluster_subset(
    subset_vectors: np.ndarray,
    clustering_config: ClusteringConfig,
    refinement_config: RefinementConfig,
) -> np.ndarray | None:
    if hdbscan is None or len(subset_vectors) < max(6, clustering_config.min_cluster_size * 2):
        target_clusters = min(4, max(2, len(subset_vectors) // max(refinement_config.target_max_cluster_size, 8) + 1))
        if len(subset_vectors) < target_clusters * 2:
            return None
        kmeans = KMeans(n_clusters=target_clusters, random_state=42, n_init=10)
        return kmeans.fit_predict(subset_vectors).astype(int)

    target_min_cluster_size = max(
        clustering_config.min_cluster_size,
        min(12, max(4, len(subset_vectors) // 10)),
    )
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=target_min_cluster_size,
        min_samples=max(clustering_config.min_samples, 2),
        metric=clustering_config.metric,
        cluster_selection_method=clustering_config.cluster_selection_method,
    )
    labels = clusterer.fit_predict(subset_vectors)
    positive = [label for label in labels if label >= 0]
    if len(set(positive)) < 2:
        target_clusters = min(4, max(2, len(subset_vectors) // max(refinement_config.target_max_cluster_size, 8) + 1))
        if len(subset_vectors) < target_clusters * 2:
            return None
        kmeans = KMeans(n_clusters=target_clusters, random_state=42, n_init=10)
        return kmeans.fit_predict(subset_vectors).astype(int)
    return labels.astype(int)


def _split_metrics(labels: np.ndarray, vectors: np.ndarray) -> tuple[float, float, int, float]:
    positive_labels = [label for label in labels if label >= 0]
    if not positive_labels:
        return 0.0, 1.0, 0, 0.0

    label_counts = pd.Series(positive_labels).value_counts()
    positive_count = int(label_counts.sum())
    weighted_cohesion = 0.0

    for label, count in label_counts.items():
        subset = vectors[labels == label]
        weighted_cohesion += cluster_cohesion(subset) * count

    weighted_cohesion /= positive_count
    dominant_share = float(label_counts.max() / positive_count)
    coverage = float(positive_count / len(labels))
    return coverage, dominant_share, int(len(label_counts)), float(weighted_cohesion)


def split_large_low_cohesion_clusters(
    frame: pd.DataFrame,
    vectors: np.ndarray,
    config: RefinementConfig,
    clustering_config: ClusteringConfig,
) -> pd.DataFrame:
    updated = frame.copy()
    next_cluster_id = max([int(label) for label in updated["cluster_id"].unique() if int(label) >= 0] + [-1]) + 1

    for _ in range(max(1, config.split_passes)):
        changed = False

        for cluster_id in sorted(updated["cluster_id"].unique()):
            cluster_id = int(cluster_id)
            if cluster_id < 0:
                continue

            cluster_indices = updated.index[updated["cluster_id"] == cluster_id].to_numpy()
            cluster_size = len(cluster_indices)
            if cluster_size < config.split_cluster_min_size:
                continue

            subset_vectors = vectors[cluster_indices]
            base_cohesion = cluster_cohesion(subset_vectors)
            # Широкі або слабкі кластери — головна проблема для якості "прямих конкурентів",
            # тому ми явно пробуємо розбити їх, а не приймаємо результат першого проходу як фінальний.
            should_attempt_split = (
                cluster_size >= config.force_split_cluster_min_size
                or cluster_size >= config.target_max_cluster_size
                or base_cohesion < config.split_low_cohesion_threshold
            )
            if not should_attempt_split:
                continue

            new_labels = _recluster_subset(subset_vectors, clustering_config, config)
            if new_labels is None:
                continue

            coverage, dominant_share, split_count, weighted_cohesion = _split_metrics(new_labels, subset_vectors)
            if split_count < 2:
                continue
            if coverage < config.split_min_coverage_ratio:
                continue
            size_forced_split = cluster_size >= config.target_max_cluster_size
            if not size_forced_split and weighted_cohesion < base_cohesion + config.split_min_cohesion_gain:
                continue
            if dominant_share > config.split_max_dominant_share:
                continue

            mapping: dict[int, int] = {}
            for label in sorted(set(new_labels)):
                if label < 0:
                    continue
                mapping[label] = next_cluster_id
                next_cluster_id += 1

            for index_in_subset, label in zip(cluster_indices, new_labels):
                if label < 0:
                    continue
                updated.at[index_in_subset, "cluster_id"] = mapping[label]

            changed = True

        if not changed:
            break

    return updated


def refine_clusters(
    frame: pd.DataFrame,
    vectors: np.ndarray,
    reduced_vectors: np.ndarray,
    refinement_config: RefinementConfig,
    clustering_config: ClusteringConfig,
) -> pd.DataFrame:
    updated = frame.copy()

    if refinement_config.merge_small_clusters:
        updated = merge_small_clusters(updated, vectors, refinement_config)

    if refinement_config.split_large_clusters:
        updated = split_large_low_cohesion_clusters(
            updated,
            vectors,
            refinement_config,
            clustering_config,
        )

    cluster_ids = sorted({int(label) for label in updated["cluster_id"].unique() if int(label) >= 0})
    remap = {old: new for new, old in enumerate(cluster_ids)}
    updated["cluster_id"] = updated["cluster_id"].map(lambda value: remap.get(int(value), -1))
    updated["is_noise"] = updated["cluster_id"] < 0
    return updated
