from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class InputConfig(BaseModel):
    required_columns: list[str]
    optional_columns: list[str] = Field(default_factory=list)


class TextConfig(BaseModel):
    description_max_chars: int = 1200
    overview_max_chars: int = 800
    features_max_items: int = 20
    min_text_length: int = 20


class EmbeddingsConfig(BaseModel):
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 64
    normalize: bool = True
    fallback_vectorizer_max_features: int = 5000


class ReductionConfig(BaseModel):
    enabled: bool = True
    n_neighbors: int = 15
    n_components: int = 15
    min_dist: float = 0.0
    metric: str = "cosine"


class ClusteringConfig(BaseModel):
    min_cluster_size: int = 4
    min_samples: int = 2
    metric: str = "euclidean"
    cluster_selection_method: str = "eom"


class RefinementConfig(BaseModel):
    merge_small_clusters: bool = True
    small_cluster_max_size: int = 3
    merge_similarity_threshold: float = 0.82
    split_large_clusters: bool = True
    split_cluster_min_size: int = 6
    split_low_cohesion_threshold: float = 0.42
    force_split_cluster_min_size: int = 45
    target_max_cluster_size: int = 28
    split_min_coverage_ratio: float = 0.55
    split_min_cohesion_gain: float = 0.02
    split_max_dominant_share: float = 0.8
    split_passes: int = 2


class LabelingConfig(BaseModel):
    top_terms: int = 6
    max_name_words: int = 4
    description_sentences: int = 2


class QualityConfig(BaseModel):
    max_cluster_size_for_auto_accept: int = 30
    min_cluster_cohesion_for_auto_accept: float = 0.58
    min_nearest_cluster_distance_for_auto_accept: float = 0.08
    max_generic_terms: int = 1
    manual_review_clusters: int = 20


class VisualizationConfig(BaseModel):
    enabled: bool = True
    projection_method: str = "umap"
    n_components: int = 2


class OutputConfig(BaseModel):
    output_dir: str = "data/outputs"
    assignments_filename: str = "app_assignments.csv"
    detailed_assignments_filename: str = "app_assignments_detailed.csv"
    subniches_filename: str = "subniches.json"
    cluster_summary_filename: str = "cluster_summary.csv"
    cluster_quality_filename: str = "cluster_quality.csv"
    manual_review_filename: str = "manual_review.csv"
    projection_filename: str = "embedding_projection.csv"
    figure_path: str = "reports/figures/clusters.html"


class PipelineConfig(BaseModel):
    random_seed: int = 42
    input: InputConfig
    text: TextConfig = Field(default_factory=TextConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    dimensionality_reduction: ReductionConfig = Field(default_factory=ReductionConfig)
    clustering: ClusteringConfig = Field(default_factory=ClusteringConfig)
    refinement: RefinementConfig = Field(default_factory=RefinementConfig)
    labeling: LabelingConfig = Field(default_factory=LabelingConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


def load_config(path: str | Path) -> PipelineConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return PipelineConfig.model_validate(raw)
