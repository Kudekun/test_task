from pathlib import Path

import pandas as pd
import yaml

from src.main import run_pipeline


def test_pipeline_smoke(tmp_path: Path) -> None:
    dataset = pd.DataFrame(
        [
            {
                "trackName": "Headshot Pro",
                "overview": "Generate AI headshots for LinkedIn and business profiles.",
                "features": ["AI headshots", "Business portraits"],
                "description": "Turn selfies into studio profile photos.",
            },
            {
                "trackName": "Studio Portrait AI",
                "overview": "Create polished professional headshots from selfies.",
                "features": ["Professional portraits", "AI retouch"],
                "description": "Headshots for resumes and social profiles.",
            },
            {
                "trackName": "Cleaner Guru",
                "overview": "Free up storage and remove duplicate media.",
                "features": ["Duplicate cleanup", "Storage cleaner"],
                "description": "Phone cleaner and storage organizer.",
            },
        ]
    )
    input_path = tmp_path / "apps.csv"
    dataset.to_csv(input_path, index=False)

    output_dir = tmp_path / "outputs"
    figure_path = tmp_path / "clusters.html"
    config = {
        "random_seed": 42,
        "input": {
            "required_columns": ["trackName", "overview", "features"],
            "optional_columns": ["description"],
        },
        "text": {
            "description_max_chars": 500,
            "overview_max_chars": 300,
            "features_max_items": 10,
            "min_text_length": 10,
        },
        "embeddings": {
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "batch_size": 16,
            "normalize": True,
            "fallback_vectorizer_max_features": 1000,
        },
        "dimensionality_reduction": {
            "enabled": False,
            "n_neighbors": 5,
            "n_components": 5,
            "min_dist": 0.0,
            "metric": "cosine",
        },
        "clustering": {
            "min_cluster_size": 2,
            "min_samples": 1,
            "metric": "euclidean",
            "cluster_selection_method": "eom",
        },
        "refinement": {
            "merge_small_clusters": False,
            "small_cluster_max_size": 1,
            "merge_similarity_threshold": 0.8,
            "split_large_clusters": False,
            "split_cluster_min_size": 20,
            "split_low_cohesion_threshold": 0.3,
        },
        "labeling": {
            "top_terms": 5,
            "max_name_words": 4,
            "description_sentences": 2,
        },
        "visualization": {
            "enabled": False,
            "projection_method": "umap",
            "n_components": 2,
        },
        "output": {
            "output_dir": str(output_dir),
            "assignments_filename": "assignments.csv",
            "subniches_filename": "subniches.json",
            "cluster_summary_filename": "summary.csv",
            "projection_filename": "projection.csv",
            "figure_path": str(figure_path),
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    outputs = run_pipeline(
        input_path=str(input_path),
        config_path=str(config_path),
        prefer_fallback_embedder=True,
    )

    assert Path(outputs["assignments"]).exists()
    assert Path(outputs["subniches"]).exists()
    assert Path(outputs["cluster_summary"]).exists()
    assert Path(outputs["cluster_quality"]).exists()
    assert Path(outputs["manual_review"]).exists()
    assert Path(outputs["projection"]).exists()
    assert Path(outputs["metadata"]).exists()
