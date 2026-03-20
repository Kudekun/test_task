from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.clustering import build_clustering_artifacts
from src.config import PipelineConfig, load_config
from src.embeddings import create_embedder
from src.evaluation import build_cluster_quality, build_manual_review, summarize_clusters
from src.io_utils import ensure_dir, load_dataset, write_dataframe, write_json
from src.labeling import label_clusters
from src.preprocessing import preprocess_dataframe
from src.refinement import refine_clusters
from src.text_builder import add_composite_text
from src.visualization import save_cluster_figure


def validate_columns(frame: pd.DataFrame, config: PipelineConfig) -> None:
    missing = [column for column in config.input.required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Segment mobile apps into narrow sub-niches.")
    parser.add_argument("--input", required=True, help="Path to dataset file.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--prefer-fallback-embedder",
        action="store_true",
        help="Use TF-IDF instead of sentence-transformers.",
    )
    return parser


def run_pipeline(input_path: str, config_path: str, prefer_fallback_embedder: bool = False) -> dict[str, str]:
    config = load_config(config_path)
    output_dir = ensure_dir(config.output.output_dir)

    frame = load_dataset(input_path)
    validate_columns(frame, config)

    # Готуємо текстові поля до побудови embeddings: чистимо шум, нормалізуємо features
    # і відсікаємо записи, де текстового сигналу замало для стабільної сегментації.
    processed = preprocess_dataframe(frame, config)
    processed = processed[processed["has_minimum_text"]].copy()
    if processed.empty:
        raise ValueError("No rows with enough text signal after preprocessing.")
    processed = add_composite_text(processed)
    processed.reset_index(drop=True, inplace=True)

    embedder = create_embedder(config.embeddings, prefer_fallback=prefer_fallback_embedder)
    vectors = embedder.encode(processed["composite_text"].fillna("").tolist())

    # Перший етап: знаходимо базові семантичні групи у просторі embeddings.
    artifacts = build_clustering_artifacts(
        vectors=vectors,
        reduction_config=config.dimensionality_reduction,
        clustering_config=config.clustering,
        random_seed=config.random_seed,
    )

    clustered = processed.copy()
    clustered["cluster_id"] = artifacts.labels
    clustered["cluster_confidence"] = artifacts.membership_strengths

    # Другий етап: дорозбиваємо надто широкі кластери і зливаємо дрібні уламки,
    # якщо це робить групи ближчими до рівня прямих конкурентів.
    refined = refine_clusters(
        frame=clustered,
        vectors=vectors,
        reduced_vectors=artifacts.reduced_vectors,
        refinement_config=config.refinement,
        clustering_config=config.clustering,
    )

    # Після кластеризації окремо інтерпретуємо знайдені групи:
    # даємо назву субніші, короткий опис і рахуємо quality flags.
    labeled, subniches = label_clusters(refined, config.labeling)
    cluster_quality = build_cluster_quality(labeled, vectors, config.quality)
    cluster_summary = summarize_clusters(cluster_quality)
    manual_review = build_manual_review(cluster_quality, config.quality)

    quality_columns = cluster_quality[
        ["cluster_id", "size", "cohesion", "nearest_cluster_distance", "needs_review", "review_reason"]
    ].copy()
    labeled = labeled.merge(quality_columns, on="cluster_id", how="left")

    # Розширений CSV лишаємо окремо для технічного аналізу і дебагу.
    detailed_assignments = labeled[
        [
            "trackName",
            "overview",
            "description",
            "cluster_id",
            "cluster_confidence",
            "is_noise",
            "sub_niche_name",
            "sub_niche_description",
            "dominant_terms",
            "size",
            "cohesion",
            "nearest_cluster_distance",
            "needs_review",
            "review_reason",
        ]
    ].rename(columns={"trackName": "app_name", "overview": "short_description"})

    # Це основний фінальний CSV під ТЗ: тільки назва апки, опис і фінальна субніша.
    assignments = detailed_assignments[["app_name", "short_description", "sub_niche_name"]].rename(
        columns={
            "app_name": "AppName",
            "short_description": "Description",
            "sub_niche_name": "Sub-niche Name",
        }
    )

    projection = pd.DataFrame(artifacts.projection_2d, columns=["x", "y"])
    projection["trackName"] = labeled["trackName"].tolist()
    projection["cluster_id"] = labeled["cluster_id"].tolist()
    projection["sub_niche_name"] = labeled["sub_niche_name"].tolist()

    assignments_path = output_dir / config.output.assignments_filename
    detailed_assignments_path = output_dir / config.output.detailed_assignments_filename
    subniches_path = output_dir / config.output.subniches_filename
    summary_path = output_dir / config.output.cluster_summary_filename
    quality_path = output_dir / config.output.cluster_quality_filename
    manual_review_path = output_dir / config.output.manual_review_filename
    projection_path = output_dir / config.output.projection_filename

    write_dataframe(assignments_path, assignments)
    write_dataframe(detailed_assignments_path, detailed_assignments)
    write_json(subniches_path, subniches)
    write_dataframe(summary_path, cluster_summary)
    write_dataframe(quality_path, cluster_quality)
    write_dataframe(manual_review_path, manual_review)
    write_dataframe(projection_path, projection)

    if config.visualization.enabled:
        save_cluster_figure(projection, config.output.figure_path)

    metadata = {
        "input_path": str(Path(input_path).resolve()),
        "config_path": str(Path(config_path).resolve()),
        "embedder": embedder.name,
        "reduction_method": artifacts.reduction_method,
        "clustering_method": artifacts.clustering_method,
        "labeling_method": "deterministic-fallback",
        "total_apps_used": str(len(labeled)),
        "total_subniches": str(len(subniches)),
    }
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "assignments": str(assignments_path),
        "detailed_assignments": str(detailed_assignments_path),
        "subniches": str(subniches_path),
        "cluster_summary": str(summary_path),
        "cluster_quality": str(quality_path),
        "manual_review": str(manual_review_path),
        "projection": str(projection_path),
        "metadata": str(metadata_path),
        "figure": config.output.figure_path,
    }


def main() -> None:
    args = build_parser().parse_args()
    outputs = run_pipeline(
        input_path=args.input,
        config_path=args.config,
        prefer_fallback_embedder=args.prefer_fallback_embedder,
    )
    for key, path in outputs.items():
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
