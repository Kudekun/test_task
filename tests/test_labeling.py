import pandas as pd

from src.config import LabelingConfig
from src.labeling import label_clusters


def _cluster_frame(track_names: list[str], overviews: list[str], composite_texts: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trackName": track_names,
            "overview": overviews,
            "composite_text": composite_texts,
            "cluster_id": [0] * len(track_names),
        }
    )


def test_news_apps_are_not_labeled_as_email_clients() -> None:
    frame = _cluster_frame(
        track_names=["Daily Mail: Breaking News", "Reuters - Breaking World News"],
        overviews=[
            "Breaking news coverage, live updates, and global headlines.",
            "World news and daily journalism updates.",
        ],
        composite_texts=[
            "App name: Daily Mail. Overview: breaking news, live updates, world news, journalism.",
            "App name: Reuters. Overview: world news, journalism, breaking news.",
        ],
    )

    labeled, subniches = label_clusters(frame, LabelingConfig())
    assert labeled["sub_niche_name"].iloc[0] == "News Apps"
    assert subniches[0].sub_niche_name == "News Apps"


def test_party_and_drinking_apps_are_not_labeled_as_tattoo_apps() -> None:
    frame = _cluster_frame(
        track_names=["Drinkin - Adult Party Games", "Picolo · Party game"],
        overviews=[
            "Party games for drinking nights with friends.",
            "Party game and truth or dare activities.",
        ],
        composite_texts=[
            "App name: Drinkin. Overview: party games for drinking nights and social challenges.",
            "App name: Picolo. Overview: party game for friends, truth or dare, drinking prompts.",
        ],
    )

    labeled, _ = label_clusters(frame, LabelingConfig())
    assert labeled["sub_niche_name"].iloc[0] != "AI Tattoo Design Apps"


def test_tracker_apps_need_location_signal_for_family_tracking_label() -> None:
    frame = _cluster_frame(
        track_names=["Vivino: Drink The Right Wine", "StoryGraph: Reading Tracker"],
        overviews=[
            "Track wines, ratings, and cellar collections.",
            "Track books, reading progress, and reviews.",
        ],
        composite_texts=[
            "App name: Vivino. Overview: wine tracker, cellar, ratings, tasting notes.",
            "App name: StoryGraph. Overview: reading tracker, books, reading progress.",
        ],
    )

    labeled, _ = label_clusters(frame, LabelingConfig())
    assert labeled["sub_niche_name"].iloc[0] != "Family Location Tracker Apps"


def test_history_vault_is_not_labeled_as_photo_vault() -> None:
    frame = _cluster_frame(
        track_names=["HISTORY Vault", "Curiosity Stream"],
        overviews=[
            "Streaming documentaries and history series.",
            "Documentary streaming service for science and history content.",
        ],
        composite_texts=[
            "App name: HISTORY Vault. Overview: streaming documentaries, history shows, series.",
            "App name: Curiosity Stream. Overview: documentary streaming, science, history shows.",
        ],
    )

    labeled, _ = label_clusters(frame, LabelingConfig())
    assert labeled["sub_niche_name"].iloc[0] != "Photo Vault Apps"
