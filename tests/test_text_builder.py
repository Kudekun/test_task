import pandas as pd

from src.text_builder import build_composite_text


def test_build_composite_text_contains_key_sections() -> None:
    row = pd.Series(
        {
            "trackName": "Headshot Pro",
            "overview": "Generate professional portraits with AI.",
            "features_text": "AI headshots; wardrobe presets",
            "description": "For LinkedIn and business profile photos.",
        }
    )

    text = build_composite_text(row)
    assert "App name: Headshot Pro." in text
    assert "Overview: Generate professional portraits with AI." in text
    assert "Core features: AI headshots; wardrobe presets" in text

