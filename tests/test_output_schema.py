from src.schemas import SubNiche


def test_subniche_schema_accepts_valid_payload() -> None:
    item = SubNiche(
        sub_niche_name="AI Headshot Generator",
        sub_niche_description="Apps that generate professional profile headshots from selfies.",
        competitors=["Headshot Pro", "Studio AI"],
    )
    assert item.sub_niche_name == "AI Headshot Generator"

