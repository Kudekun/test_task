from src.preprocessing import clean_text, normalize_features, safe_to_list


def test_clean_text_removes_html_and_noise() -> None:
    value = "<p>Best app</p>\nSubscribe now and download now"
    assert clean_text(value) == "Best app and"


def test_safe_to_list_parses_stringified_list() -> None:
    value = "['AI photos', 'Background remove']"
    assert safe_to_list(value) == ["AI photos", "Background remove"]


def test_normalize_features_deduplicates() -> None:
    value = ["AI edit", "AI edit", "Portrait touch up"]
    assert normalize_features(value, max_items=10) == ["AI edit", "Portrait touch up"]

