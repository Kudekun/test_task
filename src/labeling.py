from __future__ import annotations

import re
from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from src.config import LabelingConfig
from src.schemas import SubNiche


COMMON_CLUSTER_WORDS = {
    "app",
    "apps",
    "using",
    "tool",
    "tools",
    "mobile",
    "features",
    "users",
    "user",
    "designed",
    "ideal",
    "looking",
    "provides",
    "offers",
    "helps",
    "make",
    "create",
    "generate",
    "generator",
    "based",
    "daily",
    "best",
    "smart",
    "simple",
    "easy",
    "pro",
}

GENERIC_NAME_WORDS = {
    "app",
    "apps",
    "photo",
    "photos",
    "video",
    "videos",
    "design",
    "maker",
    "makers",
    "friends",
    "chat",
    "social",
    "personalized",
    "beauty",
    "body",
    "content",
    "real",
    "services",
    "service",
}

RULES: list[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = [
    (
        "AI Meeting Note Takers",
        "Apps that record, transcribe, summarize, and organize meetings, lectures, or voice notes with AI.",
        ("meeting note", "meeting notes", "meeting minute", "meeting minutes", "transcribe", "transcription"),
        ("meeting", "notes"),
    ),
    (
        "Photo Vault Apps",
        "Apps focused on hiding, locking, and protecting private photos or videos in a secure vault.",
        ("photo vault", "private photo", "hide photos", "hidden photos", "secret photos"),
        ("vault", "photo"),
    ),
    (
        "AI Headshot Generators",
        "Apps that generate professional or stylized headshots from selfies for profiles, resumes, or social media.",
        ("headshot", "business portrait", "linkedin photo", "profile photo"),
        ("headshot",),
    ),
    (
        "AI Face Animation Apps",
        "Apps that animate faces or still portraits into talking, singing, or expressive videos.",
        ("face animator", "photo animator", "face dance", "animate photos", "avatarify"),
        ("animate", "photo"),
    ),
    (
        "Face Swap Video Apps",
        "Apps for swapping faces in photos and videos or creating AI face-replacement clips.",
        ("face swap", "swap face", "reface", "duoface"),
        ("face", "swap"),
    ),
    (
        "AI Tattoo Design Apps",
        "Apps that generate tattoo ideas, previews, or custom tattoo concepts using AI-assisted design tools.",
        ("tattoo", "tattoo design", "tattoo generator", "inkhunter"),
        ("tattoo",),
    ),
    (
        "AI Music Generation Apps",
        "Apps for generating songs, covers, vocals, or instrumental tracks with AI.",
        ("ai song", "ai music", "song generator", "cover generator", "music generator"),
        ("song", "generator"),
    ),
    (
        "AI Video Generator Apps",
        "Apps for generating or editing AI videos, reels, and motion content from prompts, images, or short clips.",
        ("ai video", "video generator", "text to video", "reels editor", "kling ai", "invideo ai"),
        ("video", "ai"),
    ),
    (
        "Fax Apps",
        "Apps that let users send, receive, or manage faxes directly from mobile devices.",
        ("send fax", "receive fax", "fax from iphone", "ifax", "efax"),
        ("fax",),
    ),
    (
        "Email Client Apps",
        "Mobile email apps for managing inboxes, calendars, and multi-account communication workflows.",
        ("email", "gmail", "outlook", "mailbox", "proton mail", "yahoo mail", "edison mail", "spark mail"),
        ("inbox", "email"),
    ),
    (
        "News Apps",
        "Apps for breaking news, daily journalism, live updates, and personalized news feeds.",
        ("breaking news", "world news", "daily news", "journalism", "news feed", "newspaper"),
        ("news",),
    ),
    (
        "Live TV Streaming Apps",
        "Apps focused on watching live TV channels, cable replacements, and always-on streaming feeds.",
        ("live tv", "stream live tv", "tv channels", "watch live", "channel guide"),
        ("live", "tv"),
    ),
    (
        "Short Drama Streaming Apps",
        "Apps centered on short-form serialized dramas, reel-style episodes, and mobile-first scripted video content.",
        ("short drama", "short dramas", "drama shorts", "reel shorts", "mini drama", "short series"),
        ("drama", "short"),
    ),
    (
        "TV & Video Streaming Apps",
        "Subscription streaming services for watching movies, shows, live TV channels, and on-demand entertainment.",
        ("live tv", "stream live tv", "watch shows", "stream movies", "tv channels", "video streaming"),
        ("streaming", "tv"),
    ),
    (
        "Cloud Storage & File Sync Apps",
        "Apps for backing up, syncing, organizing, and sharing files or photos across devices.",
        ("cloud storage", "file sync", "backup files", "drive", "onedrive", "dropbox", "google drive"),
        ("backup", "cloud"),
    ),
    (
        "Photo Cleaner Apps",
        "Apps for cleaning duplicate photos and videos, decluttering camera rolls, and freeing storage space.",
        ("photo cleaner", "duplicate photos", "camera roll", "clean storage", "gallery cleaner", "cleanup storage"),
        ("cleanup", "storage"),
    ),
    (
        "QR Code Scanner Apps",
        "Apps for scanning QR codes and barcodes, generating codes, and quickly opening encoded links or content.",
        ("qr code", "barcode", "code reader", "qr scanner", "barcode scan"),
        ("qr", "code"),
    ),
    (
        "Phone Data Transfer Apps",
        "Apps for migrating contacts, photos, videos, and other content from one phone to another.",
        ("copy my data", "mobiletrans", "phone transfer", "transfer my data", "switch to new phone"),
        ("transfer", "phone"),
    ),
    (
        "PDF Scanner Apps",
        "Document scanning apps that convert paper pages, receipts, or notes into PDFs with OCR and export tools.",
        ("scanner", "scan pdf", "ocr", "document scanner", "receipt scanner"),
        ("scan", "document"),
    ),
    (
        "Office Document Editors",
        "Office productivity apps for editing Word, Excel, PowerPoint, PDF, and other work documents on mobile.",
        ("word", "excel", "powerpoint", "office", "spreadsheet", "presentation"),
        ("document", "edit"),
    ),
    (
        "TV Remote Control Apps",
        "Apps that turn phones into universal remotes for smart TVs, streaming boxes, and connected home entertainment devices.",
        ("tv remote", "universal remote", "smart tv remote", "roku remote"),
        ("remote", "tv"),
    ),
    (
        "Screen Mirroring to TV Apps",
        "Apps that cast or mirror iPhone and iPad screens, videos, and web content to smart TVs and streaming devices.",
        ("screen mirroring", "screen cast", "chromecast", "cast to tv", "mirror to tv"),
        ("mirror", "tv"),
    ),
    (
        "VPN Apps",
        "Apps that provide VPN connections, private browsing, and location masking for mobile users.",
        ("vpn", "proxy", "private browsing", "secure browser"),
        ("vpn",),
    ),
    (
        "Language Learning Apps",
        "Apps for learning foreign languages through vocabulary, speaking practice, lessons, and spaced repetition.",
        ("learn spanish", "learn english", "vocabulary", "language learning", "speaking practice"),
        ("language", "learn"),
    ),
    (
        "Women's Fitness Apps",
        "Fitness programs designed primarily for women, combining workouts, body transformation plans, and nutrition guidance.",
        ("workout for women", "fitness for women", "women's fitness", "female fitness"),
        ("women", "workout"),
    ),
    (
        "Calorie Counter Apps",
        "Nutrition tracking apps for logging food, calories, macros, and weight-management goals.",
        ("calorie", "macros", "food log", "meal tracker", "myfitnesspal", "fatsecret"),
        ("calorie",),
    ),
    (
        "Heart Rate Monitor Apps",
        "Apps for measuring, monitoring, and tracking heart rate or heart-health signals from mobile devices.",
        ("heart rate", "pulse", "bpm", "heart monitor", "cardiac"),
        ("heart", "rate"),
    ),
    (
        "Family Location Tracker Apps",
        "Apps that let families or close contacts share locations, safety alerts, and movement history.",
        ("family locator", "location sharing", "find my kids", "life360", "gps family"),
        ("family", "location"),
    ),
    (
        "Smart Home Control Apps",
        "Apps used to set up, monitor, and control smart home devices such as cameras, plugs, lights, or routers.",
        ("smart home", "homekit", "camera", "router", "security camera", "tuya", "wyze", "tapo"),
        ("smart", "home"),
    ),
    (
        "Dating Apps",
        "Apps for meeting matches, chatting with singles, and building romantic or casual relationships.",
        ("dating app", "match", "singles", "meet singles", "marriage app"),
        ("dating",),
    ),
    (
        "Translator Apps",
        "Apps for translating voice, text, images, and conversations across languages on mobile.",
        ("translator", "translate", "voice translate", "photo translate", "speech translate"),
        ("translate", "voice"),
    ),
    (
        "Second Phone Number & Texting Apps",
        "Apps that provide secondary numbers, Wi-Fi calling, texting, or business messaging workflows.",
        ("second phone", "phone number", "wifi text", "wifi calling", "text message", "private number"),
        ("text", "call"),
    ),
    (
        "AI Writing Keyboard Apps",
        "Apps that help write, rewrite, or autocomplete messages and text across the mobile keyboard.",
        ("ai keyboard", "writing keyboard", "email writer", "rewrite text", "grammar assistant"),
        ("keyboard", "writing"),
    ),
    (
        "Fiction Reading Apps",
        "Apps centered on serialized fiction, web novels, romance stories, and immersive reading subscriptions.",
        ("webnovel", "romance stories", "fiction", "serial stories", "ebooks"),
        ("novel", "stories"),
    ),
    (
        "Meditation & Mental Wellness Apps",
        "Apps for meditation, sleep, CBT-style exercises, affirmations, and mental wellness routines.",
        ("meditation", "mindfulness", "sleep sounds", "cbt", "affirmations", "mental health"),
        ("mental", "health"),
    ),
    (
        "Book Summary & Reading Tracker Apps",
        "Apps for tracking books, reading progress, and consuming condensed nonfiction or book summaries.",
        ("book summary", "blinkist", "reading tracker", "bookshelf", "book tracker", "booktok"),
        ("book", "tracker"),
    ),
    (
        "Wine Tracking Apps",
        "Apps for tracking wine collections, scanning bottles, discovering labels, and managing cellars.",
        ("wine tracker", "wine searcher", "cellar", "wine ratings", "vivino"),
        ("wine", "tracker"),
    ),
    (
        "Plant Care & Identification Apps",
        "Apps for identifying plants, diagnosing issues, and managing watering or care reminders.",
        ("plant identifier", "plant care", "watering reminder", "diagnose plant", "leafsnap"),
        ("plant", "care"),
    ),
    (
        "AI Photo Enhancer Apps",
        "Apps focused on restoring, enhancing, retouching, or upscaling photos with AI.",
        ("photo enhancer", "enhance photo", "restore photo", "old photos", "photo restore", "remini"),
        ("photo", "enhance"),
    ),
    (
        "Photo Storage Cleaner Apps",
        "Apps focused on cleaning duplicate media, freeing storage, and organizing overloaded photo libraries.",
        ("photo storage", "clean storage", "cleanup storage", "duplicate photos", "cleanup phone"),
        ("storage", "cleaner"),
    ),
    (
        "Smart Home Hub Apps",
        "Apps for controlling smart home ecosystems, connected devices, routines, and home automation hubs.",
        ("smart life", "homekit", "tuya", "kasa smart", "smart home", "alexa"),
        ("smart", "home"),
    ),
    (
        "Home Security Camera Apps",
        "Apps for monitoring home cameras, receiving security alerts, and viewing smart camera feeds.",
        ("security camera", "home security camera", "smart camera", "camera alert", "camera connect"),
        ("camera", "security"),
    ),
    (
        "Video Editing & Enhancement Apps",
        "Apps for editing videos, improving quality, applying effects, and enhancing clips with AI or creative tools.",
        ("video editor", "video editing", "reels editor", "clip editor", "enhance video"),
        ("video", "editor"),
    ),
    (
        "Photo Editing Apps",
        "Apps focused on editing selfies and photos with filters, retouching tools, presets, and creative effects.",
        ("photo editor", "retouch", "filters", "portrait editor", "selfie editor"),
        ("photo", "editor"),
    ),
    (
        "Caller ID & Spam Blocking Apps",
        "Apps that identify unknown callers, block spam calls, and protect users from robocalls.",
        ("caller id", "spam call", "spam blocker", "robocall", "phone lookup"),
        ("spam", "call"),
    ),
    (
        "Music Streaming Apps",
        "Apps for listening to music, podcasts, live audio, and personalized playlists.",
        ("music streaming", "listen to music", "offline music", "playlist", "podcasts"),
        ("music", "streaming"),
    ),
    (
        "Bible & Christian Devotion Apps",
        "Apps for Bible reading, Christian devotionals, prayer routines, and faith-based guided content.",
        ("bible", "christian", "gospel", "scripture", "devotional", "prayer"),
        ("bible",),
    ),
    (
        "Muslim Prayer & Quran Apps",
        "Apps for Quran reading, prayer times, adhan reminders, and Islamic daily practice.",
        ("quran", "athan", "adhan", "muslim prayer", "qibla"),
        ("quran",),
    ),
]


def _normalize_for_match(text: str) -> str:
    lowered = text.lower()
    lowered = re.sub(r"[^a-z0-9+]+", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def _candidate_terms(texts: list[str], top_terms: int) -> list[str]:
    if not texts:
        return []

    vectorizer = TfidfVectorizer(
        stop_words=list(ENGLISH_STOP_WORDS.union(COMMON_CLUSTER_WORDS)),
        ngram_range=(1, 2),
        max_features=1800,
    )
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        return []

    scores = matrix.mean(axis=0).A1
    terms = vectorizer.get_feature_names_out()
    ranked = sorted(zip(terms, scores), key=lambda item: item[1], reverse=True)

    cleaned: list[str] = []
    seen_roots: set[str] = set()
    for term, _ in ranked:
        compact = term.strip().lower()
        if len(compact) < 3:
            continue
        words = [word for word in compact.split() if word not in GENERIC_NAME_WORDS]
        if not words:
            continue
        root = " ".join(word.rstrip("s") for word in words)
        if root in seen_roots:
            continue
        seen_roots.add(root)
        cleaned.append(" ".join(words))
        if len(cleaned) >= top_terms:
            break
    return cleaned


def _titleize(phrase: str) -> str:
    words = re.split(r"\s+", phrase.strip())
    fixed = []
    for word in words:
        if word.lower() == "ai":
            fixed.append("AI")
        elif word.lower() == "tv":
            fixed.append("TV")
        elif word.lower() == "pdf":
            fixed.append("PDF")
        elif word.lower() == "ocr":
            fixed.append("OCR")
        elif word.lower() == "vpn":
            fixed.append("VPN")
        elif word.lower() == "gps":
            fixed.append("GPS")
        else:
            fixed.append(word.capitalize())
    return " ".join(fixed)


def _contains_phrase(context: str, phrase: str) -> bool:
    normalized_phrase = _normalize_for_match(phrase)
    return bool(normalized_phrase and f" {normalized_phrase} " in f" {context} ")


def _contains_any(context: str, keywords: tuple[str, ...]) -> bool:
    return any(_contains_phrase(context, keyword) for keyword in keywords)


def _contains_all(context: str, keywords: tuple[str, ...]) -> bool:
    return all(_contains_phrase(context, keyword) for keyword in keywords)


def _choose_rule_based_label(terms: list[str], app_names: list[str]) -> tuple[str | None, str | None]:
    context = _normalize_for_match(" ".join(terms + [name.lower() for name in app_names[:20]]))
    best_match: tuple[int, str, str] | None = None

    # Правила використовуються тільки для інтерпретації вже знайденого кластера, а не для побудови самого кластера.
    for name, description, any_keywords, all_keywords in RULES:
        score = 0
        if any_keywords:
            score += sum(1 for keyword in any_keywords if _contains_phrase(context, keyword))
        if all_keywords and _contains_all(context, all_keywords):
            score += len(all_keywords) + 1
        if score <= 0:
            continue
        if best_match is None or score > best_match[0]:
            best_match = (score, name, description)
    if best_match is None:
        return None, None
    return best_match[1], best_match[2]


def _root_token(word: str) -> str:
    return word.lower().rstrip("s")


def _fallback_name(terms: list[str], max_words: int) -> str:
    selected: list[str] = []
    seen_roots: set[str] = set()

    for term in terms:
        term_words = [word for word in term.split() if word not in GENERIC_NAME_WORDS]
        if not term_words:
            continue
        compact_words: list[str] = []
        for word in term_words:
            root = _root_token(word)
            if root in seen_roots:
                continue
            seen_roots.add(root)
            compact_words.append(word)
        if compact_words:
            selected.append(" ".join(compact_words))
        if len(" ".join(selected).split()) >= max_words:
            break

    words = " ".join(selected).split()[:max_words]
    if not words:
        return "Unclassified Competitor Cluster"
    name = _titleize(" ".join(words))
    if not name.endswith("Apps"):
        name = f"{name} Apps"
    return name


def _build_description(name: str, terms: list[str]) -> str:
    focus_terms = [term for term in terms[:4] if term]
    if not focus_terms:
        return "Apps grouped into a narrow competitor cluster that should be reviewed manually."
    lead = ", ".join(focus_terms[:3])
    return f"Apps in this cluster appear to compete around {lead}, with a shared mobile use case and overlapping positioning."


def _generic_term_count(name: str) -> int:
    tokens = [_root_token(token) for token in _normalize_for_match(name).split()]
    return sum(1 for token in tokens if token in GENERIC_NAME_WORDS)


def _specific_term_count(name: str) -> int:
    tokens = [_root_token(token) for token in _normalize_for_match(name).split()]
    return sum(1 for token in tokens if token not in GENERIC_NAME_WORDS and token not in {"ai"})


def _ensure_unique_name(name: str, terms: list[str], used_names: Counter[str]) -> str:
    used_names[name] += 1
    if used_names[name] == 1:
        return name

    suffix = next((term for term in terms if len(term.split()) <= 2), None)
    if suffix:
        candidate = f"{name} - {_titleize(suffix)}"
        used_names[candidate] += 1
        return candidate
    candidate = f"{name} Cluster {used_names[name]}"
    used_names[candidate] += 1
    return candidate


def label_clusters(frame: pd.DataFrame, config: LabelingConfig) -> tuple[pd.DataFrame, list[SubNiche]]:
    labeled = frame.copy()
    subniches: list[SubNiche] = []
    used_names: Counter[str] = Counter()

    labeled["sub_niche_name"] = None
    labeled["sub_niche_description"] = None
    labeled["dominant_terms"] = None
    labeled["generic_name_flag"] = False

    cluster_ids = sorted({int(value) for value in labeled["cluster_id"].unique() if int(value) >= 0})
    for cluster_id in cluster_ids:
        cluster_rows = labeled[labeled["cluster_id"] == cluster_id]
        texts = cluster_rows["composite_text"].fillna("").tolist()
        overviews = cluster_rows["overview"].fillna("").tolist() if "overview" in cluster_rows.columns else []
        app_names = cluster_rows["trackName"].fillna("").tolist()

        terms = _candidate_terms(texts, top_terms=max(config.top_terms, 8))
        rule_name, rule_description = _choose_rule_based_label(terms, app_names)
        raw_name = rule_name or _fallback_name(terms, max_words=config.max_name_words)
        name = _ensure_unique_name(raw_name, terms, used_names)
        # Якщо жодне правило не спрацювало, беремо найсильніші терми кластера замість того, щоб лишити нішу без назви.
        description = rule_description or _build_description(name, terms)
        dominant_terms = ", ".join(terms[: min(4, len(terms))])
        generic_flag = _generic_term_count(raw_name) >= 2 and _specific_term_count(raw_name) == 0

        labeled.loc[labeled["cluster_id"] == cluster_id, "sub_niche_name"] = name
        labeled.loc[labeled["cluster_id"] == cluster_id, "sub_niche_description"] = description
        labeled.loc[labeled["cluster_id"] == cluster_id, "dominant_terms"] = dominant_terms
        labeled.loc[labeled["cluster_id"] == cluster_id, "generic_name_flag"] = generic_flag

        competitors = sorted({app for app in app_names if app})
        if not competitors:
            continue
        subniches.append(
            SubNiche(
                sub_niche_name=name,
                sub_niche_description=description,
                competitors=competitors,
            )
        )

    labeled["sub_niche_name"] = labeled["sub_niche_name"].fillna("Noise / Unclassified")
    labeled["sub_niche_description"] = labeled["sub_niche_description"].fillna(
        "Low-confidence or mixed apps that should be reviewed manually."
    )
    labeled["dominant_terms"] = labeled["dominant_terms"].fillna("")
    labeled["generic_name_flag"] = labeled["generic_name_flag"].fillna(False)
    return labeled, subniches
