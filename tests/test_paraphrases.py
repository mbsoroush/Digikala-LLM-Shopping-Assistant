import json
from pathlib import Path

from digikala_assistant.evaluation.schema import load_items

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "evals/golden/candidates/search.jsonl"
PARAPHRASES = ROOT / "evals/golden/paraphrases.json"

CHEAP_MARKERS = (
    "ارزان",
    "ارزون",
    "گرون نباشه",
    "گران نباشه",
    "قیمت",
    "کم\u200cهزینه",
    "اقتصادی",
)
STRONG_MARKERS = ("خیلی", "عالی")


def _load():
    items = load_items(CANDIDATES)
    paraphrases = json.loads(PARAPHRASES.read_text(encoding="utf-8"))
    return items, paraphrases


def test_every_candidate_has_paraphrases_and_no_extras():
    items, paraphrases = _load()
    assert set(paraphrases) == {item.id for item in items}
    for texts in paraphrases.values():
        assert texts
        assert all(isinstance(text, str) and len(text) >= 8 for text in texts)


def test_paraphrases_are_new_and_unique():
    items, paraphrases = _load()
    originals = {item.id: item.query for item in items}
    flat = [text for texts in paraphrases.values() for text in texts]
    assert len(flat) == len(set(flat))
    for item_id, texts in paraphrases.items():
        assert all(text != originals[item_id] for text in texts)


def test_paraphrases_keep_the_intent():
    items, paraphrases = _load()
    for item in items:
        intent = item.structured_intent
        cheap = intent["price_band"] == "cheap"
        strong = intent["min_recommend_rate"] >= 0.85
        for text in paraphrases[item.id]:
            assert any(marker in text for marker in CHEAP_MARKERS) == cheap, item.id
            assert any(marker in text for marker in STRONG_MARKERS) == strong, item.id
