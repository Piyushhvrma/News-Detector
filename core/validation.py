"""Validation and normalization of the model's JSON analysis.

The model is asked for this shape (the schema the UI already renders)::

    {
      "category": str,
      "authenticity_score": int 0-100,
      "bias_score": int 0-100,
      "verdict": "Credible" | "Questionable" | "Fake",
      "headline_status": str,
      "key_findings": [str],
      "red_flags": [str]
    }

JSON mode guarantees syntactically valid JSON, not this shape, so every field is
coerced here. ``normalize_analysis`` never raises for odd field values; it only
raises ``InvalidAnalysisError`` when the payload has no recognizable fields at all.
It is idempotent, so results can be re-validated safely at render time.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping, Optional

VERDICTS = ("Credible", "Questionable", "Fake")
DEFAULT_VERDICT = "Questionable"
DEFAULT_CATEGORY = "General"

EXPECTED_FIELDS = (
    "category",
    "authenticity_score",
    "bias_score",
    "verdict",
    "headline_status",
    "key_findings",
    "red_flags",
)

MAX_TEXT_CHARS = 2000
MAX_LIST_ITEMS = 10
MAX_LIST_ITEM_CHARS = 500

_FIELD_ALIASES = {
    "authenticity": "authenticity_score",
    "authenticity_index": "authenticity_score",
    "credibility_score": "authenticity_score",
    "bias": "bias_score",
    "findings": "key_findings",
    "flags": "red_flags",
    "topic": "category",
    "topic_category": "category",
    "explanation": "headline_status",
    "analysis": "headline_status",
}

# Checked in this order; first match wins.
_VERDICT_RULES = (
    ("Questionable", ("question", "mislead", "mixed", "partial", "unverif", "uncertain",
                      "unclear", "doubt", "dubious", "suspicious", "inconclusive",
                      "unproven", "satire", "opinion", "biased")),
    ("Credible", ("not fake", "not false")),
    ("Fake", ("not credible", "not true", "not real", "not accurate", "not reliable",
              "unreliable", "inaccurate", "untrue", "incorrect")),
    ("Fake", ("fake", "false", "fabricat", "hoax", "fraud", "disinformation",
              "misinformation", "debunked", "made up")),
    ("Credible", ("credible", "real", "true", "accurate", "reliable", "authentic",
                  "legit", "verified", "factual", "trustworthy", "genuine")),
)

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_RATIO_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(?:/|out of)\s*(\d+(?:\.\d+)?)", re.I)
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


class InvalidAnalysisError(ValueError):
    """The model output cannot be turned into an analysis at all."""


def parse_model_json(raw: Any) -> dict:
    """Parse the model's response into a dict, tolerating code fences and stray text."""
    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str) or not raw.strip():
        raise InvalidAnalysisError("The model returned an empty response.")

    text = _FENCE_RE.sub("", raw.strip()).strip()
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, dict):
            return data
        if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
            return data[0]
    raise InvalidAnalysisError("The model response is not a JSON object.")


def normalize_score(value: Any) -> Optional[int]:
    """Coerce a 0-100 score. Returns None when no number can be recovered."""
    if value is None or isinstance(value, bool):
        return None
    number: Optional[float] = None
    if isinstance(value, (int, float)):
        number = float(value)
        if 0 < number < 1 and not number.is_integer():
            number *= 100  # a 0-1 fraction such as 0.85
    elif isinstance(value, str):
        ratio = _RATIO_RE.match(value)
        if ratio and float(ratio.group(2)) > 0:
            number = float(ratio.group(1)) / float(ratio.group(2)) * 100
        else:
            match = _NUMBER_RE.search(value)
            if match:
                number = float(match.group())
                if 0 < number < 1 and "%" not in value and not number.is_integer():
                    number *= 100
    elif isinstance(value, (list, tuple)) and len(value) == 1:
        return normalize_score(value[0])

    if number is None or math.isnan(number) or math.isinf(number):
        return None
    return int(round(min(100.0, max(0.0, number))))


def normalize_verdict(value: Any) -> tuple[str, bool]:
    """Map a free-form verdict onto VERDICTS. Returns (label, recognized)."""
    if isinstance(value, (list, tuple)) and value:
        return normalize_verdict(value[0])
    if isinstance(value, Mapping):
        for key in ("label", "verdict", "value"):
            if key in value:
                return normalize_verdict(value[key])
        return DEFAULT_VERDICT, False
    if not isinstance(value, str) or not value.strip():
        return DEFAULT_VERDICT, False

    text = re.sub(r"[^a-z ]+", " ", value.lower())
    text = re.sub(r"\s+", " ", text).strip()
    for verdict in VERDICTS:
        if text == verdict.lower():
            return verdict, True
    for verdict, needles in _VERDICT_RULES:
        if any(needle in text for needle in needles):
            return verdict, True
    return DEFAULT_VERDICT, False


def normalize_text(value: Any, default: str = "", max_len: int = MAX_TEXT_CHARS) -> str:
    """Coerce any JSON value to a single trimmed string."""
    if value is None:
        text = ""
    elif isinstance(value, str):
        text = value
    elif isinstance(value, bool):
        text = "Yes" if value else "No"
    elif isinstance(value, (int, float)):
        text = "" if (isinstance(value, float) and not math.isfinite(value)) else str(value)
    elif isinstance(value, Mapping):
        text = "; ".join(
            f"{k}: {normalize_text(v, max_len=max_len)}" for k, v in value.items()
            if normalize_text(v, max_len=max_len)
        )
    elif isinstance(value, (list, tuple)):
        text = "; ".join(t for t in (normalize_text(v, max_len=max_len) for v in value) if t)
    else:
        text = str(value)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return default
    if len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    return text


def normalize_text_list(value: Any) -> list[str]:
    """Coerce any JSON value to a list of short, non-empty strings."""
    if value is None:
        items: list[Any] = []
    elif isinstance(value, str):
        items = value.splitlines() if "\n" in value else [value]
    elif isinstance(value, Mapping):
        items = [f"{k}: {normalize_text(v)}" for k, v in value.items() if normalize_text(v)]
    elif isinstance(value, (list, tuple, set)):
        items = list(value)
    else:
        items = [value]

    result: list[str] = []
    for item in items:
        text = normalize_text(item, max_len=MAX_LIST_ITEM_CHARS)
        if isinstance(item, str):
            text = _BULLET_RE.sub("", text).strip()
        if text and text not in result:
            result.append(text)
        if len(result) >= MAX_LIST_ITEMS:
            break
    return result


def _canonical_key(key: Any) -> str:
    canonical = re.sub(r"[\s\-]+", "_", str(key).strip().lower())
    return _FIELD_ALIASES.get(canonical, canonical)


def _canonicalize(data: Mapping) -> dict:
    result: dict = {}
    for key, value in data.items():
        canonical = _canonical_key(key)
        result.setdefault(canonical, value)
    return result


def normalize_analysis(data: Any) -> dict:
    """Return a dict with every EXPECTED_FIELDS key in a render-safe type.

    Adds ``validation_notes``: human-readable notes about anything that was
    missing or had to be replaced.
    """
    if not isinstance(data, Mapping):
        raise InvalidAnalysisError("The analysis is not a JSON object.")

    fields = _canonicalize(data)
    # Unwrap a lone wrapper object such as {"analysis": {...}} or {"result": {...}}.
    if len(data) == 1:
        (only,) = data.values()
        if isinstance(only, Mapping):
            nested = _canonicalize(only)
            if any(name in nested for name in EXPECTED_FIELDS):
                fields = nested
    if not any(name in fields for name in EXPECTED_FIELDS):
        raise InvalidAnalysisError("The analysis contains none of the expected fields.")

    previous_notes = data.get("validation_notes")
    notes: list[str] = (
        [str(n) for n in previous_notes] if isinstance(previous_notes, list) else []
    )

    def note(message: str) -> None:
        if message not in notes:
            notes.append(message)

    verdict, recognized = normalize_verdict(fields.get("verdict"))
    if "verdict" not in fields or fields.get("verdict") in (None, ""):
        note(f"No verdict was returned; showing '{DEFAULT_VERDICT}'.")
    elif not recognized:
        note(f"The verdict was not recognized; showing '{DEFAULT_VERDICT}'.")

    scores = {}
    for name, label in (("authenticity_score", "authenticity"), ("bias_score", "bias")):
        scores[name] = normalize_score(fields.get(name))
        if scores[name] is None:
            note(f"The {label} score was missing or invalid.")

    headline_status = normalize_text(fields.get("headline_status"))
    if not headline_status:
        note("No explanation was returned.")

    return {
        "category": normalize_text(fields.get("category"), default=DEFAULT_CATEGORY, max_len=80),
        "authenticity_score": scores["authenticity_score"],
        "bias_score": scores["bias_score"],
        "verdict": verdict,
        "headline_status": headline_status,
        "key_findings": normalize_text_list(fields.get("key_findings")),
        "red_flags": normalize_text_list(fields.get("red_flags")),
        "validation_notes": notes,
    }
