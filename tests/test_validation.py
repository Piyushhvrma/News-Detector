import math

import pytest

from core.validation import (
    InvalidAnalysisError,
    normalize_analysis,
    normalize_score,
    normalize_text_list,
    normalize_verdict,
    parse_model_json,
)


# ------------------------------------------------------------------ parse_model_json

@pytest.mark.parametrize("raw", [
    '{"verdict": "Fake"}',
    '```json\n{"verdict": "Fake"}\n```',
    'Here is the analysis: {"verdict": "Fake"} Hope this helps.',
    '[{"verdict": "Fake"}]',
])
def test_parse_tolerates_wrappers(raw):
    assert parse_model_json(raw) == {"verdict": "Fake"}


@pytest.mark.parametrize("raw", [None, "", "   ", "not json", '{"verdict": ', "[1, 2]", '"text"', 42])
def test_parse_rejects_unusable_output(raw):
    with pytest.raises(InvalidAnalysisError):
        parse_model_json(raw)


# ------------------------------------------------------------------ scores

@pytest.mark.parametrize("value, expected", [
    (80, 80), (80.6, 81), ("80", 80), ("80%", 80), (" 75 / 100", 75), ("8/10", 80),
    ("8 out of 10", 80), (0.85, 85), ("0.85", 85), (150, 100), (-20, 0), ("score: 65", 65),
    ([42], 42), (0, 0), (1, 1), (100, 100),
])
def test_scores_are_coerced_and_clamped(value, expected):
    assert normalize_score(value) == expected


@pytest.mark.parametrize("value", [None, True, False, "high", "", {}, [], [1, 2],
                                   {"value": 5}, math.nan, math.inf])
def test_unusable_scores_become_none(value):
    assert normalize_score(value) is None


# ------------------------------------------------------------------ verdicts

@pytest.mark.parametrize("value, expected", [
    ("Credible", "Credible"), ("credible", "Credible"), ("FAKE", "Fake"),
    ("Questionable", "Questionable"), ("Likely True", "Credible"), ("Real", "Credible"),
    ("False", "Fake"), ("Fabricated", "Fake"), ("Not credible", "Fake"),
    ("Misleading", "Questionable"), ("Partially true", "Questionable"),
    ("Unverified", "Questionable"), ("Not fake", "Credible"), ("Credible.", "Credible"),
    (["Fake"], "Fake"), ({"label": "Credible"}, "Credible"),
])
def test_verdicts_are_normalized(value, expected):
    label, recognized = normalize_verdict(value)
    assert (label, recognized) == (expected, True)


@pytest.mark.parametrize("value", [None, "", "banana", 7, [], {}, {"x": 1}])
def test_unknown_verdicts_fall_back(value):
    assert normalize_verdict(value) == ("Questionable", False)


# ------------------------------------------------------------------ lists

def test_text_lists_accept_any_shape():
    assert normalize_text_list(None) == []
    assert normalize_text_list("single finding") == ["single finding"]
    assert normalize_text_list("- one\n- two\n\n3. three") == ["one", "two", "three"]
    assert normalize_text_list(["a", None, "", 5, {"k": "v"}, ["x", "y"], "a"]) == [
        "a", "5", "k: v", "x; y"]
    assert normalize_text_list({"source": "missing"}) == ["source: missing"]
    assert len(normalize_text_list([str(i) for i in range(50)])) == 10


# ------------------------------------------------------------------ whole analysis

def test_valid_analysis_passes_through():
    result = normalize_analysis({
        "category": "Politics", "authenticity_score": 72, "bias_score": 35,
        "verdict": "Credible", "headline_status": "Fine.",
        "key_findings": ["Named sources"], "red_flags": [],
    })
    assert result["verdict"] == "Credible" and result["authenticity_score"] == 72
    assert result["validation_notes"] == []


def test_messy_analysis_is_repaired_without_crashing():
    result = normalize_analysis({
        "Verdict": "totally bogus label", "Authenticity Score": "N/A", "bias_score": "90%",
        "headline_status": None, "key_findings": "only one string", "red_flags": None,
        "category": ["Tech", "Science"],
    })
    assert result["verdict"] == "Questionable"
    assert result["authenticity_score"] is None and result["bias_score"] == 90
    assert result["headline_status"] == ""
    assert result["key_findings"] == ["only one string"] and result["red_flags"] == []
    assert result["category"] == "Tech; Science"
    assert len(result["validation_notes"]) == 3  # verdict, authenticity, explanation


def test_missing_fields_get_defaults_and_notes():
    result = normalize_analysis({"verdict": "Fake"})
    assert result["category"] == "General"
    assert result["authenticity_score"] is None and result["bias_score"] is None
    assert result["key_findings"] == [] and result["red_flags"] == []
    assert result["validation_notes"]


def test_nested_payload_is_unwrapped():
    assert normalize_analysis({"analysis": {"verdict": "Fake"}})["verdict"] == "Fake"


@pytest.mark.parametrize("data", [None, "text", [], 5, {}, {"unrelated": 1}])
def test_unrecognizable_payload_raises(data):
    with pytest.raises(InvalidAnalysisError):
        normalize_analysis(data)


def test_normalization_is_idempotent():
    once = normalize_analysis({"verdict": "nonsense", "authenticity_score": "77"})
    twice = normalize_analysis(once)
    assert twice == once


def test_long_text_is_truncated():
    result = normalize_analysis({"verdict": "Fake", "headline_status": "x" * 10_000})
    assert len(result["headline_status"]) == 2000
