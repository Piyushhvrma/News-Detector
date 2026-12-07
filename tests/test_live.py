"""Opt-in checks against the real services. Skipped unless RUN_LIVE_TESTS=1.

    RUN_LIVE_TESTS=1 python -m pytest tests/test_live.py -v

The Groq test also needs GROQ_API_KEY (from the environment, .env or Streamlit
secrets) and makes ONE small billable request. DuckDuckGo may rate-limit; that
is reported as a skip, not a failure, because the app handles it by design.
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run live checks"
)

SAMPLE_TEXT = (
    "The city council voted on Tuesday to approve funding for a new pedestrian bridge "
    "across the river. Officials said construction will begin next spring."
)


def test_live_groq_analysis():
    from core.config import load_settings
    from core.llm import analyze_content
    from core.validation import VERDICTS

    settings = load_settings()
    if not settings.has_api_key:
        pytest.skip("GROQ_API_KEY is not configured")
    result = analyze_content(SAMPLE_TEXT, settings=settings)
    assert result["verdict"] in VERDICTS
    assert result["authenticity_score"] is None or 0 <= result["authenticity_score"] <= 100
    assert isinstance(result["key_findings"], list)
    print(f"\nmodel={settings.model} verdict={result['verdict']} "
          f"authenticity={result['authenticity_score']} notes={result['validation_notes']}")


def test_live_news_search():
    from core.search import SearchError, search_news

    try:
        results = search_news("India news", max_results=5)
    except SearchError as exc:
        # Service-side refusals are handled by the app with a message; report, don't fail.
        pytest.skip(f"DuckDuckGo unavailable right now ({exc.kind}): {exc.user_message}")
    assert results and all(r["title"] and r["id"] for r in results)


def test_live_article_extraction():
    """At least one of several real news articles (from a live search) must extract cleanly.

    Individual sites may block automated readers or need JavaScript; the app reports
    those with a clear message, so only a total failure is treated as a problem.
    """
    from core.extraction import ExtractionError, extract_article
    from core.search import SearchError, search_news

    try:
        urls = [r["url"] for r in search_news("India news", max_results=8) if r["url"]][:5]
    except SearchError as exc:
        pytest.skip(f"news search unavailable for picking live URLs ({exc.kind})")
    outcomes = {}
    for url in urls:
        try:
            article = extract_article(url)
            outcomes[url] = f"ok ({len(article.text)} chars, {article.method})"
            assert "<script" not in article.text
        except ExtractionError as exc:
            outcomes[url] = f"refused: {exc.kind}"
    print("\n" + "\n".join(f"  {u} -> {o}" for u, o in outcomes.items()))
    assert any(o.startswith("ok") for o in outcomes.values()), outcomes
