import pytest
from duckduckgo_search.exceptions import RatelimitException, TimeoutException

from core.search import SearchError, article_id, normalize_results, search_news

STORIES = [
    {"title": "A", "body": "alpha", "url": "https://news.example/a", "source": "Wire"},
    {"title": "B", "body": "beta", "url": "https://news.example/b", "source": None},
    {"title": "A again", "body": "dup", "url": "https://news.example/a"},
    {"title": "", "body": "no title or url", "url": ""},
    "not a dict",
    {"title": "No URL", "body": "text"},
]


def test_results_are_normalized_and_deduplicated():
    results = normalize_results(STORIES)
    assert [r["title"] for r in results] == ["A", "B", "No URL"]
    assert results[1]["source"] == ""
    assert len({r["id"] for r in results}) == 3


def test_article_id_is_stable_and_url_based():
    a = article_id({"url": "https://news.example/a", "title": "x"})
    b = article_id({"url": "https://news.example/a", "title": "changed title"})
    c = article_id({"url": "https://news.example/c", "title": "x"})
    assert a == b != c


def test_search_returns_normalized_results(fake_ddgs):
    fake_ddgs.results = STORIES
    results = search_news("  cricket   news ", max_results=6)
    assert fake_ddgs.calls == ["cricket news"]
    assert [r["title"] for r in results] == ["A", "B", "No URL"]


def test_empty_query_does_not_search(fake_ddgs):
    with pytest.raises(SearchError) as info:
        search_news("   ")
    assert info.value.kind == "empty_query" and fake_ddgs.calls == []


@pytest.mark.parametrize("error, kind", [
    (RatelimitException("202 Ratelimit"), "rate_limit"),
    (TimeoutException("timeout"), "timeout"),
    (RuntimeError("boom"), "failed"),
])
def test_search_failures_are_reported(fake_ddgs, error, kind):
    fake_ddgs.error = error
    with pytest.raises(SearchError) as info:
        search_news("topic")
    assert info.value.kind == kind


def test_unavailable_package(monkeypatch):
    import core.search

    monkeypatch.setattr(core.search, "DDG_AVAILABLE", False)
    with pytest.raises(SearchError) as info:
        search_news("topic")
    assert info.value.kind == "unavailable"
