import pytest

from core.search import SearchError, article_id, normalize_results, search_news
from tests.conftest import RatelimitException, TimeoutException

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


def test_real_ddgs_exception_names_map_correctly(fake_ddgs):
    """The mapping is by class name; check it against the installed package's classes."""
    exceptions = pytest.importorskip("ddgs.exceptions")
    for error, kind in ((exceptions.RatelimitException("x"), "rate_limit"),
                        (exceptions.TimeoutException("x"), "timeout"),
                        (exceptions.DDGSException("x"), "failed")):
        fake_ddgs.error = error
        with pytest.raises(SearchError) as info:
            search_news(f"topic {kind}")
        assert info.value.kind == kind


def test_long_fields_are_truncated_and_long_urls_dropped():
    (item,) = normalize_results([{"title": "T" * 1000, "body": "B" * 5000,
                                  "url": "https://x.example/" + "a" * 3000,
                                  "source": "S" * 500, "date": "D" * 500}])
    assert len(item["title"]) == 300 and item["title"].endswith("…")
    assert len(item["body"]) == 1000 and len(item["source"]) == 100
    assert len(item["date"]) == 60 and item["url"] == ""


def test_query_and_result_count_are_bounded(fake_ddgs):
    fake_ddgs.results = [{"title": f"S{n}", "url": f"https://n.example/{n}"} for n in range(50)]
    results = search_news("q" * 500, max_results=999)
    assert fake_ddgs.calls == ["q" * 200] and len(results) == 10


def test_identical_searches_are_served_from_cache(fake_ddgs):
    fake_ddgs.results = [{"title": "A", "url": "https://n.example/a"}]
    first = search_news("Topic")
    first[0]["title"] = "mutated by caller"
    second = search_news("  topic ")
    assert fake_ddgs.calls == ["Topic"] and second[0]["title"] == "A"


def test_empty_results_are_not_cached(fake_ddgs):
    assert search_news("quiet") == []
    fake_ddgs.results = [{"title": "A", "url": "https://n.example/a"}]
    assert len(search_news("quiet")) == 1 and len(fake_ddgs.calls) == 2


def test_global_search_limit(fake_ddgs):
    from core.config import Settings

    settings = Settings(groq_api_key="", global_searches_per_minute=2)
    fake_ddgs.results = [{"title": "A", "url": "https://n.example/a"}]
    search_news("one", settings=settings)
    search_news("two", settings=settings)
    search_news("one", settings=settings)  # cached: does not count
    with pytest.raises(SearchError) as info:
        search_news("three", settings=settings)
    assert info.value.kind == "rate_limited" and fake_ddgs.calls == ["one", "two"]
