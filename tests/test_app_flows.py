"""End-to-end page flows with Streamlit's AppTest. Groq, HTTP and search are faked."""

from __future__ import annotations

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import core.extraction
from core.extraction import ExtractionError
from tests.conftest import ARTICLE_HTML, FAKE_KEY, ROOT, RatelimitException

TIMEOUT = 60
APP = str(ROOT / "app.py")
LATEST = str(ROOT / "pages" / "Latest_News.py")
HISTORY = str(ROOT / "pages" / "History.py")


@pytest.fixture
def env(clean_env, fake_groq, fake_ddgs):
    clean_env.setenv("GROQ_API_KEY", FAKE_KEY)
    st.cache_data.clear()
    yield clean_env
    st.cache_data.clear()


@pytest.fixture
def fetch_counter(env):
    calls = []

    def fake_fetch(url):
        calls.append(url)
        return ARTICLE_HTML, url

    env.setattr(core.extraction, "fetch_html", fake_fetch)
    return calls


def texts(elements):
    return " ".join(str(e.value) for e in elements)


def all_markdown(at):
    return texts(at.markdown)


# ------------------------------------------------------------------ main page

def test_typing_and_widget_changes_never_fetch(fetch_counter, fake_groq):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_input[0].input("www.example.com/news/bridge").run()
    at.text_area[0].input("some pasted text").run()
    at.selectbox[0].select("Politics").run()
    assert fetch_counter == [] and fake_groq.calls == []
    assert not at.exception


def test_url_is_fetched_once_per_analysis_and_cached(fetch_counter, fake_groq, fake_ddgs):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_input[0].input("www.example.com/news/bridge").run()
    at.button[0].click().run()  # includes the st.rerun() after a successful analysis
    assert fetch_counter == ["https://www.example.com/news/bridge"]
    assert len(fake_groq.calls) == 1
    assert "pedestrian bridge" in fake_groq.calls[0]["messages"][1]["content"]
    assert "SHOULD_NOT_APPEAR" not in fake_groq.calls[0]["messages"][1]["content"]
    # The related-coverage query uses the article title, not page boilerplate.
    assert fake_ddgs.calls == ["Council approves new bridge"]
    assert "System Assessment Status: Credible" in all_markdown(at)
    assert not at.exception and not at.error

    # Same URL again: no second download, and the identical analysis request is
    # answered from the analysis cache instead of a second paid API call.
    at.button[0].click().run()
    assert len(fetch_counter) == 1 and len(fake_groq.calls) == 1
    assert len(at.session_state.history) == 2
    assert "System Assessment Status: Credible" in all_markdown(at)

    # A different category is a different request.
    at.selectbox[0].select("Politics").run()
    at.button[0].click().run()
    assert len(fake_groq.calls) == 2


def test_extraction_failure_shows_clear_message_and_skips_ai(env, fake_groq):
    def failing_fetch(url):
        raise ExtractionError("The website took too long to respond.", kind="timeout")

    env.setattr(core.extraction, "fetch_html", failing_fetch)
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_input[0].input("https://example.com/slow").run()
    at.button[0].click().run()
    assert "Couldn't read that link" in texts(at.error)
    assert "took too long" in texts(at.error)
    assert fake_groq.calls == [] and at.session_state.active_result is None


def test_invalid_url_is_reported(fetch_counter, fake_groq):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_input[0].input("javascript:alert(1)").run()
    at.button[0].click().run()
    assert "Only http:// and https:// links are supported" in texts(at.error)
    assert fetch_counter == [] and fake_groq.calls == []


def test_empty_input_error(fetch_counter, fake_groq):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.button[0].click().run()
    assert "Please paste text context" in texts(at.error)
    assert fake_groq.calls == []


def test_missing_api_key_skips_fetch(env, fetch_counter, fake_groq):
    env.delenv("GROQ_API_KEY")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_input[0].input("https://example.com/a").run()
    at.button[0].click().run()
    assert "GROQ_API_KEY is missing" in texts(at.error)
    assert fetch_counter == [] and fake_groq.calls == []
    assert FAKE_KEY not in texts(at.error)


def test_malformed_ai_output_shows_friendly_error(fetch_counter, fake_groq):
    fake_groq.responses = ["garbage", "more garbage"]
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_area[0].input("Some claim to check").run()
    at.button[0].click().run()
    assert "could not be read" in texts(at.error)
    assert not at.exception and at.session_state.active_result is None


def test_partially_invalid_ai_output_renders_safely(fetch_counter, fake_groq):
    fake_groq.responses = ['{"verdict": "<b>weird</b>", "authenticity_score": "high", '
                           '"bias_score": "45", "headline_status": "<img src=x onerror=alert(1)>", '
                           '"key_findings": "single", "red_flags": {"a": "b"}}']
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_area[0].input("Some claim to check").run()
    at.button[0].click().run()
    md = all_markdown(at)
    assert not at.exception
    assert "System Assessment Status: Questionable" in md
    assert "N/A" in md and ">45<" in md
    assert "<img src=x" not in md and "&lt;img src=x" in md
    assert "safe defaults" in texts(at.caption)


def test_corrupt_active_result_does_not_crash(env):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["active_result"] = {"metrics": "not a dict", "related": None}
    at.run()
    assert not at.exception
    assert "could not be displayed" in texts(at.warning)

    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["active_result"] = {"metrics": {"verdict": "Fake",
                                                     "authenticity_score": "80"}}
    at.run()
    assert not at.exception and "System Assessment Status: Fake" in all_markdown(at)


def test_related_search_failure_is_explained(fetch_counter, fake_groq, fake_ddgs):
    fake_ddgs.error = RuntimeError("search down")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_area[0].input("Some claim to check").run()
    at.button[0].click().run()
    assert not at.exception and "System Assessment Status: Credible" in all_markdown(at)
    assert "news search service didn't respond" in texts(at.info)


def test_long_text_truncation_is_disclosed(fetch_counter, fake_groq):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_area[0].input("word " * 2000).run()
    at.button[0].click().run()
    assert "Only the first 5,000 of" in texts(at.caption)


# ------------------------------------------------------------------ Latest News

STORIES = [
    {"title": f"Story {n}", "body": f"Body {n}", "url": f"https://news.example/{n}",
     "source": "Wire"} for n in range(1, 4)
]


def test_latest_news_searches_once_and_verifies_exact_story(env, fake_groq, fake_ddgs):
    fake_ddgs.results = STORIES
    at = AppTest.from_file(LATEST, default_timeout=TIMEOUT).run()
    assert fake_ddgs.calls == ["IPL Cricket News"]

    # If the feed were re-fetched, this new order would shift index-based buttons.
    fake_ddgs.results = list(reversed(STORIES))
    story = at.session_state.latest_news["results"][1]
    assert story["title"] == "Story 2"
    at.button(key=f"verify_{story['id']}").click().run()

    assert fake_ddgs.calls == ["IPL Cricket News"]  # no re-search on click
    assert len(fake_groq.calls) == 1
    assert "\nTitle: Story 2\nBody: Body 2\n" in fake_groq.calls[0]["messages"][1]["content"]
    record = at.session_state.history[-1]
    assert record["snippet"] == "Story 2" and record["source_url"] == "https://news.example/2"
    assert record["related_status"] == "not_searched"
    assert "Verification packet initialized" in texts(at.success)
    assert not at.exception


def test_latest_news_search_only_on_submit(env, fake_ddgs):
    fake_ddgs.results = STORIES
    at = AppTest.from_file(LATEST, default_timeout=TIMEOUT).run()
    at.text_input[0].input("Elections").run()  # typing alone: no search
    assert fake_ddgs.calls == ["IPL Cricket News"]
    at.button[0].click().run()  # the form's Search button
    assert fake_ddgs.calls == ["IPL Cricket News", "Elections"]


def test_latest_news_error_and_empty_states(env, fake_ddgs):
    fake_ddgs.error = RatelimitException("202 Ratelimit")
    at = AppTest.from_file(LATEST, default_timeout=TIMEOUT).run()
    assert "limiting requests" in texts(at.error) and not at.exception

    fake_ddgs.error = None
    fake_ddgs.results = []
    at = AppTest.from_file(LATEST, default_timeout=TIMEOUT).run()
    assert "No news stories found" in texts(at.info)


def test_latest_news_escapes_story_html(env, fake_ddgs):
    fake_ddgs.results = [{"title": "<script>x</script>Hi", "body": "<b>bold</b>",
                          "url": "javascript:alert(1)", "source": "<i>src</i>"}]
    at = AppTest.from_file(LATEST, default_timeout=TIMEOUT).run()
    md = all_markdown(at)
    assert "<script>x" not in md and "&lt;script&gt;x" in md
    assert "javascript:" not in md  # unsafe link dropped
    assert not at.exception


# ------------------------------------------------------------------ History

def test_history_renders_valid_legacy_and_broken_entries(env):
    at = AppTest.from_file(HISTORY, default_timeout=TIMEOUT)
    at.session_state["history"] = [
        {"id": "a1", "timestamp": "10:00", "snippet": "<img src=x onerror=1>",
         "metrics": {"verdict": "fake", "authenticity_score": "20"}},
        {"timestamp": "11:00", "snippet": "legacy entry without id",
         "metrics": {"verdict": "Credible"}},
        {"timestamp": "12:00", "snippet": "broken", "metrics": None},
        "not even a dict",
    ]
    at.session_state["active_result"] = None
    at.run()
    md = all_markdown(at)
    assert not at.exception
    assert "&lt;img src=x" in md and "<img src=x" not in md
    assert ">Fake<" in md and ">Credible<" in md and "Unreadable entry" in md
    assert len(at.button) == 2  # no restore button for the unreadable entry

    at.button(key="restore_a1").click().run()
    assert at.session_state.active_result["id"] == "a1"
    assert "Target entry metrics loaded" in texts(at.success)


def test_history_empty_state(env):
    at = AppTest.from_file(HISTORY, default_timeout=TIMEOUT).run()
    assert "No query evaluation metrics recorded" in texts(at.info)
    assert not at.exception
