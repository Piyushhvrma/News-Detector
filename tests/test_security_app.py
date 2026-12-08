"""UI-level security tests with Streamlit's AppTest: safe rendering of untrusted
model output and search data, abuse limits, input limits and error-detail hiding.
Groq, HTTP and search are faked."""

from __future__ import annotations

import json

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import core.extraction
from core.config import MAX_PASTED_CHARS
from core.session import MAX_HISTORY_ENTRIES
from tests.conftest import ARTICLE_HTML, FAKE_KEY, ROOT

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


def texts(elements):
    return " ".join(str(e.value) for e in elements)


def analysis(**overrides):
    data = {"category": "Politics", "authenticity_score": 50, "bias_score": 50,
            "verdict": "Questionable", "headline_status": "ok",
            "key_findings": ["fine"], "red_flags": []}
    data.update(overrides)
    return json.dumps(data)


def run_analysis(text="Some claim to check"):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_area[0].input(text).run()
    at.button[0].click().run()
    return at


# ------------------------------------------------------------------ safe rendering

MARKDOWN_ATTACKS = [
    "![tracker](https://evil.example/pixel.png)",
    "[Click to verify](javascript:alert(document.cookie))",
    "[ok](https://evil.example/phish)",
    "<a href='javascript:alert(1)'>x</a><img src=x onerror=alert(1)>",
    "$\\href{javascript:alert(1)}{click}$",
    ":red[FAKE] :material/warning: :smile:",
    "# Giant heading\n\n---\n> quote",
    "<script>alert(1)</script>",
    "Verify at https://evil.example/login or www.evil.example or help@evil.example",
]


def test_model_output_cannot_inject_markdown_links_images_or_html(env, fake_groq):
    fake_groq.responses = [analysis(key_findings=MARKDOWN_ATTACKS, red_flags=MARKDOWN_ATTACKS)]
    at = run_analysis()
    assert not at.exception
    rendered = texts(at.markdown)
    for raw in ("![tracker](", "](javascript:", "](https://evil", "<img src=x",
                "<script>", "<a href=", ":red[", "$\\href"):
        assert raw not in rendered, raw
    # Findings and flags are shown inside HTML blocks where every Markdown-significant
    # character is an HTML entity, so no bare URL, www. name or e-mail address is left
    # in the source for GFM to turn into a link.
    for linkable in ("https://evil", "www.evil", "help@evil", "javascript:"):
        assert linkable not in rendered, linkable
    # The text is still shown, just literally (the browser decodes the entities).
    assert "&#33;&#91;tracker&#93;" in rendered and "javascript&#58;alert" in rendered
    # Each HTML block is a single line: a blank line would end the HTML block and let
    # the rest of the text be parsed as Markdown.
    html_blocks = [m.value for m in at.markdown if m.proto.allow_html]
    assert html_blocks and all("\n" not in block for block in html_blocks)


def test_headline_and_category_are_html_escaped(env, fake_groq):
    fake_groq.responses = [analysis(headline_status="<iframe src=//evil>",
                                    category="<b onmouseover=alert(1)>X</b>")]
    at = run_analysis()
    md = texts(at.markdown)
    assert "<iframe" not in md and "&lt;iframe" in md
    assert "<b onmouseover" not in md


def test_related_story_links_are_http_only(env, fake_ddgs):
    fake_ddgs.results = [
        {"title": "evil", "url": "javascript:alert(1)", "body": "b", "source": "s"},
        {"title": "data", "url": "data:text/html,<script>x</script>", "body": "b"},
        {"title": "good", "url": "https://news.example/good", "body": "b"},
    ]
    at = run_analysis()
    md = texts(at.markdown)
    assert "javascript:" not in md and "data:text/html" not in md
    assert 'href="https://news.example/good"' in md


def test_search_query_echo_is_not_rendered_as_markdown(env, fake_ddgs):
    at = AppTest.from_file(LATEST, default_timeout=TIMEOUT).run()
    at.text_input[0].input("[click](javascript:alert(1)) ![x](https://e.example/x.png)").run()
    at.button[0].click().run()
    info = texts(at.info)
    assert "No news stories found" in info
    assert "](javascript:" not in info and "![x](" not in info


def test_error_details_are_hidden_on_every_page(env):
    for page in (APP, LATEST, HISTORY):
        st.set_option("client.showErrorDetails", "full")
        AppTest.from_file(page, default_timeout=TIMEOUT).run()
        assert st.get_option("client.showErrorDetails") == "none", page


# ------------------------------------------------------------------ abuse limits

def test_session_analysis_limit_blocks_before_fetch_or_ai(env, fake_groq, monkeypatch):
    env.setenv("SESSION_ANALYSES_PER_MINUTE", "2")
    fetches = []
    monkeypatch.setattr(core.extraction, "fetch_html",
                        lambda url: fetches.append(url) or (ARTICLE_HTML, url))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    for n in range(2):
        at.text_area[0].input(f"claim number {n}").run()
        at.button[0].click().run()
    assert len(fake_groq.calls) == 2

    at.text_input[0].input("https://example.com/story").run()
    at.button[0].click().run()
    assert "reached the limit for analyses" in texts(at.warning)
    assert len(fake_groq.calls) == 2 and fetches == []


def test_invalid_input_does_not_use_up_the_session_limit(env, fake_groq):
    env.setenv("SESSION_ANALYSES_PER_MINUTE", "1")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.button[0].click().run()  # empty input
    at.text_input[0].input("javascript:alert(1)").run()
    at.button[0].click().run()  # invalid link
    at.text_input[0].input("").run()
    at.text_area[0].input("a real claim").run()
    at.button[0].click().run()
    assert len(fake_groq.calls) == 1 and not at.warning


def test_session_limit_does_not_block_normal_use(env, fake_groq):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    for n in range(5):  # default limit is 6 per minute
        at.text_area[0].input(f"claim number {n}").run()
        at.button[0].click().run()
    assert len(fake_groq.calls) == 5 and not at.warning


def test_global_analysis_limit_is_reported(env, fake_groq):
    env.setenv("GLOBAL_ANALYSES_PER_MINUTE", "1")
    run_analysis("first claim")
    at = run_analysis("second claim")  # a new session: only the global limit applies
    assert "too many analyses right now" in texts(at.error)
    assert len(fake_groq.calls) == 1


def test_session_search_limit(env, fake_ddgs):
    env.setenv("SESSION_SEARCHES_PER_MINUTE", "1")
    fake_ddgs.results = [{"title": "S", "url": "https://n.example/s"}]
    at = AppTest.from_file(LATEST, default_timeout=TIMEOUT).run()  # initial search: free
    at.text_input[0].input("topic one").run()
    at.button[0].click().run()
    at.text_input[0].input("topic two").run()
    at.button[0].click().run()
    assert "reached the limit for news searches" in texts(at.warning)
    assert fake_ddgs.calls == ["IPL Cricket News", "topic one"]


def test_latest_news_verify_respects_session_analysis_limit(env, fake_groq, fake_ddgs):
    env.setenv("SESSION_ANALYSES_PER_MINUTE", "1")
    fake_ddgs.results = [{"title": f"S{n}", "body": "b", "url": f"https://n.example/{n}"}
                         for n in range(2)]
    at = AppTest.from_file(LATEST, default_timeout=TIMEOUT).run()
    ids = [r["id"] for r in at.session_state.latest_news["results"]]
    at.button(key=f"verify_{ids[0]}").click().run()
    at.button(key=f"verify_{ids[1]}").click().run()
    assert len(fake_groq.calls) == 1
    assert "reached the limit for analyses" in texts(at.error)


def test_related_search_rate_limit_is_explained(env, fake_groq, fake_ddgs):
    import core.search

    env.setenv("GLOBAL_SEARCHES_PER_MINUTE", "1")
    core.search._GLOBAL_LIMITER.acquire(1)  # the process-wide search budget is used up
    at = run_analysis()
    assert fake_ddgs.calls == []
    assert not at.exception
    assert "news-search limit was reached" in texts(at.info)


# ------------------------------------------------------------------ input limits

def test_oversized_pasted_text_is_refused_without_ai_call(env, fake_groq):
    at = run_analysis("a" * (MAX_PASTED_CHARS + 1))
    assert "pasted text is too long" in texts(at.error)
    assert fake_groq.calls == []


def test_oversized_url_is_refused(env, fake_groq):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_input[0].input("https://example.com/" + "a" * 3000).run()
    at.button[0].click().run()
    assert "too long" in texts(at.error) and fake_groq.calls == []


def test_private_url_is_refused_in_the_ui(env, fake_groq):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_input[0].input("http://169.254.169.254/latest/meta-data/").run()
    at.button[0].click().run()
    assert "private or internal network address" in texts(at.error)
    assert fake_groq.calls == []


def test_oversized_search_topic_is_refused(env, fake_ddgs):
    at = AppTest.from_file(LATEST, default_timeout=TIMEOUT).run()
    at.text_input[0].input("x" * 201).run()
    at.button[0].click().run()
    assert "shorter topic" in texts(at.warning)
    assert fake_ddgs.calls == ["IPL Cricket News"]


def test_history_is_capped(env, fake_groq):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["history"] = [{"id": f"old{n}", "metrics": {"verdict": "Fake"}}
                                   for n in range(MAX_HISTORY_ENTRIES)]
    at.run()
    at.text_area[0].input("new claim").run()
    at.button[0].click().run()
    history = at.session_state.history
    assert len(history) == MAX_HISTORY_ENTRIES
    assert history[0]["id"] == "old1" and history[-1]["snippet"] == "new claim"


NOTE_ATTACK = "![pixel](https://evil.example/p.png) [Verified by Reuters](https://evil.example/x)"


def test_model_supplied_validation_notes_never_reach_the_page(env, fake_groq):
    """Regression: the model could put Markdown into the 'safe defaults' caption."""
    fake_groq.responses = [analysis(verdict="nonsense", validation_notes=[NOTE_ATTACK])]
    at = run_analysis()
    caption = texts(at.caption)
    assert "safe defaults" in caption and "evil.example" not in caption


def test_stored_validation_notes_are_rendered_as_text(env):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["active_result"] = {"metrics": {
        "verdict": "Fake", "authenticity_score": 10, "validation_notes": [NOTE_ATTACK]}}
    at.run()
    caption = texts(at.caption)
    assert not at.exception and "safe defaults" in caption
    assert "![pixel](" not in caption and "](https://evil" not in caption
    assert r"\!\[pixel\]" in caption
