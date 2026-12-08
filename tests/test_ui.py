"""Design-system helpers (core.ui) and the Phase 2 page structure.

Covers the safe-HTML rules (escaping, single-line blocks), verdict presentation
(icon + word, score wording), navigation through app.py (as in a real deployment),
History restore, Latest News inline results and the copy box. Groq, HTTP and search
are faked.
"""

from __future__ import annotations

import html
import json

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from core import ui
from tests.conftest import FAKE_KEY, ROOT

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


def markdown(at) -> str:
    return " ".join(str(m.value) for m in at.markdown)


def plain(at) -> str:
    """Rendered text as the browser shows it (HTML entities decoded)."""
    return html.unescape(markdown(at))


def html_blocks(at) -> list[str]:
    return [m.value for m in at.markdown if m.proto.allow_html]


def via_app(page: str) -> AppTest:
    """Open a page the way a browser does: app.py is the entry script."""
    return AppTest.from_file(APP, default_timeout=TIMEOUT)


# ------------------------------------------------------------------ escaping helpers

def test_text_escapes_html_and_markdown_and_stays_on_one_line():
    value = 'a <b>"x"</b> & \'y\'\n\n![img](https://e.example/p.png) `c` $x$ :red[z] @u\x00'
    out = ui.text(value)
    assert "\n" not in out and "\x00" not in out
    for raw in ("<b>", '"', "'", "![", "](", "`", "$", ":red[", "@", "https://"):
        assert raw not in out, raw
    assert out.startswith("a &lt;b&gt;&quot;x&quot;&lt;/b&gt; &amp; &#x27;y&#x27; ")
    assert ui.text(None) == "" and ui.text(42) == "42"


def test_text_truncates():
    assert ui.text("abcdefghij", max_len=5) == "abcd…"


def test_html_requires_a_single_block_element(monkeypatch):
    shown = []
    monkeypatch.setattr(st, "markdown", lambda body, **kw: shown.append((body, kw)))
    ui.html("<div>\none\n\ntwo\n</div>")
    assert shown == [("<div> one  two </div>", {"unsafe_allow_html": True})]
    for bad in ("<span>inline</span>", "text <div>x</div>", "<script>x</script>",
                "<divx>", "<style>x</style>"):
        with pytest.raises(ValueError):
            ui.html(bad)


def test_host_and_date_helpers():
    assert ui.host("https://www.Example.com/a") == "example&#46;com"
    assert ui.host("javascript:alert(1)") == "" and ui.host(None) == ""
    assert ui.format_date("2026-12-08T10:00:00+00:00") == "8 Dec 2026"
    assert ui.format_date("yesterday <b>") == "yesterday &lt;b&gt;"
    assert ui.format_date("") == ""


def test_story_markup_drops_unsafe_links_and_labels_the_source():
    safe = ui.story_markup({"title": "T", "url": "https://news.example/a", "body": "B",
                            "source": "", "date": "2026-01-02"})
    assert 'href="https://news.example/a"' in safe and 'rel="noopener noreferrer"' in safe
    assert "news&#46;example" in safe and "2 Jan 2026" in safe
    unsafe = ui.story_markup({"title": "T", "url": "javascript:alert(1)", "body": ""})
    assert "href" not in unsafe and "javascript" not in unsafe
    assert "Unknown source" in unsafe


def test_styles_use_no_remote_resources():
    css = ui._CSS_ONE_LINE
    assert "@import" not in css and "url(" not in css and "http" not in css
    assert "\n" not in css and "prefers-reduced-motion" in css


# ------------------------------------------------------------------ verdict presentation

@pytest.mark.parametrize("verdict, icon", [("Credible", "✓"), ("Questionable", "?"),
                                           ("Fake", "✕")])
def test_verdicts_are_shown_with_an_icon_and_a_word(verdict, icon):
    markup = ui.badge(verdict)
    assert f">{icon}</span>{verdict}</span>" in markup
    assert 'aria-hidden="true"' in markup  # the icon is decorative; the word is read


def test_score_wording_and_clamping():
    assert ui.score_value(150) == 100 and ui.score_value(-3) == 0
    assert ui.score_value(None) is None and ui.score_value(True) is None
    assert ui.score_value("80") is None


def test_result_page_order_and_advisory_text(env, fake_groq, fake_ddgs):
    fake_ddgs.results = [{"title": "Related one", "url": "https://n.example/1",
                          "body": "b", "source": "Wire"}]
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_area[0].input("A claim to check").run()
    at.button(key="analyze").click().run()
    assert not at.exception
    md = markdown(at)
    order = ['aria-label="AI verdict"', "Authenticity score", "Bias score", "Topic",
             ">Summary<", ">Key findings<", ">Red flags<", ">Related coverage<",
             "About this assessment"]
    positions = [md.index(marker) for marker in order]
    assert positions == sorted(positions), order
    assert "not a probability" in md and "advisory" in md
    assert "72<span>/100</span>" in md and 'aria-label="72 out of 100"' in md
    # Empty red flags are explained without claiming the content is accurate.
    assert "not a guarantee" in md
    # Copy box: the plain-text result in a code block (which has a copy button).
    copy = at.code[0].value
    assert copy.startswith("AI verdict: Credible") and "not a probability" in copy
    assert "Named sources are cited" in copy and "advisory" in copy


def test_missing_scores_say_so(env):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["active_result"] = {"metrics": {"verdict": "Fake"}}
    at.run()
    md = markdown(at)
    assert not at.exception and ">N/A<" in md and "did not return a usable score" in md


def test_all_html_blocks_are_single_line_on_every_page(env, fake_groq, fake_ddgs):
    fake_ddgs.results = [{"title": "S\n\n![x](https://e.example/x.png)", "url":
                          "https://n.example/s", "body": "line\n\nbreak"}]
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_area[0].input("claim\n\n![x](https://e.example/x.png)").run()
    at.button(key="analyze").click().run()
    for page_at in (at, AppTest.from_file(LATEST, default_timeout=TIMEOUT).run()):
        blocks = html_blocks(page_at)
        assert blocks and all("\n" not in b for b in blocks)


# ------------------------------------------------------------------ input panel

def test_topic_labels_keep_the_allow_listed_values(env, fake_groq):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert at.selectbox[0].value == "All-Detect"
    at.selectbox[0].select("Science").run()
    at.text_area[0].input("claim").run()
    at.button(key="analyze").click().run()
    assert "'Science'" in fake_groq.calls[0]["messages"][0]["content"]


def test_character_count_and_ready_line(env):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert "Paste text or enter an article link to begin" in markdown(at)
    at.text_area[0].input("hello world").run()
    assert "11 / 100,000 characters" in " ".join(c.value for c in at.caption)
    assert "Ready: pasted text, 11 characters." in plain(at)
    at.text_input[0].input("www.example.com/a").run()
    text = plain(at)
    assert "Ready: the article at www.example.com" in text
    assert "the link is used instead of the pasted text" in text


# ------------------------------------------------------------------ navigation

@pytest.mark.parametrize("page, current", [
    (None, "Analyze"), ("pages/Latest_News.py", "Latest news"),
    ("pages/History.py", "History")])
def test_navigation_links_every_page_and_marks_the_current_one(env, fake_ddgs, page,
                                                                current):
    at = via_app(page)
    if page:
        at.switch_page(page)
    at.run()
    assert not at.exception
    links = {(el.proto.page, el.proto.label) for el in at.get("page_link")}
    expected = {label for _, label in ui.NAV_ITEMS if label != current}
    assert {label for _, label in links} >= expected
    assert f'aria-current="page">{current}<' in markdown(at)


def test_history_restore_opens_the_analyzer(env):
    at = via_app(HISTORY)
    at.session_state["history"] = [{
        "id": "h1", "timestamp": "10:00", "snippet": "Restored story",
        "metrics": {"verdict": "Fake", "authenticity_score": 12,
                    "headline_status": "Restored summary"}}]
    at.switch_page("pages/History.py").run()
    at.button(key="restore_h1").click().run()
    assert not at.exception
    assert '<p class="nl-verdict-label">Fake</p>' in markdown(at)
    assert "Restored summary" in markdown(at)


def test_history_snippet_cannot_break_out_of_its_html_block(env):
    """Regression: a pasted snippet with a blank line ended the HTML block, so the rest
    was parsed as Markdown (e.g. an image that loads a tracking pixel)."""
    at = AppTest.from_file(HISTORY, default_timeout=TIMEOUT)
    at.session_state["history"] = [{
        "id": "x1", "snippet": "claim\n\n![pixel](https://evil.example/p.png)",
        "metrics": {"verdict": "Credible"}}]
    at.run()
    md = markdown(at)
    assert "![pixel](" not in md and "https://evil" not in md
    assert all("\n" not in block for block in html_blocks(at))
    assert "&#33;&#91;pixel&#93;" in md


def test_history_cards_show_verdict_score_time_and_source(env):
    at = AppTest.from_file(HISTORY, default_timeout=TIMEOUT)
    at.session_state["history"] = [
        {"id": "1", "timestamp": "09:00 · 01 Jan 2026", "snippet": "first",
         "source_url": "https://www.news.example/x",
         "metrics": {"verdict": "Credible", "authenticity_score": 81}},
        {"id": "2", "timestamp": "10:00 · 01 Jan 2026", "snippet": "second",
         "metrics": {"verdict": "Questionable"}},
    ]
    at.run()
    md = markdown(at)
    # Newest first.
    assert md.index('nl-snippet">second') < md.index('nl-snippet">first')
    assert "Authenticity 81/100" in md and "news&#46;example" in md
    assert "Pasted text" in md and "2 analyses" in md
    assert [b.label for b in at.button] == ["Open in analyzer", "Open in analyzer"]


# ------------------------------------------------------------------ Latest News

def test_latest_news_verify_shows_the_result_inline(env, fake_groq, fake_ddgs):
    fake_ddgs.results = [{"title": "Story", "body": "Body", "url": "https://n.example/1",
                          "source": "Wire", "date": "2026-12-01T08:00:00+00:00"}]
    fake_groq.responses = [json.dumps({
        "verdict": "Questionable", "authenticity_score": 44, "bias_score": 50,
        "category": "Politics", "headline_status": "x", "key_findings": [],
        "red_flags": []})]
    at = via_app(LATEST)
    at.switch_page("pages/Latest_News.py").run()
    md = markdown(at)
    assert "1 story for" in md and "1 Dec 2026" in md and "Wire" in md
    story_id = at.session_state.latest_news["results"][0]["id"]
    at.button(key=f"verify_{story_id}").click().run()
    md = markdown(at)
    assert not at.exception and ">Questionable</span>" in md
    assert "Authenticity 44/100" in md
    assert "Open the full analysis →" in {el.proto.label for el in at.get("page_link")}
