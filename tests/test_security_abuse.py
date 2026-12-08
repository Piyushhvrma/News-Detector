"""Rate limiting, request de-duplication and data limits (no Streamlit runtime)."""

from __future__ import annotations

import threading

import pytest

import core.llm
from core.config import Settings, load_settings
from core.llm import AnalysisError, analyze_content
from core.ratelimit import RateLimiter, session_allow, wait_message
from core.render import safe_markdown, safe_url
from core.session import MAX_HISTORY_ENTRIES, append_history
from tests.conftest import FAKE_KEY

SETTINGS = Settings(groq_api_key=FAKE_KEY)


# ------------------------------------------------------------------ RateLimiter

class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_sliding_window_allows_limit_then_waits():
    clock = Clock()
    limiter = RateLimiter(3, window=60, clock=clock)
    assert [limiter.acquire() for _ in range(3)] == [0.0, 0.0, 0.0]
    wait = limiter.acquire()
    assert 59 <= wait <= 60
    clock.now += 30
    assert limiter.acquire() > 0  # still inside the window
    clock.now += 30.1
    assert limiter.acquire() == 0.0  # oldest event expired


def test_zero_limit_disables_and_override_wins():
    limiter = RateLimiter(0)
    assert all(limiter.acquire() == 0.0 for _ in range(100))
    assert limiter.acquire(1) == 0.0 and limiter.acquire(1) > 0


def test_limiter_is_thread_safe():
    limiter = RateLimiter(50, window=60)
    allowed = []

    def worker():
        for _ in range(20):
            allowed.append(limiter.acquire() == 0.0)

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(allowed) == 50


def test_session_allow_uses_per_session_state():
    a, b = {}, {}
    assert [session_allow(a, "analysis", 2, now=100.0 + i) for i in range(2)] == [0.0, 0.0]
    assert session_allow(a, "analysis", 2, now=103.0) > 0
    assert session_allow(b, "analysis", 2, now=103.0) == 0.0  # other session unaffected
    assert session_allow(a, "search", 2, now=103.0) == 0.0  # other action unaffected
    assert session_allow(a, "analysis", 2, now=161.0) == 0.0  # window passed


def test_session_allow_survives_corrupt_state():
    state = {"_rate_analysis": "garbage"}
    assert session_allow(state, "analysis", 1, now=5.0) == 0.0
    state = {"_rate_analysis": [None, "x", 4.0]}
    assert session_allow(state, "analysis", 2, now=5.0) == 0.0


def test_wait_message_rounds_up():
    assert "about 1 second " in wait_message(0.2, "analyses")
    assert "about 31 seconds" in wait_message(30.01, "analyses")


# ------------------------------------------------------------- analysis caching

def test_identical_requests_call_the_api_once(fake_groq):
    first = analyze_content("Same text", "Sports", settings=SETTINGS)
    first["key_findings"].append("caller mutation")
    second = analyze_content("  Same text  ", "Sports", settings=SETTINGS)
    assert len(fake_groq.calls) == 1
    assert "caller mutation" not in second["key_findings"]


@pytest.mark.parametrize("change", [
    {"text": "Other text"}, {"category": "Politics"},
    {"settings": Settings(groq_api_key=FAKE_KEY, model="other/model")},
    {"settings": Settings(groq_api_key=FAKE_KEY, max_input_chars=300)},
])
def test_cache_key_covers_text_category_model_and_length(fake_groq, change):
    analyze_content("Same text", "Sports", settings=SETTINGS)
    analyze_content(change.get("text", "Same text"), change.get("category", "Sports"),
                    settings=change.get("settings", SETTINGS))
    assert len(fake_groq.calls) == 2


def test_cache_can_be_disabled(fake_groq):
    settings = Settings(groq_api_key=FAKE_KEY, analysis_cache_ttl=0)
    analyze_content("Same text", settings=settings)
    analyze_content("Same text", settings=settings)
    assert len(fake_groq.calls) == 2


def test_cache_entries_expire(fake_groq, monkeypatch):
    from types import SimpleNamespace

    now = [0.0]
    monkeypatch.setattr(core.llm, "time", SimpleNamespace(monotonic=lambda: now[0]))
    settings = Settings(groq_api_key=FAKE_KEY, analysis_cache_ttl=60)
    analyze_content("Same text", settings=settings)
    now[0] = 59.0
    analyze_content("Same text", settings=settings)
    now[0] = 61.0
    analyze_content("Same text", settings=settings)
    assert len(fake_groq.calls) == 2


def test_cache_is_bounded(fake_groq, monkeypatch):
    monkeypatch.setattr(core.llm, "ANALYSIS_CACHE_SIZE", 3)
    for n in range(5):
        analyze_content(f"text {n}", settings=SETTINGS)
    assert len(core.llm._ANALYSIS_CACHE) == 3


def test_failures_are_not_cached(fake_groq):
    fake_groq.responses = ["garbage", "garbage"]
    with pytest.raises(AnalysisError):
        analyze_content("Same text", settings=SETTINGS)
    assert analyze_content("Same text", settings=SETTINGS)["verdict"] == "Credible"
    assert len(fake_groq.calls) == 3


def test_global_analysis_limit_blocks_api_calls(fake_groq):
    settings = Settings(groq_api_key=FAKE_KEY, global_analyses_per_minute=2)
    analyze_content("one", settings=settings)
    analyze_content("two", settings=settings)
    analyze_content("one", settings=settings)  # cached: free
    with pytest.raises(AnalysisError) as info:
        analyze_content("three", settings=settings)
    assert info.value.kind == "rate_limited" and len(fake_groq.calls) == 2
    assert "wait about" in info.value.user_message


# ------------------------------------------------------------------ settings

def test_limit_settings_defaults_and_overrides():
    defaults = load_settings(env={}, secrets={})
    assert (defaults.session_analyses_per_minute, defaults.session_searches_per_minute,
            defaults.global_analyses_per_minute, defaults.global_searches_per_minute,
            defaults.analysis_cache_ttl) == (6, 10, 60, 30, 1800)
    custom = load_settings(env={"SESSION_ANALYSES_PER_MINUTE": "0",
                                "GLOBAL_SEARCHES_PER_MINUTE": "5",
                                "ANALYSIS_CACHE_TTL_SECONDS": "bad",
                                "SESSION_SEARCHES_PER_MINUTE": "-1"}, secrets={})
    assert custom.session_analyses_per_minute == 0
    assert custom.global_searches_per_minute == 5
    assert custom.analysis_cache_ttl == 1800 and custom.session_searches_per_minute == 10


# ------------------------------------------------------------------ data limits

def test_history_helper_caps_and_repairs_state():
    state = {"history": "corrupt"}
    for n in range(MAX_HISTORY_ENTRIES + 7):
        append_history(state, {"id": n})
    assert len(state["history"]) == MAX_HISTORY_ENTRIES
    assert state["history"][0]["id"] == 7 and state["history"][-1]["id"] == 56


# ------------------------------------------------------------------ rendering helpers

@pytest.mark.parametrize("value", [
    "javascript:alert(1)", "JaVaScRiPt:alert(1)", " javascript:alert(1)",
    "data:text/html;base64,PHNjcmlwdD4=", "vbscript:msgbox", "file:///etc/passwd",
    "//evil.example/x", "/relative", "https://", "http:///path", "https://a.com/\x00",
    "https://a.com/a b", "https://a.com\\@evil.com/", "https://a.com/" + "x" * 2100,
    None, 42, ["https://a.com"],
])
def test_safe_url_rejects_dangerous_values(value):
    assert safe_url(value) is None


def test_safe_url_escapes_attribute_breakers():
    assert safe_url('https://a.com/?q="><script>') == "https://a.com/?q=&quot;&gt;&lt;script&gt;"


@pytest.mark.parametrize("raw, expected", [
    ("[x](javascript:alert(1))", r"\[x\]\(javascript\:alert\(1\)\)"),
    ("![img](https://e.example/p.png)",
     "\\!\\[img\\]\\(https\\:​//e\\.example/p\\.png\\)"),
    # Bare URLs, www. names and e-mail addresses would be auto-linked by GFM.
    ("see http://127.0.0.1/p.png", "see http\\:​//127\\.0\\.0\\.1/p\\.png"),
    ("HTTPS://x.example", "HTTPS\\:​//x\\.example"),
    ("go to www.evil.example", "go to www​\\.evil\\.example"),
    ("mail a@b.example", "mail a\\@​b\\.example"),
    ("<img src=x onerror=1>", r"\<img src\=x onerror\=1\>"),
    ("$x^2$", r"\$x\^2\$"),
    (":red[alert] :smile:", r"\:red\[alert\] \:smile\:"),
    ("**bold** __u__", r"\*\*bold\*\* \_\_u\_\_"),
    ("# heading", r"\# heading"),
    ("line\n- item\n> quote", r"line \- item \> quote"),
    ("`code`", r"\`code\`"),
    ("a\x00b\x1bc", "abc"),
    ("back\\slash", r"back\\slash"),
])
def test_safe_markdown_neutralizes_markdown(raw, expected):
    assert safe_markdown(raw) == expected


def test_safe_markdown_keeps_plain_text_readable():
    assert safe_markdown("Named sources are cited") == "Named sources are cited"
    assert safe_markdown(None) == ""
