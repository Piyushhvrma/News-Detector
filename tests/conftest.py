"""Shared fixtures. Every external service (Groq, HTTP, DuckDuckGo) is faked."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAKE_KEY = "test-key-not-a-real-secret-123"

VALID_ANALYSIS = (
    '{"category": "Politics", "authenticity_score": 72, "bias_score": 35, '
    '"verdict": "Credible", "headline_status": "Consistent with known reporting.", '
    '"key_findings": ["Named sources are cited"], "red_flags": []}'
)

ARTICLE_HTML = """<html><head><title>Council approves new bridge</title>
<style>.x{color:red}</style><script>var tracking = "SHOULD_NOT_APPEAR";</script></head>
<body><nav>Home | World | Sports</nav>
<article><h1>Council approves new bridge</h1>
<p>The city council voted on Tuesday to approve funding for a new pedestrian bridge across
the river, ending a debate that has lasted for more than three years among residents.</p>
<p>Officials said construction is expected to begin next spring and to take roughly eighteen
months, with the total cost estimated at twelve million dollars according to the budget office.</p>
</article><footer>Copyright notice SHOULD_NOT_APPEAR_FOOTER</footer></body></html>"""


def completion(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content),
                                 finish_reason=finish_reason)]
    )


class FakeGroq:
    """Stands in for groq.Groq. Queue responses (str or Exception) in `responses`."""

    calls: list = []
    responses: list = []
    init_kwargs: list = []

    def __init__(self, **kwargs):
        FakeGroq.init_kwargs.append(kwargs)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        FakeGroq.calls.append(kwargs)
        response = FakeGroq.responses.pop(0) if FakeGroq.responses else VALID_ANALYSIS
        if isinstance(response, Exception):
            raise response
        if isinstance(response, SimpleNamespace):
            return response
        return completion(response)

    def close(self):
        pass


class FakeDDGS:
    """Stands in for duckduckgo_search.DDGS. Set `results` or `error`."""

    calls: list = []
    results: list = []
    error: Exception | None = None

    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def news(self, keywords, max_results=None):
        FakeDDGS.calls.append(keywords)
        if FakeDDGS.error:
            raise FakeDDGS.error
        return list(FakeDDGS.results)[: max_results or None]


@pytest.fixture
def fake_groq(monkeypatch):
    import core.llm

    FakeGroq.calls, FakeGroq.responses, FakeGroq.init_kwargs = [], [], []
    monkeypatch.setattr(core.llm, "Groq", FakeGroq)
    return FakeGroq


@pytest.fixture
def fake_ddgs(monkeypatch):
    import core.search

    FakeDDGS.calls, FakeDDGS.results, FakeDDGS.error = [], [], None
    monkeypatch.setattr(core.search, "DDGS", FakeDDGS)
    monkeypatch.setattr(core.search, "DDG_AVAILABLE", True)
    return FakeDDGS


@pytest.fixture
def clean_env(monkeypatch):
    """Remove app settings from the environment so tests control them."""
    for name in ("GROQ_API_KEY", "GROQ_MODEL", "GROQ_TIMEOUT_SECONDS", "GROQ_MAX_RETRIES",
                 "GROQ_TEMPERATURE", "GROQ_MAX_COMPLETION_TOKENS", "GROQ_REASONING_EFFORT",
                 "MAX_INPUT_CHARS"):
        monkeypatch.delenv(name, raising=False)
    # Never pick up a developer's real .env during tests.
    monkeypatch.setattr("core.config.load_dotenv", lambda *a, **k: False)
    return monkeypatch
