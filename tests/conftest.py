"""Shared fixtures. Every external service (Groq, HTTP, DNS, DuckDuckGo) is faked."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import urllib3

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


class RatelimitException(Exception):
    """Same class name as ddgs.exceptions.RatelimitException (mapping is by name)."""


class TimeoutException(Exception):
    """Same class name as ddgs.exceptions.TimeoutException."""


class FakeDDGS:
    """Stands in for ddgs.DDGS. Set `results` or `error`."""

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


SETTING_NAMES = (
    "GROQ_API_KEY", "GROQ_MODEL", "GROQ_TIMEOUT_SECONDS", "GROQ_MAX_RETRIES",
    "GROQ_TEMPERATURE", "GROQ_MAX_COMPLETION_TOKENS", "GROQ_REASONING_EFFORT",
    "MAX_INPUT_CHARS", "SESSION_ANALYSES_PER_MINUTE", "SESSION_SEARCHES_PER_MINUTE",
    "GLOBAL_ANALYSES_PER_MINUTE", "GLOBAL_SEARCHES_PER_MINUTE", "ANALYSIS_CACHE_TTL_SECONDS",
)


@pytest.fixture(autouse=True)
def isolated_state(monkeypatch):
    """Every test starts with empty caches and rate limiters and never reads .env."""
    import core.llm
    import core.search

    monkeypatch.setattr("core.config.load_dotenv", lambda *a, **k: False)
    for module in (core.llm, core.search):
        module.reset_rate_limits()
    core.llm.clear_analysis_cache()
    core.search.clear_search_cache()
    yield
    for module in (core.llm, core.search):
        module.reset_rate_limits()
    core.llm.clear_analysis_cache()
    core.search.clear_search_cache()


@pytest.fixture
def clean_env(monkeypatch):
    """Remove app settings from the environment so tests control them."""
    for name in SETTING_NAMES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


# ----------------------------------------------------------------- fake network


class FakeHTTPResponse:
    """Mimics the parts of urllib3.HTTPResponse that core.netguard uses."""

    def __init__(self, status=200, headers=None, chunks=(b"",), stream_error=None):
        self.status = status
        base = {"Content-Type": "text/html; charset=utf-8"}
        self.headers = urllib3.HTTPHeaderDict({**base, **(headers or {})})
        self._chunks = list(chunks)
        self._stream_error = stream_error
        self.released = False

    def read1(self, amt=None, decode_content=None):
        assert decode_content is False  # netguard decodes itself, with a cap
        if self._chunks:
            return self._chunks.pop(0)
        if self._stream_error:
            raise self._stream_error
        return b""

    def release_conn(self):
        self.released = True


class FakeNet:
    """Fake DNS + transport for core.netguard.

    ``dns`` maps hostname -> list of IPs (or an Exception). ``routes`` maps a full URL
    to a FakeHTTPResponse, a list of them (served in order) or an Exception.
    ``opened`` records (ip, port, host_header, request_target) for every connection.
    """

    def __init__(self):
        self.dns: dict = {}
        self.routes: dict = {}
        self.lookups: list = []
        self.opened: list = []

    def resolve(self, host, port, timeout=None):
        from core.netguard import FetchError

        self.lookups.append(host)
        answer = self.dns.get(host, ["93.184.216.34"])
        if isinstance(answer, Exception):
            raise answer
        if answer is None:
            raise FetchError("That website could not be found. Check the link.",
                             kind="network")
        return list(answer)

    def open(self, target, ip, headers, deadline):
        self.opened.append((ip, target.port, target.host_header, target.request_target))
        route = self.routes.get(target.url)
        if isinstance(route, list):
            route = route.pop(0) if route else None
        if route is None:
            route = FakeHTTPResponse(chunks=[b"<p>default page</p>"])
        if isinstance(route, BaseException):
            raise route
        return route, SimpleNamespace(close=lambda: None)


@pytest.fixture
def fake_net(monkeypatch):
    import core.netguard

    net = FakeNet()
    monkeypatch.setattr(core.netguard, "resolve_host", net.resolve)
    monkeypatch.setattr(core.netguard, "_open", net.open)
    return net
