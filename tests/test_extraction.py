import socket
import threading
import time

import pytest
import requests
import urllib3

import core.extraction as extraction
from core.extraction import (
    MAX_RESPONSE_BYTES,
    ExtractionError,
    extract_article,
    fetch_html,
    html_to_text,
    normalize_url,
)
from tests.conftest import ARTICLE_HTML


# ------------------------------------------------------------------ normalize_url

@pytest.mark.parametrize("raw, expected", [
    ("https://www.bbc.com/news/x", "https://www.bbc.com/news/x"),
    ("  www.bbc.com/news/x  ", "https://www.bbc.com/news/x"),
    ("bbc.com", "https://bbc.com/"),
    ("HTTP://Example.COM/Path?q=1#section", "http://example.com/Path?q=1"),
    ("//example.com/a", "https://example.com/a"),
    ("example.com:8080/a", "https://example.com:8080/a"),
])
def test_urls_are_normalized(raw, expected):
    assert normalize_url(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "javascript:alert(1)", "mailto:a@b.com",
                                 "ftp://example.com/file", "file:///etc/passwd",
                                 "not a url", "localhost", "https://", "http://exa mple.com",
                                 "https://example.com:99999/"])
def test_invalid_urls_are_rejected(raw):
    with pytest.raises(ExtractionError) as info:
        normalize_url(raw)
    assert info.value.kind == "invalid_url"


# ------------------------------------------------------------------ html_to_text

def test_fallback_removes_scripts_styles_and_chrome():
    title, text = html_to_text(ARTICLE_HTML)
    assert title == "Council approves new bridge"
    assert "pedestrian bridge" in text and "eighteen" in text
    for junk in ("SHOULD_NOT_APPEAR", "color:red", "Home | World"):
        assert junk not in text


def test_fallback_handles_broken_html():
    title, text = html_to_text("<p>Unclosed <b>tags <script>x=1</p> and & stray < signs")
    assert "x=1" not in text


# ------------------------------------------------------------------ extract_article

def test_extracts_article_with_injected_fetcher(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("newspaper3k must not make network requests")

    monkeypatch.setattr(requests, "get", no_network)
    monkeypatch.setattr(requests.Session, "request", no_network)
    article = extract_article("example.com/bridge",
                              fetcher=lambda url: (ARTICLE_HTML, url + "?final"))
    assert article.url == "https://example.com/bridge"
    assert article.final_url == "https://example.com/bridge?final"
    assert "pedestrian bridge" in article.text and "SHOULD_NOT_APPEAR" not in article.text
    assert article.title == "Council approves new bridge"


def test_fallback_is_used_when_newspaper_is_unavailable(monkeypatch):
    monkeypatch.setattr(extraction, "NEWSPAPER_AVAILABLE", False)
    article = extract_article("https://example.com/a", fetcher=lambda url: (ARTICLE_HTML, url))
    assert article.method == "fallback" and "pedestrian bridge" in article.text


@pytest.mark.parametrize("html", ["", "   ", "<html><body><p>Too short.</p></body></html>",
                                  "<script>" + "var a = 1;" * 500 + "</script>"])
def test_pages_without_article_text_fail_clearly(html):
    with pytest.raises(ExtractionError) as info:
        extract_article("https://example.com/a", fetcher=lambda url: (html, url))
    assert info.value.kind == "no_content"
    assert "paste" in info.value.user_message.lower()


def test_invalid_url_never_reaches_fetcher():
    calls = []
    with pytest.raises(ExtractionError):
        extract_article("javascript:alert(1)", fetcher=lambda url: calls.append(url))
    assert calls == []


# ------------------------------------------------------------------ fetch_html

class FakeRaw:
    """Mimics urllib3's HTTPResponse.read1: one chunk per call, b"" at the end."""

    def __init__(self, chunks, stream_error=None):
        self._chunks = list(chunks)
        self._stream_error = stream_error

    def read1(self, amt=None, decode_content=None):
        if self._chunks:
            return self._chunks.pop(0)
        if self._stream_error:
            raise self._stream_error
        return b""


class FakeResponse:
    def __init__(self, status=200, headers=None, chunks=(b"",), url="https://example.com/a",
                 stream_error=None):
        self.status_code = status
        self.headers = {"Content-Type": "text/html; charset=utf-8", **(headers or {})}
        self.raw = FakeRaw(chunks, stream_error)
        self.url = url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def use_response(monkeypatch, response=None, error=None):
    seen = {}

    def fake_get(url, **kwargs):
        seen.update(url=url, **kwargs)
        if error:
            raise error
        return response

    monkeypatch.setattr(requests, "get", fake_get)
    return seen


def test_fetch_success_with_limits(monkeypatch):
    seen = use_response(monkeypatch, FakeResponse(
        chunks=["<p>café</p>".encode("utf-8")], url="https://example.com/final"))
    html, final_url = fetch_html("https://example.com/a")
    assert html == "<p>café</p>" and final_url == "https://example.com/final"
    assert seen["stream"] is True and seen["timeout"] == (5, 10)


def test_fetch_uses_meta_charset(monkeypatch):
    body = '<meta charset="windows-1252"><p>café</p>'.encode("cp1252")
    use_response(monkeypatch, FakeResponse(headers={"Content-Type": "text/html"}, chunks=[body]))
    assert "café" in fetch_html("https://example.com/a")[0]


@pytest.mark.parametrize("response, kind", [
    (FakeResponse(status=404), "http_error"),
    (FakeResponse(status=403), "http_error"),
    (FakeResponse(status=503), "http_error"),
    (FakeResponse(headers={"Content-Type": "application/pdf"}), "unsupported_content"),
    (FakeResponse(headers={"Content-Length": str(MAX_RESPONSE_BYTES + 1)}), "too_large"),
    (FakeResponse(chunks=[b"x" * (1024 * 1024)] * 6), "too_large"),
    (FakeResponse(chunks=[b"<p>partial"],
                  stream_error=urllib3.exceptions.ProtocolError("connection broken")), "network"),
    (FakeResponse(chunks=[b"<p>partial"],
                  stream_error=urllib3.exceptions.ReadTimeoutError(None, "/", "read timed out")),
     "timeout"),
    (FakeResponse(chunks=[b"<p>partial"], stream_error=ConnectionResetError()), "network"),
])
def test_fetch_failures(monkeypatch, response, kind):
    use_response(monkeypatch, response)
    with pytest.raises(ExtractionError) as info:
        fetch_html("https://example.com/a")
    assert info.value.kind == kind


@pytest.mark.parametrize("error, kind", [
    (requests.exceptions.ConnectTimeout(), "timeout"),
    (requests.exceptions.ReadTimeout(), "timeout"),
    (requests.exceptions.ConnectionError(), "network"),
    (requests.exceptions.TooManyRedirects(), "network"),
    (requests.exceptions.InvalidURL(), "network"),
])
def test_fetch_network_errors(monkeypatch, error, kind):
    use_response(monkeypatch, error=error)
    with pytest.raises(ExtractionError) as info:
        fetch_html("https://example.com/a")
    assert info.value.kind == kind


def test_slow_drip_server_cannot_exceed_time_budget(monkeypatch):
    """Regression: a server trickling one byte at a time used to hold the download open
    for as long as it kept sending (90 s observed against a 20 s budget)."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    stop = threading.Event()

    def trickle():
        conn, _ = server.accept()
        conn.recv(4096)
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n"
                     b"Content-Length: 100000\r\n\r\n")
        give_up = time.monotonic() + 10  # so a regression fails the test instead of hanging it
        try:
            while not stop.is_set() and time.monotonic() < give_up:
                conn.sendall(b"a")
                time.sleep(0.2)
        except OSError:
            pass
        finally:
            conn.close()

    threading.Thread(target=trickle, daemon=True).start()
    monkeypatch.setattr(extraction, "TOTAL_DOWNLOAD_SECONDS", 1.5)
    start = time.monotonic()
    try:
        with pytest.raises(ExtractionError) as info:
            fetch_html(f"http://127.0.0.1:{server.getsockname()[1]}/slow")
    finally:
        stop.set()
        server.close()
    assert info.value.kind == "timeout"
    assert time.monotonic() - start < 5


def test_fetch_enforces_total_time_budget(monkeypatch):
    from types import SimpleNamespace

    clock = iter([0.0, 100.0, 200.0])
    # Replace the module's reference only, not the global time.monotonic.
    monkeypatch.setattr(extraction, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    use_response(monkeypatch, FakeResponse(chunks=[b"a", b"b"]))
    with pytest.raises(ExtractionError) as info:
        fetch_html("https://example.com/a")
    assert info.value.kind == "timeout"
