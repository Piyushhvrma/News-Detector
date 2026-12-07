"""Article extraction from a news URL.

One controlled download (size cap, timeouts, content-type check) feeds both
newspaper3k and a dependency-free fallback that drops script/style/navigation.

Note: this module validates URL *shape* only. Blocking private/internal network
addresses (SSRF protection) is scheduled for Phase 1B.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Callable, Optional
from urllib.parse import urlsplit, urlunsplit

import requests
import urllib3

try:
    from newspaper import Article

    NEWSPAPER_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    NEWSPAPER_AVAILABLE = False

logger = logging.getLogger("news_detector.extraction")

MIN_ARTICLE_CHARS = 200          # less than this is not a usable article
MAX_ARTICLE_CHARS = 50_000       # longer text is cut (the model sees far less anyway)
MAX_RESPONSE_BYTES = 5 * 1024 * 1024
CONNECT_TIMEOUT_SECONDS = 5
READ_TIMEOUT_SECONDS = 10
TOTAL_DOWNLOAD_SECONDS = 20
_CHUNK_BYTES = 64 * 1024
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_ACCEPTED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")

_PASTE_HINT = " You can paste the article text into the text box instead."


class ExtractionError(Exception):
    """A URL could not be turned into article text. ``user_message`` is UI-safe."""

    def __init__(self, user_message: str, *, kind: str = "unknown") -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.kind = kind


@dataclass(frozen=True)
class ExtractedArticle:
    url: str
    final_url: str
    title: str
    text: str
    method: str  # "newspaper" or "fallback"


# --------------------------------------------------------------------------- URL


def normalize_url(raw: str) -> str:
    """Return a canonical http(s) URL or raise ExtractionError.

    Adds https:// when the scheme is missing (e.g. "www.bbc.com/news/x"),
    lowercases scheme and host, and drops the #fragment.
    """
    text = (raw or "").strip()
    if not text:
        raise ExtractionError("Please enter a link to analyze.", kind="invalid_url")
    if re.search(r"\s", text):
        raise ExtractionError("That link contains spaces. Please check it and try again.",
                              kind="invalid_url")
    if text.startswith("//"):
        text = "https:" + text
    elif not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", text):
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:(?!\d)", text):  # mailto:, javascript:, ...
            raise ExtractionError("Only http:// and https:// links are supported.",
                                  kind="invalid_url")
        text = "https://" + text

    try:
        parts = urlsplit(text)
        host = parts.hostname or ""
        port = parts.port  # raises ValueError for an invalid port
    except ValueError:
        raise ExtractionError("That doesn't look like a valid web link.", kind="invalid_url")

    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise ExtractionError("Only http:// and https:// links are supported.",
                              kind="invalid_url")
    if not host or "." not in host:
        raise ExtractionError("That doesn't look like a valid web link.", kind="invalid_url")

    netloc = host.lower()
    if ":" in netloc:  # IPv6 literal
        netloc = f"[{netloc}]"
    if port is not None:
        netloc = f"{netloc}:{port}"
    return urlunsplit((scheme, netloc, parts.path or "/", parts.query, ""))


# ---------------------------------------------------------------------- download


def _decode(body: bytes, content_type: str) -> str:
    match = re.search(r"charset=[\"']?([\w\-]+)", content_type, re.I)
    if not match:
        match = re.search(rb"<meta[^>]+charset=[\"']?([\w\-]+)", body[:4096], re.I)
    encodings = []
    if match:
        found = match.group(1)
        encodings.append(found.decode("ascii", "ignore") if isinstance(found, bytes) else found)
    encodings += ["utf-8", "cp1252"]
    for encoding in encodings:
        try:
            return body.decode(encoding)
        except (LookupError, UnicodeDecodeError):
            continue
    return body.decode("utf-8", errors="replace")


def _http_error_message(status: int) -> str:
    if status in (401, 402, 403):
        return ("The website refused access to this page (it may require a login, have a "
                "paywall, or block automated readers).")
    if status in (404, 410):
        return "That page could not be found (the link may be broken or removed)."
    if status == 429:
        return "The website is limiting requests right now. Please try again later."
    if status >= 500:
        return f"The website returned a server error (HTTP {status}). Please try again later."
    return f"The website returned an error (HTTP {status})."


def fetch_html(url: str) -> tuple[str, str]:
    """Download a page. Returns (html, final_url). Raises ExtractionError."""
    try:
        response = requests.get(
            url,
            headers={"User-Agent": _USER_AGENT,
                     "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5"},
            timeout=(CONNECT_TIMEOUT_SECONDS, READ_TIMEOUT_SECONDS),
            stream=True,
            allow_redirects=True,
        )
    except requests.exceptions.Timeout:
        raise ExtractionError("The website took too long to respond." + _PASTE_HINT,
                              kind="timeout")
    except requests.exceptions.TooManyRedirects:
        raise ExtractionError("The link redirects too many times." + _PASTE_HINT,
                              kind="network")
    except requests.exceptions.ConnectionError:
        raise ExtractionError("Could not connect to that website. Check the link and your "
                              "connection." + _PASTE_HINT, kind="network")
    except requests.exceptions.RequestException:
        raise ExtractionError("That link could not be opened." + _PASTE_HINT, kind="network")

    with response:
        if response.status_code >= 400:
            raise ExtractionError(_http_error_message(response.status_code) + _PASTE_HINT,
                                  kind="http_error")

        content_type = response.headers.get("Content-Type", "").lower()
        if content_type and not any(t in content_type for t in _ACCEPTED_CONTENT_TYPES):
            kind = content_type.split(";")[0].strip() or "unknown"
            raise ExtractionError(
                f"This link points to a file ({kind}), not a news article page." + _PASTE_HINT,
                kind="unsupported_content",
            )

        declared = response.headers.get("Content-Length", "")
        if declared.isdigit() and int(declared) > MAX_RESPONSE_BYTES:
            raise ExtractionError("This page is too large to analyze." + _PASTE_HINT,
                                  kind="too_large")

        body = _read_body(response.raw, time.monotonic() + TOTAL_DOWNLOAD_SECONDS)
        return _decode(body, content_type), response.url or url


def _read_body(raw, deadline: float) -> bytes:
    """Read the response body, enforcing the size cap and the total time budget.

    ``read1`` returns after a single network read, so the deadline is checked after
    every read. (``iter_content`` blocks until a whole chunk arrives, so a server that
    trickles bytes could hold the request open far past the budget.) Worst case is the
    budget plus one READ_TIMEOUT_SECONDS.
    """
    read1 = getattr(raw, "read1", None)
    chunks, total = [], 0
    try:
        while True:
            if time.monotonic() > deadline:
                raise ExtractionError("The website took too long to send the page."
                                      + _PASTE_HINT, kind="timeout")
            if read1 is not None:
                chunk = read1(_CHUNK_BYTES, decode_content=True)
            else:  # urllib3 < 2 has no read1; small reads keep the deadline checks frequent
                chunk = raw.read(1024, decode_content=True)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_RESPONSE_BYTES:
                raise ExtractionError("This page is too large to analyze." + _PASTE_HINT,
                                      kind="too_large")
            chunks.append(chunk)
    except (urllib3.exceptions.TimeoutError, TimeoutError):
        raise ExtractionError("The website took too long to send the page." + _PASTE_HINT,
                              kind="timeout")
    except (urllib3.exceptions.HTTPError, requests.exceptions.RequestException, OSError):
        raise ExtractionError("The download was interrupted." + _PASTE_HINT, kind="network")
    return b"".join(chunks)


# ---------------------------------------------------------------------- parsing


class _TextExtractor(HTMLParser):
    """Collects visible text, skipping scripts, styles and page chrome."""

    SKIP = {"script", "style", "noscript", "template", "svg", "iframe", "canvas",
            "head", "nav", "footer", "aside", "form", "button", "select", "figure"}
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
            "meta", "source", "track", "wbr"}
    PARAGRAPH = {"p", "h1", "h2", "h3", "blockquote"}
    BLOCK = PARAGRAPH | {"div", "section", "article", "li", "ul", "ol", "tr", "br",
                         "h4", "h5", "h6", "header", "main", "table"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._paragraph_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.all_parts: list[str] = []
        self.paragraph_parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in self.VOID:
            if tag == "br":
                self.all_parts.append("\n")
            return
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag in self.PARAGRAPH:
            self._paragraph_depth += 1
        if tag in self.BLOCK:
            self.all_parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self.PARAGRAPH and self._paragraph_depth:
            self._paragraph_depth -= 1
            self.paragraph_parts.append("\n\n")
        if tag in self.BLOCK:
            self.all_parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title_parts.append(data)
            return
        if self._skip_depth:
            return
        self.all_parts.append(data)
        if self._paragraph_depth:
            self.paragraph_parts.append(data)


def clean_text(text: str) -> str:
    """Collapse whitespace inside lines and drop blank/duplicate-blank lines."""
    lines = [re.sub(r"[ \t\r\f\v ]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned.strip()


def html_to_text(html: str) -> tuple[str, str]:
    """Fallback extraction. Returns (title, text) with scripts/styles removed."""
    parser = _TextExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # HTMLParser is lenient, but never let parsing crash a request
        logger.info("Fallback HTML parsing stopped early")
    title = clean_text("".join(parser.title_parts)).replace("\n", " ")
    paragraphs = clean_text("".join(parser.paragraph_parts))
    if len(paragraphs) >= MIN_ARTICLE_CHARS:
        return title, paragraphs
    return title, clean_text("".join(parser.all_parts))


def _newspaper_extract(url: str, html: str) -> tuple[str, str]:
    if not NEWSPAPER_AVAILABLE:
        return "", ""
    try:
        # fetch_images=False: parse() would otherwise download images from the page.
        # memoize_articles=False: don't write a scrape cache to the home directory.
        article = Article(url, fetch_images=False, memoize_articles=False)
        article.download(input_html=html)
        article.parse()
        return (article.title or "").strip(), clean_text(article.text or "")
    except Exception as exc:
        logger.info("newspaper3k could not parse the page: %s", type(exc).__name__)
        return "", ""


def extract_article(
    raw_url: str, *, fetcher: Optional[Callable[[str], tuple[str, str]]] = None
) -> ExtractedArticle:
    """Fetch and extract an article. Raises ExtractionError with a UI-safe message."""
    url = normalize_url(raw_url)
    html, final_url = (fetcher or fetch_html)(url)
    if not html or not html.strip():
        raise ExtractionError("The page was empty." + _PASTE_HINT, kind="no_content")

    title, text = _newspaper_extract(final_url, html)
    method = "newspaper"
    if len(text) < MIN_ARTICLE_CHARS:
        fallback_title, fallback_text = html_to_text(html)
        if len(fallback_text) > len(text):
            text, method = fallback_text, "fallback"
        title = title or fallback_title

    if len(text) < MIN_ARTICLE_CHARS:
        raise ExtractionError(
            "We couldn't find enough article text on this page. It may be behind a "
            "paywall, need JavaScript to load, or not be a news article." + _PASTE_HINT,
            kind="no_content",
        )
    return ExtractedArticle(
        url=url,
        final_url=final_url,
        title=title[:300],
        text=text[:MAX_ARTICLE_CHARS],
        method=method,
    )
