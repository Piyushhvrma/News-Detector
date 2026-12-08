"""Article extraction from a news URL.

All network access goes through ``core.netguard.safe_get``, which enforces the SSRF
policy (public addresses only, validated DNS, IP-pinned connections, re-validated
redirects) plus a total time budget and a byte cap that also applies after
decompression. One download feeds both newspaper3k and a dependency-free fallback
that drops scripts, styles, navigation and visually hidden elements.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Callable, Optional

from core import netguard
from core.netguard import FetchError

try:
    from newspaper import Article

    NEWSPAPER_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    NEWSPAPER_AVAILABLE = False

try:
    import lxml.html

    LXML_AVAILABLE = True
except ImportError:  # pragma: no cover - lxml ships with newspaper3k
    LXML_AVAILABLE = False

logger = logging.getLogger("news_detector.extraction")

MIN_ARTICLE_CHARS = 200          # less than this is not a usable article
MAX_ARTICLE_CHARS = 50_000       # longer text is cut (the model sees far less anyway)
MAX_RESPONSE_BYTES = 5 * 1024 * 1024   # applies to raw AND decompressed bytes
TOTAL_DOWNLOAD_SECONDS = 20      # whole fetch: DNS, connect, redirects and body
                                 # (worst case: plus one stalled read, at most 10 s)
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_REQUEST_HEADERS = {
    "User-Agent": _USER_AGENT,
    "Accept": "text/html,application/xhtml+xml;q=0.9,text/plain;q=0.8",
    "Accept-Encoding": "gzip, deflate",
    "Accept-Language": "en;q=0.9,*;q=0.5",
}
_ACCEPTED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")

_PASTE_HINT = " You can paste the article text into the text box instead."
_NO_PASTE_HINT_KINDS = {"invalid_url", "blocked", "blocked_redirect"}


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


def _from_fetch_error(exc: FetchError) -> ExtractionError:
    hint = "" if exc.kind in _NO_PASTE_HINT_KINDS else _PASTE_HINT
    return ExtractionError(exc.user_message + hint, kind=exc.kind)


# --------------------------------------------------------------------------- URL


def normalize_url(raw: str) -> str:
    """Return a canonical http(s) URL or raise ExtractionError (no network access).

    Adds https:// when the scheme is missing (e.g. "www.bbc.com/news/x"), lowercases
    scheme and host, drops the #fragment, and applies the static SSRF policy
    (no credentials, internal hostnames, private IP literals or odd ports).
    """
    try:
        return netguard.normalize_url(raw).url
    except FetchError as exc:
        raise _from_fetch_error(exc)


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


def fetch_html(url: str) -> tuple[str, str]:
    """Download a page safely. Returns (html, final_url). Raises ExtractionError."""
    try:
        result = netguard.safe_get(
            url,
            headers=_REQUEST_HEADERS,
            max_bytes=MAX_RESPONSE_BYTES,
            total_seconds=TOTAL_DOWNLOAD_SECONDS,
            accepted_content_types=_ACCEPTED_CONTENT_TYPES,
        )
    except FetchError as exc:
        raise _from_fetch_error(exc)
    return _decode(result.body, result.content_type), result.final_url


# ---------------------------------------------------------------------- parsing


_HIDDEN_STYLE_RE = re.compile(
    r"display:none|visibility:hidden|font-size:0(?![.\d]*[1-9])|opacity:0(?![.\d]*[1-9])")


def _is_hidden(attrs: dict) -> bool:
    """True for elements a reader never sees (a common place to hide injected text)."""
    if "hidden" in attrs:
        return True
    if (attrs.get("aria-hidden") or "").strip().lower() == "true":
        return True
    style = re.sub(r"\s+", "", (attrs.get("style") or "").lower())
    return bool(_HIDDEN_STYLE_RE.search(style))


class _TextExtractor(HTMLParser):
    """Collects visible text, skipping scripts, styles, page chrome and hidden elements."""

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
        self._hidden_tag: Optional[str] = None
        self._hidden_nest = 0
        self.title_parts: list[str] = []
        self.all_parts: list[str] = []
        self.paragraph_parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if self._hidden_tag is not None:
            if tag == self._hidden_tag:
                self._hidden_nest += 1
            return
        if tag not in self.VOID and _is_hidden({k.lower(): v for k, v in attrs}):
            self._hidden_tag, self._hidden_nest = tag, 1
            return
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
        if self._hidden_tag is not None:
            if tag == self._hidden_tag:
                self._hidden_nest -= 1
                if self._hidden_nest <= 0:
                    self._hidden_tag = None
            return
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
        if self._hidden_tag is not None:
            return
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


_HIDDEN_XPATH = (
    "//*[@hidden] | //*[translate(@aria-hidden, 'TRUE', 'true')='true'] | //*[@style]"
)


def strip_hidden_elements(html: str) -> str:
    """Remove visually hidden elements and comments before any text extraction.

    Hidden text is invisible to readers but would otherwise reach the model, which
    makes it a convenient place to plant instructions. Best effort: CSS classes and
    external stylesheets can still hide text and are not evaluated.
    """
    if not LXML_AVAILABLE or not html.strip():
        return html
    try:
        doc = lxml.html.document_fromstring(html)
        for comment in doc.xpath("//comment()"):
            if comment.getparent() is not None:
                comment.drop_tree()
        for element in doc.xpath(_HIDDEN_XPATH):
            if element.getparent() is None:
                continue
            attrs = {k.lower(): v for k, v in element.attrib.items()}
            if _is_hidden(attrs):
                element.drop_tree()
        return lxml.html.tostring(doc, encoding="unicode")
    except Exception as exc:  # malformed markup: keep the original, the fallback also filters
        logger.info("Hidden-element cleanup skipped: %s", type(exc).__name__)
        return html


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

    html = strip_hidden_elements(html)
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
