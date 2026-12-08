"""Helpers for rendering untrusted values (model output, search results, user text).

* Inside the pages' HTML snippets (``unsafe_allow_html``) every dynamic value goes
  through ``esc`` so it can only ever be text.
* Values shown with Markdown elements (``st.write``, ``st.info``, ...) go through
  ``safe_markdown`` so they cannot create links, images, headings, LaTeX, emoji
  shortcodes or Streamlit's colored-text/icon directives.
* Links go through ``safe_url``: only absolute http(s) URLs, so ``javascript:`` and
  ``data:`` links are never produced.
"""

from __future__ import annotations

import html
import re
from typing import Any, Optional
from urllib.parse import urlsplit

MAX_URL_CHARS = 2048
# Every ASCII punctuation character that Markdown or Streamlit's Markdown
# extensions give a meaning to. CommonMark allows escaping any ASCII punctuation.
_MARKDOWN_SPECIAL_RE = re.compile(r"""([\\`*_{}\[\]()<>#+\-.!|~$:=^&"'@%])""")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# GFM turns bare "http://...", "www...." and e-mail addresses into links even when their
# punctuation is backslash-escaped, so an invisible zero-width space breaks the pattern.
_ZWSP = "​"
# Applied after escaping, so ":" and "." may be preceded by a backslash.
_AUTOLINK_RE = re.compile(r"(?i)(\b[a-z][a-z0-9+.\\-]*\\?:)(//)|(\bwww)(\\?\.)|(\\?@)")
_BAD_URL_CHARS_RE = re.compile(r"[\s\x00-\x1f\x7f\\]")


def esc(value: Any) -> str:
    """HTML-escape any value for use in element text or a quoted attribute."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def safe_url(value: Any) -> Optional[str]:
    """Return an escaped http(s) URL for an href, or None for anything else."""
    if not isinstance(value, str):
        return None
    url = value.strip()
    if not url or len(url) > MAX_URL_CHARS or _BAD_URL_CHARS_RE.search(url):
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None
    return esc(url)


def safe_markdown(value: Any, *, single_line: bool = True) -> str:
    """Return text that Streamlit's Markdown renders literally.

    Markdown-significant ASCII punctuation is backslash-escaped, bare URLs and
    e-mail addresses are kept from being auto-linked, and control characters are
    removed. With ``single_line`` all whitespace runs (including newlines) become
    single spaces, so the text cannot start new block elements.
    """
    if value is None:
        return ""
    text = _CONTROL_RE.sub("", str(value))
    if single_line:
        text = " ".join(text.split())
    text = _MARKDOWN_SPECIAL_RE.sub(r"\\\1", text)
    return _AUTOLINK_RE.sub(_break_autolink, text)


def _break_autolink(match: "re.Match[str]") -> str:
    if match.group(1):  # "http\:" + ZWSP + "//"
        return match.group(1) + _ZWSP + match.group(2)
    if match.group(3):
        return match.group(3) + _ZWSP + match.group(4)
    return match.group(5) + _ZWSP


def hide_error_details() -> None:
    """Show users a generic message for unexpected exceptions instead of a traceback.

    Set at runtime (not in .streamlit/config.toml) and called by every page, so it
    applies whichever page a visitor opens first. Tracebacks still go to the server log.
    """
    try:
        import streamlit as st

        st.set_option("client.showErrorDetails", "none")
    except Exception:  # pragma: no cover - option names differ in old Streamlit versions
        pass
