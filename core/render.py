"""Helpers for putting dynamic values into the pages' existing HTML snippets.

The pages render model output, search results and user text with
``unsafe_allow_html``; everything dynamic must go through ``esc`` so a stray
``<`` or quote cannot break the layout.
"""

from __future__ import annotations

import html
from typing import Any, Optional
from urllib.parse import urlsplit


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
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return None
    return esc(url)
