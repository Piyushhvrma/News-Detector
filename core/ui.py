"""Shared design system: styles, page chrome and HTML components.

Every page calls ``page_setup`` once. Components are small functions that build
HTML from fixed templates; the only way dynamic data enters them is through
``text`` (for element content) and ``core.render.safe_url`` (for links).

Rendering rules that keep ``unsafe_allow_html`` safe here:

* ``html`` only accepts markup that starts with a block-level tag and contains no
  line breaks. In Markdown a block of raw HTML ends at the first blank line, and
  whatever follows would be parsed as Markdown again (links, images, ...). A
  single line can never contain a blank line.
* ``text`` HTML-escapes a value, collapses all whitespace (so it never contains a
  line break) and also turns Markdown-significant characters into HTML entities,
  so the text stays literal even if a renderer did treat it as Markdown.

Theming: the CSS does not hard-code light or dark colors. Text and surface colors
are derived from ``currentColor`` (the active Streamlit theme's text color) with
``color-mix``, so the same rules work in the light and the dark theme, including
when a visitor switches theme in Streamlit's settings menu. No ``[theme]`` config
is used. Fonts are the ones Streamlit already bundles (no remote font requests).
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Iterable, Optional
from urllib.parse import urlsplit

import streamlit as st
from streamlit.errors import StreamlitAPIException

from core.render import safe_url

APP_NAME = "Detect Fake News Engine"
PAGE_ICON = "🔍"  # emoji favicons are drawn locally; Material icons load from Google

# (script path relative to app.py, navigation label)
ANALYZE_PAGE = "app.py"
LATEST_PAGE = "pages/Latest_News.py"
HISTORY_PAGE = "pages/History.py"
NAV_ITEMS = ((ANALYZE_PAGE, "Analyze"), (LATEST_PAGE, "Latest news"),
             (HISTORY_PAGE, "History"))

# ---------------------------------------------------------------------- escaping

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# HTML specials plus characters that mean something in (GitHub-flavoured or
# Streamlit) Markdown: links, images, emphasis, code, LaTeX, directives, autolinks.
_ENTITY_MAP = str.maketrans({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#x27;",
    "\\": "&#92;", "`": "&#96;", "*": "&#42;", "_": "&#95;", "[": "&#91;",
    "]": "&#93;", "(": "&#40;", ")": "&#41;", "!": "&#33;", "#": "&#35;",
    "|": "&#124;", "~": "&#126;", "$": "&#36;", ":": "&#58;", "@": "&#64;",
    "{": "&#123;", "}": "&#125;", "^": "&#94;", ".": "&#46;",
})
_BLOCK_START_RE = re.compile(
    r"<(?:div|section|article|aside|header|footer|nav|p|h[1-6]|ul|ol|figure)[\s>]")


def text(value: Any, max_len: Optional[int] = None) -> str:
    """Escape any value for use as element text inside ``html`` markup."""
    if value is None:
        return ""
    clean = " ".join(_CONTROL_RE.sub("", str(value)).split())
    if max_len is not None and len(clean) > max_len:
        clean = clean[: max_len - 1].rstrip() + "…"
    return clean.translate(_ENTITY_MAP)


def html(markup: str) -> None:
    """Render trusted template markup (dynamic parts already escaped with ``text``)."""
    markup = markup.replace("\r", " ").replace("\n", " ").strip()
    if not _BLOCK_START_RE.match(markup):
        raise ValueError("html() markup must start with a block-level element")
    st.markdown(markup, unsafe_allow_html=True)


def host(url: Any) -> str:
    """Escaped host name of an http(s) URL ("" if the URL is not a safe link)."""
    if not safe_url(url):
        return ""
    name = (urlsplit(url.strip()).hostname or "").lower()
    return text(name[4:] if name.startswith("www.") else name)


def format_date(value: Any) -> str:
    """Escaped, human-readable date for a search result's date field."""
    raw = " ".join(str(value or "").split())
    if not raw:
        return ""
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return text(raw, max_len=40)
    return text(f"{parsed.day} {parsed:%b %Y}")


# ---------------------------------------------------------------------- styles

_CSS = """
:root {
  --nl-font-sans: "Source Sans", "Source Sans Pro", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --nl-font-serif: "Source Serif", "Source Serif Pro", Georgia, Cambria, "Times New Roman", serif;
  --nl-s1: .25rem; --nl-s2: .5rem; --nl-s3: .75rem; --nl-s4: 1rem; --nl-s5: 1.5rem; --nl-s6: 2rem; --nl-s7: 3rem;
  --nl-r-sm: 6px; --nl-r: 10px; --nl-r-lg: 14px; --nl-r-pill: 999px;
  --nl-fs-xs: .78rem; --nl-fs-sm: .9rem; --nl-fs-md: 1rem; --nl-fs-lg: 1.15rem;
  --nl-fs-h1: clamp(1.65rem, 1.25rem + 1.5vw, 2.3rem);
  --nl-fs-h2: 1.35rem;
  --nl-accent-base: #2b5cc8;
  --nl-accent-solid: #2b5cc8;
  --nl-accent-solid-hover: #224aa3;
  --nl-good-base: #16803c;
  --nl-warn-base: #b45309;
  --nl-bad-base: #d02f2f;
}
.stApp {
  --nl-text: currentColor;
  --nl-muted: color-mix(in srgb, currentColor 70%, transparent);
  --nl-line: color-mix(in srgb, currentColor 14%, transparent);
  --nl-line-strong: color-mix(in srgb, currentColor 24%, transparent);
  --nl-surface: color-mix(in srgb, currentColor 3%, transparent);
  --nl-surface-raised: color-mix(in srgb, currentColor 5.5%, transparent);
  --nl-accent: color-mix(in srgb, var(--nl-accent-base) 60%, currentColor);
  --nl-accent-soft: color-mix(in srgb, var(--nl-accent-base) 12%, transparent);
  --nl-good: color-mix(in srgb, var(--nl-good-base) 76%, currentColor);
  --nl-good-soft: color-mix(in srgb, var(--nl-good-base) 10%, transparent);
  --nl-warn: color-mix(in srgb, var(--nl-warn-base) 78%, currentColor);
  --nl-warn-soft: color-mix(in srgb, var(--nl-warn-base) 10%, transparent);
  --nl-bad: color-mix(in srgb, var(--nl-bad-base) 78%, currentColor);
  --nl-bad-soft: color-mix(in srgb, var(--nl-bad-base) 9%, transparent);
  --nl-shadow: 0 1px 2px rgb(0 0 0 / .05), 0 10px 30px -18px rgb(0 0 0 / .25);
  --nl-dur: 160ms;
  --nl-ease: cubic-bezier(.2, .7, .2, 1);
}

/* ---------- app chrome ---------- */
[data-testid="stDecoration"], [data-testid="stAppDeployButton"] { display: none !important; }
/* Navigation lives in the page header; the sidebar would only repeat it. */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"] { display: none !important; }
[data-testid="stHeaderActionElements"] { display: none !important; }
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] style) { display: none; }
.stApp [data-testid="stMainBlockContainer"] { max-width: 1120px; padding: 3.75rem 2rem 4.5rem; }
@media (max-width: 640px) {
  .stApp [data-testid="stMainBlockContainer"] { padding: 3.5rem 1rem 3rem; }
  /* stacked columns: same spacing as other stacked blocks */
  .stApp [data-testid="stHorizontalBlock"] { row-gap: 1rem; }
}
.stApp { -webkit-font-smoothing: antialiased; }
.stApp .nl-sr { position: absolute; width: 1px; height: 1px; margin: -1px; padding: 0; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; border: 0; }

/* ---------- navigation ---------- */
.stApp .st-key-nl-nav { border-bottom: 1px solid var(--nl-line); padding-bottom: var(--nl-s2); margin-bottom: var(--nl-s2); }
.stApp .st-key-nl-nav [data-testid="stHorizontalBlock"] { align-items: center; gap: var(--nl-s2); flex-wrap: wrap; }
.stApp .st-key-nl-nav [data-testid="stColumn"] { min-width: 0; }
.stApp .st-key-nl-nav [data-testid="stElementContainer"] { margin: 0 !important; }
.stApp .st-key-nl-nav [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.stApp .nl-brand { display: flex; align-items: center; gap: .6rem; margin: 0; font-weight: 650; font-size: 1.02rem; letter-spacing: -.01em; white-space: nowrap; }
.stApp .nl-brand-mark { position: relative; flex: none; width: 22px; height: 22px; border: 1.5px solid currentColor; border-radius: 5px; }
.stApp .nl-brand-mark::before { content: ""; position: absolute; left: 4px; right: 4px; top: 5px; height: 2px; border-radius: 1px; background: currentColor; box-shadow: 0 4px 0 0 var(--nl-muted), 0 8px 0 0 var(--nl-muted); }
.stApp .nl-brand-mark::after { content: ""; position: absolute; right: 3px; bottom: 3px; width: 6px; height: 6px; border-radius: 50%; background: var(--nl-accent); }
.stApp .st-key-nl-nav [data-testid="stPageLink"] { display: flex; justify-content: center; }
.stApp .st-key-nl-nav [data-testid="stPageLink-NavLink"],
.stApp .nl-nav-current { display: flex; align-items: center; justify-content: center; min-height: 44px; margin: 0; padding: .35rem .8rem; border-radius: var(--nl-r-sm); text-decoration: none; white-space: nowrap; transition: background-color var(--nl-dur) var(--nl-ease), color var(--nl-dur) var(--nl-ease); }
.stApp .st-key-nl-nav [data-testid="stPageLink-NavLink"] p { color: var(--nl-muted); font-size: .95rem; font-weight: 500; }
.stApp .st-key-nl-nav [data-testid="stPageLink-NavLink"]:hover { background: var(--nl-surface-raised); }
.stApp .st-key-nl-nav [data-testid="stPageLink-NavLink"]:hover p { color: var(--nl-text); }
.stApp .nl-nav-current { width: fit-content; margin: 0 auto; font-size: .95rem; font-weight: 650; border-radius: 0; box-shadow: inset 0 -2px 0 var(--nl-accent); }
@media (max-width: 640px) {
  .stApp .st-key-nl-nav [data-testid="stHorizontalBlock"] { gap: 0 var(--nl-s1); }
  .stApp .st-key-nl-nav [data-testid="stColumn"] { flex: 1 1 0 !important; width: auto !important; min-width: 0 !important; }
  .stApp .st-key-nl-nav [data-testid="stColumn"]:first-child { flex: 1 1 100% !important; padding: .1rem 0 .25rem; }
  .stApp .st-key-nl-nav [data-testid="stPageLink-NavLink"], .stApp .nl-nav-current { padding: .35rem .4rem; }
  .stApp .st-key-nl-nav [data-testid="stPageLink-NavLink"] p, .stApp .nl-nav-current { font-size: .9rem; }
}

/* ---------- typography ---------- */
.stApp .nl-hero { max-width: 46rem; margin: var(--nl-s5) 0 var(--nl-s5); }
.stApp .nl-eyebrow { margin: 0 0 .45rem; font-size: var(--nl-fs-xs); font-weight: 650; letter-spacing: .08em; text-transform: uppercase; color: var(--nl-muted); }
.stApp h1.nl-h1 { margin: 0 0 .6rem; padding: 0; font-family: var(--nl-font-serif); font-size: var(--nl-fs-h1); font-weight: 600; line-height: 1.15; letter-spacing: -.015em; }
.stApp p.nl-lead { margin: 0; font-size: 1.06rem; line-height: 1.6; color: var(--nl-muted); }
.stApp h2.nl-h2 { margin: 0; padding: 0; font-family: var(--nl-font-serif); font-size: var(--nl-fs-h2); font-weight: 600; line-height: 1.25; letter-spacing: -.01em; }
.stApp h3.nl-h3 { margin: 0 0 .6rem; padding: 0; font-size: var(--nl-fs-md); font-weight: 650; line-height: 1.35; }
.stApp .nl-section-head { display: flex; align-items: baseline; justify-content: space-between; flex-wrap: wrap; gap: .35rem 1rem; margin: var(--nl-s5) 0 0; padding-top: var(--nl-s5); border-top: 1px solid var(--nl-line); }
.stApp .nl-section-head.nl-flush { border-top: 0; padding-top: 0; margin-top: var(--nl-s2); }
.stApp .nl-meta { margin: 0; font-size: var(--nl-fs-sm); color: var(--nl-muted); line-height: 1.5; overflow-wrap: anywhere; }
.stApp .nl-meta a, .stApp a.nl-link { color: var(--nl-accent); font-weight: 600; text-decoration: none; text-underline-offset: 3px; }
.stApp .nl-meta a:hover, .stApp a.nl-link:hover { text-decoration: underline; }
.stApp .nl-dot { margin: 0 .4rem; opacity: .6; }
.stApp p.nl-linkline { margin: 0; font-size: var(--nl-fs-sm); line-height: 1.5; }

/* ---------- tone (verdict colors; always paired with an icon and a word) ---------- */
.stApp .nl-tone-good { --nl-tone: var(--nl-good); --nl-tone-soft: var(--nl-good-soft); }
.stApp .nl-tone-warn { --nl-tone: var(--nl-warn); --nl-tone-soft: var(--nl-warn-soft); }
.stApp .nl-tone-bad { --nl-tone: var(--nl-bad); --nl-tone-soft: var(--nl-bad-soft); }
.stApp .nl-tone-neutral { --nl-tone: var(--nl-muted); --nl-tone-soft: var(--nl-surface); }

/* ---------- verdict panel ---------- */
.stApp .nl-verdict { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); gap: var(--nl-s5); margin: var(--nl-s4) 0 0; padding: var(--nl-s5); border: 1px solid var(--nl-line); border-left: 4px solid var(--nl-tone); border-radius: var(--nl-r-lg); background: var(--nl-tone-soft); }
.stApp .nl-verdict-head { display: flex; align-items: flex-start; gap: .9rem; }
.stApp .nl-icon { flex: none; display: inline-grid; place-items: center; width: 2.4rem; height: 2.4rem; border: 2px solid var(--nl-tone); border-radius: 50%; color: var(--nl-tone); font-size: 1.05rem; font-weight: 700; line-height: 1; }
.stApp p.nl-verdict-label { margin: 0; font-family: var(--nl-font-serif); font-size: clamp(1.6rem, 1.35rem + .9vw, 2.05rem); font-weight: 600; line-height: 1.1; color: var(--nl-tone); }
.stApp p.nl-verdict-gloss { margin: .45rem 0 0; line-height: 1.55; color: var(--nl-muted); }
.stApp .nl-score { padding-left: var(--nl-s5); border-left: 1px solid var(--nl-line); }
.stApp p.nl-score-value { margin: 0; font-size: 2.1rem; font-weight: 650; line-height: 1; font-variant-numeric: tabular-nums; }
.stApp .nl-score-value span, .stApp .nl-stat-value span { font-size: .5em; font-weight: 500; color: var(--nl-muted); margin-left: .15rem; }
.stApp .nl-meter { height: 6px; margin: .7rem 0 .55rem; overflow: hidden; border-radius: var(--nl-r-pill); background: var(--nl-line); }
.stApp .nl-meter > span { display: block; height: 100%; border-radius: inherit; background: var(--nl-text); opacity: .75; }
.stApp p.nl-note-sm { margin: 0; font-size: var(--nl-fs-sm); line-height: 1.5; color: var(--nl-muted); }
@media (max-width: 720px) {
  .stApp .nl-verdict { grid-template-columns: 1fr; gap: var(--nl-s4); padding: var(--nl-s4); }
  .stApp .nl-score { padding: var(--nl-s4) 0 0; border-left: 0; border-top: 1px solid var(--nl-line); }
}

/* ---------- stats ---------- */
.stApp .nl-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 220px), 1fr)); gap: var(--nl-s3); margin: var(--nl-s3) 0 0; }
.stApp .nl-stat { padding: var(--nl-s4); border: 1px solid var(--nl-line); border-radius: var(--nl-r); background: var(--nl-surface); }
.stApp p.nl-stat-label { margin: 0 0 .35rem; font-size: var(--nl-fs-xs); font-weight: 650; letter-spacing: .06em; text-transform: uppercase; color: var(--nl-muted); }
.stApp p.nl-stat-value { margin: 0; font-size: 1.4rem; font-weight: 650; line-height: 1.2; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }

/* ---------- prose & lists ---------- */
.stApp .nl-panel { margin: var(--nl-s4) 0 0; padding: var(--nl-s4) var(--nl-s5); border: 1px solid var(--nl-line); border-radius: var(--nl-r); background: var(--nl-surface); }
.stApp .nl-panel p.nl-body { margin: 0; line-height: 1.65; overflow-wrap: anywhere; }
.stApp .nl-columns { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr)); gap: var(--nl-s5); margin: var(--nl-s5) 0 0; }
.stApp ol.nl-list, .stApp ul.nl-list { display: grid; gap: .5rem; margin: 0; padding: 0; list-style: none; }
.stApp .nl-list li { display: flex; align-items: flex-start; gap: .7rem; margin: 0; padding: .7rem .85rem; border: 1px solid var(--nl-line); border-radius: var(--nl-r-sm); background: var(--nl-surface); font-size: var(--nl-fs-md); line-height: 1.55; overflow-wrap: anywhere; }
.stApp .nl-list li::marker { content: none; }
.stApp .nl-marker { flex: none; display: inline-grid; place-items: center; width: 1.4rem; height: 1.4rem; margin-top: .1rem; border: 1.5px solid var(--nl-tone, var(--nl-line-strong)); border-radius: 50%; color: var(--nl-tone, var(--nl-muted)); font-size: .72rem; font-weight: 700; line-height: 1; }
.stApp p.nl-empty-inline { margin: 0; padding: .7rem .85rem; border: 1px dashed var(--nl-line-strong); border-radius: var(--nl-r-sm); color: var(--nl-muted); font-size: var(--nl-fs-sm); }

/* ---------- stories (related coverage, latest news) ---------- */
.stApp .nl-story-list { margin: var(--nl-s3) 0 0; }
.stApp .nl-story { padding: var(--nl-s4) 0; border-top: 1px solid var(--nl-line); }
.stApp .nl-story:first-child { border-top: 0; padding-top: var(--nl-s2); }
.stApp p.nl-source { display: flex; flex-wrap: wrap; align-items: center; gap: .2rem; margin: 0; font-size: var(--nl-fs-xs); font-weight: 650; letter-spacing: .05em; text-transform: uppercase; color: var(--nl-muted); }
.stApp h3.nl-story-title { margin: .3rem 0 .35rem; padding: 0; font-size: 1.06rem; font-weight: 650; line-height: 1.38; overflow-wrap: anywhere; }
.stApp h3.nl-story-title a { color: inherit; text-decoration: none; }
.stApp h3.nl-story-title a:hover { color: var(--nl-accent); text-decoration: underline; text-underline-offset: 3px; }
.stApp p.nl-story-body { display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; margin: 0 0 .5rem; font-size: var(--nl-fs-sm); line-height: 1.55; color: var(--nl-muted); overflow-wrap: anywhere; }

/* ---------- badges ---------- */
.stApp .nl-badge { display: inline-flex; align-items: center; gap: .35rem; padding: .18rem .6rem .18rem .45rem; border: 1px solid color-mix(in srgb, var(--nl-tone) 40%, transparent); border-radius: var(--nl-r-pill); background: var(--nl-tone-soft); color: var(--nl-tone); font-size: var(--nl-fs-sm); font-weight: 650; line-height: 1.4; white-space: nowrap; }
.stApp .nl-badge-icon { font-size: .8em; }
.stApp .nl-chip { display: inline-flex; align-items: center; padding: .12rem .5rem; border: 1px solid var(--nl-line); border-radius: var(--nl-r-pill); font-size: var(--nl-fs-xs); color: var(--nl-muted); }
.stApp .nl-row { display: flex; flex-wrap: wrap; align-items: center; gap: .45rem .75rem; margin: 0; }
.stApp .nl-row .nl-meta { font-variant-numeric: tabular-nums; }
.stApp p.nl-snippet { margin: .55rem 0 .15rem; font-size: 1.02rem; font-weight: 600; line-height: 1.45; overflow-wrap: anywhere; }

/* ---------- notes & empty states ---------- */
.stApp .nl-note { display: flex; gap: .7rem; margin: var(--nl-s5) 0 0; padding: .9rem 1rem; border: 1px solid var(--nl-line); border-radius: var(--nl-r); background: var(--nl-surface); font-size: var(--nl-fs-sm); line-height: 1.6; color: var(--nl-muted); }
.stApp .nl-note strong { color: var(--nl-text); font-weight: 650; }
.stApp .nl-note .nl-marker { --nl-tone: var(--nl-muted); }
.stApp .nl-note p { margin: 0; }
.stApp .nl-empty { padding: var(--nl-s6) var(--nl-s5); border: 1px dashed var(--nl-line-strong); border-radius: var(--nl-r-lg); text-align: center; }
.stApp p.nl-empty-title { margin: 0 0 .35rem; font-family: var(--nl-font-serif); font-size: 1.25rem; font-weight: 600; }
.stApp p.nl-empty-text { max-width: 34rem; margin: 0 auto; color: var(--nl-muted); line-height: 1.6; }
.stApp p.nl-status { display: flex; align-items: center; gap: .5rem; margin: 0; font-size: var(--nl-fs-sm); color: var(--nl-muted); line-height: 1.5; overflow-wrap: anywhere; }
.stApp .nl-status-dot { flex: none; width: .5rem; height: .5rem; border-radius: 50%; background: var(--nl-line-strong); }
.stApp .nl-status-ready .nl-status-dot { background: var(--nl-accent); }

/* ---------- Streamlit widgets: accent, focus and touch targets ---------- */
.stApp [data-testid="stBaseButton-primary"], .stApp [data-testid="stBaseButton-primaryFormSubmit"] { min-height: 2.75rem; padding: .5rem 1.25rem; border: 1px solid var(--nl-accent-solid); border-radius: 8px; background-color: var(--nl-accent-solid); color: #fff; font-weight: 650; box-shadow: var(--nl-shadow); transition: background-color var(--nl-dur) var(--nl-ease), transform var(--nl-dur) var(--nl-ease); }
.stApp [data-testid="stBaseButton-primary"]:hover, .stApp [data-testid="stBaseButton-primaryFormSubmit"]:hover,
.stApp [data-testid="stBaseButton-primary"]:focus:not(:active), .stApp [data-testid="stBaseButton-primaryFormSubmit"]:focus:not(:active) { border-color: var(--nl-accent-solid-hover); background-color: var(--nl-accent-solid-hover); color: #fff; }
.stApp [data-testid="stBaseButton-primary"]:active, .stApp [data-testid="stBaseButton-primaryFormSubmit"]:active { transform: translateY(1px); background-color: var(--nl-accent-solid-hover); color: #fff; }
.stApp [data-testid="stBaseButton-primary"] p, .stApp [data-testid="stBaseButton-primaryFormSubmit"] p { font-weight: 650; }
.stApp [data-testid="stBaseButton-secondary"], .stApp [data-testid="stBaseButton-secondaryFormSubmit"] { min-height: 2.75rem; border-color: var(--nl-line-strong); border-radius: 8px; transition: border-color var(--nl-dur) var(--nl-ease), color var(--nl-dur) var(--nl-ease), background-color var(--nl-dur) var(--nl-ease); }
.stApp [data-testid="stBaseButton-secondary"]:hover, .stApp [data-testid="stBaseButton-secondary"]:focus:not(:active),
.stApp [data-testid="stBaseButton-secondaryFormSubmit"]:hover { border-color: var(--nl-accent); color: var(--nl-accent); background-color: var(--nl-accent-soft); }
.stApp [data-testid="stBaseButton-secondary"]:active { border-color: var(--nl-accent); background-color: var(--nl-accent-soft); color: var(--nl-accent); }
.stApp button:focus-visible, .stApp a:focus-visible, .stApp summary:focus-visible { outline: 2px solid var(--nl-accent); outline-offset: 2px; box-shadow: none; }
.stApp [data-baseweb="input"]:focus-within, .stApp [data-baseweb="textarea"]:focus-within,
.stApp [data-baseweb="select"] > div:focus-within { border-color: var(--nl-accent) !important; box-shadow: 0 0 0 1px var(--nl-accent); }
.stApp [data-baseweb="tab-list"] { gap: var(--nl-s4); }
/* Streamlit colors the selected tab with the primary color; inherit the text color. */
.stApp button[data-baseweb="tab"] { min-height: 44px; color: inherit; }
.stApp button[data-baseweb="tab"] p { font-size: .98rem; font-weight: 500; color: var(--nl-muted); }
.stApp button[data-baseweb="tab"][aria-selected="true"] p { color: var(--nl-text); font-weight: 650; }
.stApp button[data-baseweb="tab"]:hover, .stApp button[data-baseweb="tab"]:focus { color: inherit; }
.stApp button[data-baseweb="tab"]:hover p { color: var(--nl-accent); }
.stApp [data-baseweb="tab-highlight"] { background-color: var(--nl-accent) !important; }
.stApp [data-testid="stWidgetLabel"] p { font-weight: 600; }
.stApp [data-testid="stCaptionContainer"] { color: var(--nl-muted); }
.stApp [data-testid="stPageLink-NavLink"] { min-height: 44px; }

/* ---------- motion ---------- */
@media (prefers-reduced-motion: reduce) {
  .stApp *, .stApp *::before, .stApp *::after { animation-duration: .01ms !important; animation-iteration-count: 1 !important; transition-duration: .01ms !important; scroll-behavior: auto !important; }
}
"""
_CSS_ONE_LINE = " ".join(_CSS.split())


def inject_styles() -> None:
    st.markdown(f"<style>{_CSS_ONE_LINE}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------- navigation

def page_link(page: str, label: str, **kwargs: Any) -> None:
    """``st.page_link`` that degrades to plain text when the page can't be resolved
    (e.g. when a page file is run on its own instead of through app.py)."""
    try:
        st.page_link(page, label=label, **kwargs)
    except (StreamlitAPIException, KeyError):
        # KeyError: Streamlit 1.46 raises it for some unresolvable pages in AppTest.
        html(f'<p class="nl-meta">{text(label)}</p>')


def switch_page(page: str) -> bool:
    """Go to another page; returns False if the page can't be resolved."""
    try:
        st.switch_page(page)
    except StreamlitAPIException:
        return False
    return True  # pragma: no cover - switch_page normally stops the script


def page_setup(current: str) -> None:
    """Styles plus the top navigation bar. ``current`` is one of NAV_ITEMS' paths."""
    inject_styles()
    with st.container(key="nl-nav"):
        columns = st.columns([3.4, 1, 1, 1], vertical_alignment="center", gap="small")
        with columns[0]:
            html('<p class="nl-brand"><span class="nl-brand-mark" aria-hidden="true">'
                 f'</span><span>{text(APP_NAME)}</span></p>')
        for column, (path, label) in zip(columns[1:], NAV_ITEMS):
            with column:
                if path == current:
                    # Not a link: the current page is marked by weight, an underline
                    # and aria-current, not by color alone.
                    html(f'<p class="nl-nav-current" aria-current="page">{text(label)}</p>')
                else:
                    page_link(path, label)


def hero(eyebrow: str, title: str, lead: str) -> None:
    html(f'<header class="nl-hero"><p class="nl-eyebrow">{text(eyebrow)}</p>'
         f'<h1 class="nl-h1">{text(title)}</h1><p class="nl-lead">{text(lead)}</p></header>')


def section_heading(title: str, meta: str = "", *, flush: bool = False) -> None:
    """``meta`` is trusted markup built by the caller from escaped parts."""
    css = "nl-section-head nl-flush" if flush else "nl-section-head"
    meta_html = f'<p class="nl-meta">{meta}</p>' if meta else ""
    html(f'<div class="{css}"><h2 class="nl-h2">{text(title)}</h2>{meta_html}</div>')


def empty_state(title: str, body: str) -> None:
    html(f'<div class="nl-empty"><p class="nl-empty-title">{text(title)}</p>'
         f'<p class="nl-empty-text">{text(body)}</p></div>')


def status_line(message: str, *, ready: bool) -> None:
    css = "nl-status nl-status-ready" if ready else "nl-status"
    html(f'<p class="{css}"><span class="nl-status-dot" aria-hidden="true"></span>'
         f'<span>{text(message)}</span></p>')


# ---------------------------------------------------------------------- verdicts

# verdict -> (tone, icon, plain-language reading of the AI's label)
VERDICT_STYLE = {
    "Credible": ("good", "✓", "The AI found this content broadly consistent with "
                              "credible reporting."),
    "Questionable": ("warn", "?", "The AI found mixed, unclear or unverified signals "
                                  "in this content."),
    "Fake": ("bad", "✕", "The AI found strong signs that this content is false or "
                         "misleading."),
}
UNREADABLE = ("neutral", "–", "")


def verdict_style(verdict: Any) -> tuple[str, str, str]:
    return VERDICT_STYLE.get(verdict, UNREADABLE)


def badge(verdict: str) -> str:
    """Verdict badge markup: icon + word, so it never depends on color alone."""
    tone, icon, _ = verdict_style(verdict)
    return (f'<span class="nl-badge nl-tone-{tone}"><span class="nl-badge-icon" '
            f'aria-hidden="true">{icon}</span>{text(verdict)}</span>')


def score_value(value: Any) -> Optional[int]:
    """A 0-100 integer score, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return max(0, min(100, int(round(value))))


def _score_markup(value: Any, css: str) -> str:
    score = score_value(value)
    if score is None:
        return f'<p class="{css}">N/A</p>'
    return f'<p class="{css}">{score}<span>/100</span></p>'


def verdict_panel(metrics: dict) -> None:
    verdict = metrics["verdict"]
    tone, icon, gloss = verdict_style(verdict)
    score = score_value(metrics.get("authenticity_score"))
    meter = ""
    if score is not None:
        meter = (f'<div class="nl-meter" role="img" aria-label="{score} out of 100">'
                 f'<span style="width:{score}%"></span></div>')
    score_note = ("The AI's 0–100 rating of how authentic the content appears. "
                  "A model estimate, not a probability or a fact-check."
                  if score is not None else "The AI did not return a usable score.")
    html(f'<section class="nl-verdict nl-tone-{tone}" aria-label="AI verdict">'
         f'<div class="nl-verdict-head"><span class="nl-icon" aria-hidden="true">{icon}</span>'
         f'<div><p class="nl-eyebrow">AI verdict</p>'
         f'<p class="nl-verdict-label">{text(verdict)}</p>'
         f'<p class="nl-verdict-gloss">{text(gloss)}</p></div></div>'
         f'<div class="nl-score"><p class="nl-eyebrow">Authenticity score</p>'
         f'{_score_markup(score, "nl-score-value")}{meter}'
         f'<p class="nl-note-sm">{text(score_note)}</p></div></section>')


def stat_cards(metrics: dict) -> None:
    bias = score_value(metrics.get("bias_score"))
    bias_note = ("The AI's 0–100 rating of one-sided or loaded framing; higher means "
                 "more bias." if bias is not None else "The AI did not return a usable score.")
    html('<div class="nl-stats">'
         f'<div class="nl-stat"><p class="nl-stat-label">Bias score</p>'
         f'{_score_markup(bias, "nl-stat-value")}<p class="nl-note-sm">{text(bias_note)}</p></div>'
         f'<div class="nl-stat"><p class="nl-stat-label">Topic</p>'
         f'<p class="nl-stat-value">{text(metrics.get("category") or "General")}</p>'
         f'<p class="nl-note-sm">As classified by the AI.</p></div></div>')


def summary_panel(summary: str) -> None:
    html(f'<section class="nl-panel" aria-label="Summary"><h3 class="nl-h3">Summary</h3>'
         f'<p class="nl-body">{text(summary or "The AI did not provide a summary.")}</p>'
         '</section>')


def _list(items: Iterable[Any], *, tone: str, numbered: bool, empty: str) -> str:
    items = [item for item in items if text(item)]
    if not items:
        return f'<p class="nl-empty-inline">{text(empty)}</p>'
    tag = "ol" if numbered else "ul"
    rows = "".join(
        f'<li class="nl-tone-{tone}"><span class="nl-marker" aria-hidden="true">'
        f'{n if numbered else "!"}</span><span>{text(item)}</span></li>'
        for n, item in enumerate(items, 1))
    return f'<{tag} class="nl-list">{rows}</{tag}>'


def findings_and_flags(findings: list, flags: list) -> None:
    html('<div class="nl-columns">'
         '<section aria-label="Key findings"><h3 class="nl-h3">Key findings</h3>'
         + _list(findings, tone="neutral", numbered=True,
                 empty="The AI did not list any key findings.")
         + '</section><section aria-label="Red flags"><h3 class="nl-h3">Red flags</h3>'
         + _list(flags, tone="bad", numbered=False,
                 empty="The AI did not report any red flags. That is not a guarantee "
                       "the content is accurate.")
         + '</section></div>')


def story_markup(item: dict, *, heading: bool = True) -> str:
    """One news story: source label, date, linked title, description, link."""
    href = safe_url(item.get("url"))
    title = text(item.get("title") or item.get("url") or "Untitled story")
    source = text(item.get("source")) or host(item.get("url")) or "Unknown source"
    date = format_date(item.get("date"))
    label = f'<p class="nl-source"><span>{source}</span>'
    if date:
        label += f'<span class="nl-dot" aria-hidden="true">·</span><span>{date}</span>'
    label += "</p>"
    if href:
        title_html = (f'<a href="{href}" target="_blank" rel="noopener noreferrer">'
                      f'{title}</a>')
    else:
        title_html = title
    title_block = (f'<h3 class="nl-story-title">{title_html}</h3>' if heading
                   else f'<p class="nl-story-title">{title_html}</p>')
    body = text(item.get("body"))
    body_html = f'<p class="nl-story-body">{body}</p>' if body else ""
    link = ""
    if href:
        link = (f'<p class="nl-linkline"><a class="nl-link" href="{href}" target="_blank" '
                f'rel="noopener noreferrer">Read on {host(item.get("url"))}'
                '<span aria-hidden="true"> ↗</span><span class="nl-sr"> (opens in a new tab)'
                '</span></a></p>')
    return f'<article class="nl-story">{label}{title_block}{body_html}{link}</article>'


def story_list(items: list) -> None:
    html('<div class="nl-story-list">' + "".join(story_markup(i) for i in items) + "</div>")


def note(title: str, body: str) -> None:
    html(f'<aside class="nl-note"><span class="nl-marker" aria-hidden="true">i</span>'
         f'<p><strong>{text(title)}</strong> {text(body)}</p></aside>')


ADVISORY = ("AI assessments are advisory and can be wrong. The model reads only the text "
            "that was analyzed: it does not browse the web or check claims against other "
            "sources. Related coverage comes from a separate news search and is not part "
            "of the assessment. Check important claims with trusted sources before "
            "sharing them.")


def result_as_text(packet: dict, metrics: dict) -> str:
    """Plain-text version of a result for the copy box (shown with st.code)."""
    def score(value: Any) -> str:
        number = score_value(value)
        return "N/A" if number is None else f"{number}/100"

    findings = [f"- {item}" for item in metrics.get("key_findings") or []]
    flags = [f"- {item}" for item in metrics.get("red_flags") or []]
    lines = [
        f"AI verdict: {metrics['verdict']}",
        f"Authenticity score: {score(metrics.get('authenticity_score'))} "
        "(model estimate, not a probability)",
        f"Bias score: {score(metrics.get('bias_score'))}",
        f"Topic: {metrics.get('category') or 'General'}",
        "",
        "Summary:",
        metrics.get("headline_status") or "The AI did not provide a summary.",
        "",
        "Key findings:",
        *(findings or ["- None listed"]),
        "",
        "Red flags:",
        *(flags or ["- None reported"]),
    ]
    source = packet.get("source_url")
    if isinstance(source, str) and source:
        lines += ["", f"Source: {source}"]
    if packet.get("timestamp"):
        lines.append(f"Analyzed: {packet['timestamp']}")
    lines += ["", ADVISORY]
    return "\n".join(str(line) for line in lines)
