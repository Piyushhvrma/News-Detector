import logging
import uuid
from dataclasses import asdict
from datetime import datetime
from urllib.parse import urlsplit

import streamlit as st

from core import ui
from core.config import EXTRACTION_CACHE_TTL_SECONDS, MAX_PASTED_CHARS, get_settings
from core.extraction import ExtractionError, extract_article, normalize_url
from core.llm import CATEGORY_SCOPES, AnalysisError, analyze_content
from core.ratelimit import session_allow, wait_message
from core.render import hide_error_details, safe_markdown, safe_url
from core.search import SearchError, search_news
from core.session import append_history
from core.validation import InvalidAnalysisError, normalize_analysis

logger = logging.getLogger("news_detector.app")
hide_error_details()

st.set_page_config(
    page_title=f"Analyze · {ui.APP_NAME}",
    page_icon=ui.PAGE_ICON,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Shared multi-page session state
if "history" not in st.session_state:
    st.session_state.history = []
if "active_result" not in st.session_state:
    st.session_state.active_result = None

ui.page_setup(ui.ANALYZE_PAGE)
ui.hero(
    "AI-powered news analysis & verification",
    "Check a story before you share it",
    "Paste an article or a link. An AI model reviews the writing for credibility "
    "signals and red flags, and a news search looks for related coverage. "
    "Results are advisory, not a verdict of truth.",
)

RELATED_RESULTS = 3
TOPIC_LABELS = {"All-Detect": "Any topic (automatic)"}


@st.cache_data(ttl=EXTRACTION_CACHE_TTL_SECONDS, max_entries=128, show_spinner=False)
def extract_article_cached(url: str) -> dict:
    """Successful extractions are cached per normalized URL. Failures raise
    ExtractionError, which Streamlit does not cache, so a retry fetches again."""
    return asdict(extract_article(url))


def fetch_related_coverage(query: str) -> tuple[list, str]:
    """Return (stories, status). status: ok | failed | unavailable | rate_limited."""
    try:
        return search_news(query, max_results=RELATED_RESULTS), "ok"
    except SearchError as exc:
        if exc.kind in ("unavailable", "rate_limited"):
            return [], exc.kind
        return [], "failed"


def build_search_query(article_title: str, text: str) -> str:
    return " ".join((article_title or text[:80]).split())


def within_session_limit() -> bool:
    """Per-session analysis limit. Checked after cheap input validation (so typos don't
    use it up) and before any fetch or AI call (so a blocked request costs neither)."""
    wait = session_allow(st.session_state, "analysis", settings.session_analyses_per_minute)
    if wait:
        st.warning(wait_message(wait, "analyses"))
    return not wait


def resolve_input(text_value: str, url_value: str):
    """Return (analysis_text, article_title, source_url), or None after showing a message.

    A filled-in link takes precedence over pasted text (the input panel says so).
    The link is only fetched here, i.e. when the user clicks Analyze.
    """
    url_value = (url_value or "").strip()
    if url_value:
        try:
            url = normalize_url(url_value)
            if not within_session_limit():
                return None
            with st.spinner("Reading the article from the link…"):
                article = extract_article_cached(url)
        except ExtractionError as exc:
            st.error(f"Couldn't read that link: {exc.user_message}")
            return None
        return article["text"], article["title"], article["final_url"]
    if (text_value or "").strip():
        if len(text_value) > MAX_PASTED_CHARS:
            st.error(f"The pasted text is too long ({len(text_value):,} characters). Please "
                     f"paste at most {MAX_PASTED_CHARS:,} characters.")
            return None
        if not within_session_limit():
            return None
        return text_value.strip(), "", None
    st.error("Nothing to analyze yet. Please paste some text or enter an article link.")
    return None


def link_host(value: str) -> str:
    """Host name typed in the link field, for the 'ready' line (not validated here)."""
    candidate = value.strip()
    if "://" not in candidate:
        candidate = "https://" + candidate
    try:
        return urlsplit(candidate).hostname or ""
    except ValueError:
        return ""


settings = get_settings()

# ------------------------------------------------------------------ input panel

ui.section_heading("Analyze a story", flush=True)
with st.container(border=True, key="nl-input"):
    tab_text, tab_link = st.tabs(["Paste text", "Article link"])
    with tab_text:
        pasted_text = st.text_area(
            "Article text, headline or claim",
            height=180,
            placeholder="Paste the article, a headline or a statement you want to check…",
            help="Plain text only. The first "
                 f"{settings.max_input_chars:,} characters are sent to the AI model.",
        )
        char_count = len(pasted_text or "")
        if char_count > MAX_PASTED_CHARS:
            st.caption(f"{char_count:,} / {MAX_PASTED_CHARS:,} characters, over the limit. "
                       "Please shorten the text.")
        else:
            st.caption(f"{char_count:,} / {MAX_PASTED_CHARS:,} characters")
    with tab_link:
        pasted_url = st.text_input(
            "Article URL",
            placeholder="https://www.example.com/news/story",
            help="Public web pages only. The page is downloaded once, when you click "
                 "Analyze.",
        )
        st.caption("If a link is entered, it is analyzed instead of any pasted text.")

    col_topic, col_action = st.columns([3, 2], vertical_alignment="bottom")
    with col_topic:
        selected_topic_category = st.selectbox(
            "Topic focus",
            CATEGORY_SCOPES,
            format_func=lambda scope: TOPIC_LABELS.get(scope, scope),
            help="Tells the AI which subject area to keep in mind.",
        )
    with col_action:
        analyze_clicked = st.button("Analyze credibility", type="primary",
                                    use_container_width=True, key="analyze")

    if (pasted_url or "").strip():
        where = link_host(pasted_url)
        message = f"Ready: the article at {where}" if where else "Ready: the link you entered"
        if (pasted_text or "").strip():
            message += " (the link is used instead of the pasted text)"
        ui.status_line(message + ".", ready=True)
    elif (pasted_text or "").strip():
        ui.status_line(f"Ready: pasted text, {len(pasted_text.strip()):,} characters.",
                       ready=True)
    else:
        ui.status_line("Paste text or enter an article link to begin.", ready=False)

if analyze_clicked:
    resolved = None
    if not settings.has_api_key:
        # Checked before any fetch so a missing key never costs a scrape.
        st.error("The AI service is not configured: GROQ_API_KEY is missing. Add it to "
                 "your .env file or Streamlit secrets.")
    else:
        resolved = resolve_input(pasted_text, pasted_url)

    if resolved:
        analysis_text, article_title, source_url = resolved
        metrics = None
        related, related_status = [], "not_searched"
        with st.spinner("Analyzing with the AI model… this can take a few seconds."):
            try:
                metrics = analyze_content(
                    analysis_text, selected_topic_category, settings=settings)
            except AnalysisError as exc:
                st.error(exc.user_message)
            except Exception:
                logger.exception("Unexpected error during analysis")
                st.error("Something went wrong while analyzing this content. Please try again.")

        if metrics:
            with st.spinner("Looking for related coverage…"):
                related, related_status = fetch_related_coverage(
                    build_search_query(article_title, analysis_text))

            compiled_packet = {
                "id": uuid.uuid4().hex,
                "timestamp": datetime.now().strftime("%H:%M · %d %b %Y"),
                "snippet": (article_title or analysis_text)[:90],
                "metrics": metrics,
                "related": related,
                "related_status": related_status,
                "source_url": source_url,
                "input_chars": len(analysis_text),
                "analyzed_chars": min(len(analysis_text), settings.max_input_chars),
            }
            st.session_state.active_result = compiled_packet
            append_history(st.session_state, compiled_packet)
            st.rerun()

# ------------------------------------------------------------------ results

res_packet = st.session_state.active_result
metrics = None
if res_packet:
    try:
        # Re-validated at render time so older or malformed packets can never crash the page.
        metrics = normalize_analysis(res_packet.get("metrics"))
    except (InvalidAnalysisError, AttributeError):
        st.session_state.active_result = None
        st.warning("The previous result could not be displayed. Please run the analysis again.")


def result_meta(packet: dict) -> str:
    """Escaped meta line: time, source link or 'pasted text'."""
    parts = []
    if packet.get("timestamp"):
        parts.append(ui.text(packet["timestamp"]))
    href = safe_url(packet.get("source_url"))
    if href:
        parts.append(f'<a href="{href}" target="_blank" rel="noopener noreferrer">'
                     f'{ui.host(packet.get("source_url"))}<span aria-hidden="true"> ↗</span>'
                     '<span class="nl-sr"> (opens in a new tab)</span></a>')
    elif packet.get("input_chars"):
        parts.append("Pasted text")
    return '<span class="nl-dot" aria-hidden="true">·</span>'.join(parts)


if metrics:
    ui.section_heading("Assessment", result_meta(res_packet))

    analyzed_chars = res_packet.get("analyzed_chars")
    input_chars = res_packet.get("input_chars")
    if isinstance(analyzed_chars, int) and isinstance(input_chars, int) and input_chars > analyzed_chars:
        st.caption(f"Only the first {analyzed_chars:,} of {input_chars:,} characters "
                   "were analyzed.")

    ui.verdict_panel(metrics)
    ui.stat_cards(metrics)
    ui.summary_panel(metrics["headline_status"])
    ui.findings_and_flags(metrics.get("key_findings", []), metrics.get("red_flags", []))

    if metrics["validation_notes"]:
        st.caption("Parts of the AI response were missing or malformed and were "
                   "replaced with safe defaults: "
                   + " ".join(safe_markdown(note) for note in metrics["validation_notes"]))

    related_stories = [s for s in (res_packet.get("related") or []) if isinstance(s, dict)]
    related_status = res_packet.get("related_status", "ok")
    ui.section_heading("Related coverage",
                      ui.text("From a web news search. Not reviewed by the AI."))
    if related_stories:
        ui.story_list(related_stories)
    elif related_status == "failed":
        st.info("Related coverage couldn't be loaded right now because the news search "
                "service didn't respond. The analysis above is unaffected.")
    elif related_status == "rate_limited":
        st.info("Related coverage was skipped because the app's news-search limit was "
                "reached. The analysis above is unaffected.")
    elif related_status == "unavailable":
        st.info("Related coverage isn't available because news search is not installed.")
    elif related_status == "not_searched":
        st.info("Related coverage was not searched for this item.")
    else:
        st.info("No related coverage was found for this story right now.")

    ui.note("About this assessment.", ui.ADVISORY)

    with st.expander("Copy this result as text"):
        st.code(ui.result_as_text(res_packet, metrics), language=None, wrap_lines=True)
