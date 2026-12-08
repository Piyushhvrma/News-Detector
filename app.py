import logging
import uuid
from dataclasses import asdict
from datetime import datetime

import streamlit as st

from core.config import EXTRACTION_CACHE_TTL_SECONDS, MAX_PASTED_CHARS, get_settings
from core.extraction import ExtractionError, extract_article, normalize_url
from core.llm import AnalysisError, analyze_content
from core.ratelimit import session_allow, wait_message
from core.render import esc, hide_error_details, safe_markdown, safe_url
from core.search import SearchError, search_news
from core.session import append_history
from core.validation import InvalidAnalysisError, normalize_analysis

logger = logging.getLogger("news_detector.app")
hide_error_details()

st.set_page_config(
    page_title="Detect Fake News Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Minimalist Ultra-Modern Dark Theme CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

:root {
    --bg: #090d16;
    --surface: #0f172a;
    --border: rgba(255, 255, 255, 0.08);
    --accent: #00f2fe;
    --text: #f8fafc;
    --muted: #64748b;
    --green: #10b981;
    --yellow: #f59e0b;
    --red: #ef4444;
}

html, body, [class*="css"] { 
    font-family: 'Inter', sans-serif; 
    background-color: var(--bg) !important; 
    color: var(--text); 
}

.stApp { background: var(--bg); }
#MainMenu, footer, header { visibility: hidden; }

/* Clean Typography Header */
.header-container { text-align: center; padding: 2.5rem 0 1.5rem 0; }
.main-title { font-size: 2.8rem; font-weight: 700; color: var(--text); letter-spacing: -0.03em; margin: 0; }
.sub-title { color: var(--muted); font-size: 1rem; margin-top: 0.4rem; }

/* Modern Input Workspace Cards */
.input-card { 
    background: #0f172a;
    border: 1px solid var(--border); 
    border-radius: 12px; 
    padding: 20px; 
    margin-bottom: 20px;
}
.input-header { font-size: 1.1rem; font-weight: 600; color: var(--text); margin-bottom: 12px; display: flex; align-items: center; gap: 8px; }

/* Metrics Panel Layout */
.metric-card { background: #0f172a; border: 1px solid var(--border); border-radius: 12px; padding: 20px; text-align: center; }
.metric-value { font-size: 2.6rem; font-weight: 700; line-height: 1; margin-bottom: 4px; }

.verdict-banner { border-radius: 12px; padding: 20px; margin-bottom: 25px; border-left: 4px solid; font-size: 1.05rem; background: #0f172a; }
.v-Credible { border-color: var(--green); color: #a7f3d0; }
.v-Questionable { border-color: var(--yellow); color: #fde68a; }
.v-Fake { border-color: var(--red); color: #fca5a5; }

/* Sleek Minimalist Action Button */
.stButton > button { 
    width: 100%; height: 48px; 
    background: var(--text) !important; 
    color: var(--bg) !important; 
    border: none !important; 
    border-radius: 8px !important; 
    font-weight: 600 !important; 
    font-size: 1rem !important;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    background: var(--accent) !important;
    box-shadow: 0 0 20px rgba(0, 242, 254, 0.3);
}
</style>
""", unsafe_allow_html=True)

# Shared Multi-Page Session Cache Memory
if "history" not in st.session_state:
    st.session_state.history = []
if "active_result" not in st.session_state:
    st.session_state.active_result = None

st.markdown('<div class="header-container"><div class="main-title">Detect Fake News Engine</div><div class="sub-title">Real-time credibility verification and automated source mapping</div></div>', unsafe_allow_html=True)

# Grid Layout Split
col_left, col_right = st.columns(2)

with col_left:
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.markdown('<div class="input-header">📄 Paste Text Context</div>',
                unsafe_allow_html=True)
    pasted_text = st.text_area("Plain Text Context", height=140,
                               placeholder="Paste article content, headlines, or statements to analyze...", label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.markdown('<div class="input-header">🔗 Scan Web Link</div>',
                unsafe_allow_html=True)
    pasted_url = st.text_input(
        "Direct Web URL Source", placeholder="Enter a news URL link to automatically extract text...", label_visibility="collapsed")
    st.markdown('<p style="color:var(--muted); font-size:0.85rem; margin-top:38px;">Leave blank to default to the plain text box container input value.</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

selected_topic_category = st.selectbox("📂 Filter by Category Scope", [
                                       "All-Detect", "Sports", "Politics", "Technology", "Science", "Business & Economy", "World News"])


RELATED_RESULTS = 3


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

    A filled-in link takes precedence over pasted text (as the hint text says).
    The link is only fetched here, i.e. when the user clicks Analyze.
    """
    url_value = (url_value or "").strip()
    if url_value:
        try:
            url = normalize_url(url_value)
            if not within_session_limit():
                return None
            with st.spinner("Reading the article from the link..."):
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
    st.error("Input Error: Please paste text context or enter an online link to parse.")
    return None


settings = get_settings()

st.markdown("<br>", unsafe_allow_html=True)
if st.button("Analyze Content Credibility"):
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
        with st.spinner("Evaluating data metrics against current open global indexes..."):
            try:
                metrics = analyze_content(
                    analysis_text, selected_topic_category, settings=settings)
            except AnalysisError as exc:
                st.error(exc.user_message)
            except Exception:
                logger.exception("Unexpected error during analysis")
                st.error("Something went wrong while analyzing this content. Please try again.")

            if metrics:
                related, related_status = fetch_related_coverage(
                    build_search_query(article_title, analysis_text))

        if metrics:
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

# Render Metric Analytics Breakdowns
res_packet = st.session_state.active_result
metrics = None
if res_packet:
    try:
        # Re-validated at render time so older or malformed packets can never crash the page.
        metrics = normalize_analysis(res_packet.get("metrics"))
    except (InvalidAnalysisError, AttributeError):
        st.session_state.active_result = None
        st.warning("The previous result could not be displayed. Please run the analysis again.")


def score_markup(value, color):
    if value is None:
        return '<div class="metric-value" style="color:var(--muted);">N/A</div>'
    return f'<div class="metric-value" style="color:{color};">{value}</div>'


if metrics:
    verdict_level = metrics["verdict"]

    st.markdown(f"""
    <div class="verdict-banner v-{verdict_level}">
        <h3 style="margin:0; font-weight:600;">System Assessment Status: {esc(verdict_level)}</h3>
        <p style="margin:10px 0 0; line-height:1.6; font-size:1.05rem;"><b>Headline Context Analysis:</b> {esc(metrics['headline_status'] or 'No explanation was provided.')}</p>
    </div>
    """, unsafe_allow_html=True)

    if metrics["validation_notes"]:
        st.caption("⚠️ Parts of the AI response were missing or malformed and were "
                   "replaced with safe defaults: "
                   + " ".join(safe_markdown(note) for note in metrics["validation_notes"]))
    analyzed_chars = res_packet.get("analyzed_chars")
    input_chars = res_packet.get("input_chars")
    if isinstance(analyzed_chars, int) and isinstance(input_chars, int) and input_chars > analyzed_chars:
        st.caption(f"Only the first {analyzed_chars:,} of {input_chars:,} characters "
                   "were analyzed.")

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        score = metrics["authenticity_score"]
        c = "var(--green)" if (score or 0) > 70 else (
            "var(--yellow)" if (score or 0) > 40 else "var(--red)")
        st.markdown(
            f'<div class="metric-card">{score_markup(score, c)}<small style="color:var(--muted); font-weight:500;">AUTHENTICITY INDEX</small></div>', unsafe_allow_html=True)
    with col_m2:
        bias = metrics["bias_score"]
        c = "var(--green)" if (bias or 0) < 30 else (
            "var(--yellow)" if (bias or 0) < 60 else "var(--red)")
        st.markdown(
            f'<div class="metric-card">{score_markup(bias, c)}<small style="color:var(--muted); font-weight:500;">BIAS SCORE VARIATION</small></div>', unsafe_allow_html=True)
    with col_m3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value" style="color:var(--accent); font-size:1.5rem; padding-top:6px;">{esc(metrics["category"])}</div><small style="color:var(--muted); font-weight:500;">TOPIC CATEGORY</small></div>', unsafe_allow_html=True)

    col_out_l, col_out_r = st.columns(2)
    with col_out_l:
        st.markdown(
            '<div class="input-card" style="margin-top:20px;"><h4>📋 Structural Fact-Check Details</h4>', unsafe_allow_html=True)
        for insight in metrics.get("key_findings", []):
            st.write(f"• {safe_markdown(insight)}")
        st.markdown('</div>', unsafe_allow_html=True)
    with col_out_r:
        st.markdown(
            '<div class="input-card" style="margin-top:20px;"><h4>🚩 Critical Flaws & Red Flags</h4>', unsafe_allow_html=True)
        flags = metrics.get("red_flags", [])
        if flags:
            for flag in flags:
                st.write(f"🔴 {safe_markdown(flag)}")
        else:
            st.write(
                "🟢 No deceptive reporting patterns or contextual fallacies detected.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="input-card"><h3>🌐 Live Web References & Source Reports</h3>',
                unsafe_allow_html=True)
    related_stories = [s for s in (res_packet.get("related") or []) if isinstance(s, dict)]
    related_status = res_packet.get("related_status", "ok")
    if related_stories:
        for story in related_stories:
            href = safe_url(story.get("url"))
            title_html = esc(story.get("title") or story.get("url") or "Untitled story")
            link_style = "color:var(--accent); font-weight:600; text-decoration:none; font-size:1rem;"
            headline = (f'<a href="{href}" target="_blank" rel="noopener noreferrer" style="{link_style}">{title_html}</a>'
                        if href else f'<span style="{link_style}">{title_html}</span>')
            st.markdown(f"""
            <div style="padding:15px; background:rgba(255,255,255,0.01); border-radius:8px; margin-bottom:12px; border-left:3px solid var(--accent);">
                {headline}<br>
                <small style="color:var(--muted);">{esc(story.get('source'))}</small>
                <p style="margin:6px 0 0; font-size:0.9rem; color:#cbd5e1;">{esc(story.get('body'))}</p>
            </div>
            """, unsafe_allow_html=True)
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
        st.info(
            "No mainstream open web cross-references found for this statement right now.")
    st.markdown('</div>', unsafe_allow_html=True)
