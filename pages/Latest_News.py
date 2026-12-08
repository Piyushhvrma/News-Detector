import uuid
from datetime import datetime

import streamlit as st

from core.config import get_settings
from core.llm import AnalysisError, analyze_content
from core.ratelimit import session_allow, wait_message
from core.render import esc, hide_error_details, safe_markdown, safe_url
from core.search import DDG_AVAILABLE, MAX_QUERY_CHARS, SearchError, search_news
from core.session import append_history

st.set_page_config(page_title="Latest Streaming News", page_icon="📰",
                   layout="wide", initial_sidebar_state="expanded")
hide_error_details()

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
:root { --bg: #090d16; --card: #0f172a; --accent: #00f2fe; --text: #f8fafc; --muted: #64748b; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; background-color: var(--bg) !important; color: var(--text); }
.glass-panel { background: var(--card); border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; padding: 22px; margin-bottom: 15px; }
.stButton > button, .stFormSubmitButton > button { background: var(--text) !important; color:var(--bg) !important; font-weight:600 !important; border:none !important; border-radius:8px !important; height:38px;}
.stButton > button:hover, .stFormSubmitButton > button:hover { background: var(--accent) !important; }
</style>
""", unsafe_allow_html=True)

DEFAULT_TOPIC = "IPL Cricket News"
MAX_STORIES = 6

if "history" not in st.session_state:
    st.session_state.history = []
if "active_result" not in st.session_state:
    st.session_state.active_result = None
if "latest_news" not in st.session_state:
    # Search results live here so reruns (e.g. clicking Verify) never search again.
    st.session_state.latest_news = {
        "query": DEFAULT_TOPIC,
        "results": [],
        "error": None,
        "searched": False,
        "verifications": {},  # article id -> {"ok": bool, "message": str}
    }
feed = st.session_state.latest_news

settings = get_settings()

st.markdown('<h2 style="font-weight:700; color:var(--text); letter-spacing:-0.02em;">Latest Streaming News</h2>', unsafe_allow_html=True)
st.markdown('<p style="color:var(--muted); margin-bottom:25px;">Track live stream channels. Choose any statement or segment to pass directly to accuracy calculation cycles.</p>', unsafe_allow_html=True)


def run_search(query: str) -> None:
    query = " ".join((query or "").split())
    with st.spinner("Querying active streams..."):
        try:
            results = search_news(query, max_results=MAX_STORIES)
            error = None
        except SearchError as exc:
            results, error = [], exc.user_message
    feed.update(query=query, results=results, error=error, searched=True, verifications={})


def verify_story(item: dict) -> None:
    if not settings.has_api_key:
        feed["verifications"][item["id"]] = {
            "ok": False,
            "message": "The AI service is not configured: GROQ_API_KEY is missing. Add it "
                       "to your .env file or Streamlit secrets.",
        }
        return
    wait = session_allow(st.session_state, "analysis", settings.session_analyses_per_minute)
    if wait:
        feed["verifications"][item["id"]] = {"ok": False,
                                             "message": wait_message(wait, "analyses")}
        return
    with st.spinner("Analyzing this story..."):
        try:
            metrics = analyze_content(
                f"Title: {item.get('title', '')}\nBody: {item.get('body', '')}",
                settings=settings,
            )
        except AnalysisError as exc:
            feed["verifications"][item["id"]] = {"ok": False, "message": exc.user_message}
            return
        except Exception:
            feed["verifications"][item["id"]] = {
                "ok": False,
                "message": "Something went wrong while analyzing this story. Please try again.",
            }
            return
    record = {
        "id": uuid.uuid4().hex,
        "article_id": item["id"],
        "timestamp": datetime.now().strftime("%H:%M · %d %b %Y"),
        "snippet": item.get("title", "")[:80],
        "metrics": metrics,
        "related": [],
        "related_status": "not_searched",
        "source_url": item.get("url") or None,
    }
    append_history(st.session_state, record)
    st.session_state.active_result = record
    feed["verifications"][item["id"]] = {
        "ok": True,
        "message": "Verification packet initialized! View the breakdown metrics in the "
                   "primary workspace tab.",
    }


if not DDG_AVAILABLE:
    st.error("Dependency Error: Run 'pip install ddgs' to enable feeds.")
else:
    with st.form("latest_news_search"):
        stream_topic = st.text_input(
            "🎯 Filter Stream Feed by Topic Keyword", value=feed["query"])
        search_requested = st.form_submit_button("Search News")

    if search_requested:
        if not stream_topic.strip():
            st.warning("Please enter a topic to search for.")
        elif len(stream_topic.strip()) > MAX_QUERY_CHARS:
            st.warning(f"Please use a shorter topic (at most {MAX_QUERY_CHARS} characters).")
        else:
            wait = session_allow(st.session_state, "search",
                                 settings.session_searches_per_minute)
            if wait:
                st.warning(wait_message(wait, "news searches"))
            else:
                run_search(stream_topic)
    elif not feed["searched"]:
        # One initial search per session keeps the feed populated on first visit,
        # as before; after that the page only searches when asked.
        run_search(feed["query"])

    if feed["error"]:
        st.error(feed["error"])
    elif feed["searched"] and not feed["results"]:
        st.info(f"No news stories found for “{safe_markdown(feed['query'])}”. "
                "Try a broader topic.")

    for item in feed["results"]:
        href = safe_url(item.get("url"))
        link = (f'<p style="margin:0;"><a href="{href}" target="_blank" rel="noopener noreferrer" '
                f'style="color:var(--accent); font-size:0.85rem;">Read the original story ↗</a></p>'
                if href else "")
        st.markdown(f"""
        <div class="glass-panel">
            <span style="background:rgba(0,242,254,0.08); color:#00f2fe; padding:4px 10px; border-radius:6px; font-size:0.75rem; font-weight:600;">{esc(item.get('source') or 'Feed Wire')}</span>
            <h4 style="margin:10px 0 6px; font-weight:600;">{esc(item.get('title'))}</h4>
            <p style="font-size:0.92rem; color:#cbd5e1; margin-bottom:15px;">{esc(item.get('body'))}</p>
            {link}
        </div>
        """, unsafe_allow_html=True)

        # Keyed by the article's URL-based id, and resolved against the stored results,
        # so a click always verifies exactly this story.
        if st.button("Intercept & Verify Context Parameters", key=f"verify_{item['id']}"):
            verify_story(item)

        outcome = feed["verifications"].get(item["id"])
        if outcome:
            (st.success if outcome["ok"] else st.error)(outcome["message"])
