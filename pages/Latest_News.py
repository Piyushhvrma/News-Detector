import uuid
from datetime import datetime

import streamlit as st

from core import ui
from core.config import get_settings
from core.llm import AnalysisError, analyze_content
from core.ratelimit import session_allow, wait_message
from core.render import hide_error_details, safe_markdown
from core.search import DDG_AVAILABLE, MAX_QUERY_CHARS, SearchError, search_news
from core.session import append_history

st.set_page_config(page_title=f"Latest news · {ui.APP_NAME}", page_icon=ui.PAGE_ICON,
                   layout="wide", initial_sidebar_state="collapsed")
hide_error_details()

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
        "verifications": {},  # article id -> {"ok": bool, "message": str, ...}
    }
feed = st.session_state.latest_news

settings = get_settings()

ui.page_setup(ui.LATEST_PAGE)
ui.hero(
    "Latest news",
    "Search recent headlines",
    "Find recent stories on any topic and send one to the AI for a credibility check. "
    "Stories come from a web news search; they are not verified until you check them.",
)


def run_search(query: str) -> None:
    query = " ".join((query or "").split())
    with st.spinner("Searching recent news…"):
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
    with st.spinner("Analyzing this story…"):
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
        "message": "Analysis ready. Open it on the Analyze page for the full breakdown.",
        "verdict": metrics["verdict"],
        "score": metrics["authenticity_score"],
    }


def render_story(item: dict) -> None:
    with st.container(border=True, key=f"nl-story-{item['id']}"):
        ui.html(ui.story_markup(item))
        # Keyed by the article's URL-based id, and resolved against the stored results,
        # so a click always verifies exactly this story.
        if st.button("Verify this story", key=f"verify_{item['id']}",
                     use_container_width=True):
            verify_story(item)

        outcome = feed["verifications"].get(item["id"])
        if outcome and outcome["ok"]:
            score = ui.score_value(outcome.get("score"))
            score_html = (f'<span class="nl-meta">Authenticity {score}/100</span>'
                          if score is not None else "")
            ui.html(f'<p class="nl-row">{ui.badge(outcome.get("verdict", ""))}'
                    f'{score_html}</p>')
            st.success(outcome["message"])
            ui.page_link(ui.ANALYZE_PAGE, "Open the full analysis →")
        elif outcome:
            st.error(outcome["message"])


if not DDG_AVAILABLE:
    st.error("News search is not available: the 'ddgs' package is not installed. "
             "Run 'pip install ddgs' to enable this page.")
else:
    with st.form("latest_news_search", border=False):
        col_query, col_submit = st.columns([4, 1], vertical_alignment="bottom")
        with col_query:
            stream_topic = st.text_input(
                "Topic", value=feed["query"],
                placeholder="e.g. elections, climate policy, IPL",
                help=f"Up to {MAX_QUERY_CHARS} characters. Searches run only when you "
                     "press Search.")
        with col_submit:
            search_requested = st.form_submit_button("Search", type="primary",
                                                     use_container_width=True)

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

    if feed["results"]:
        count = len(feed["results"])
        ui.section_heading(
            "Stories",
            ui.text(f"{count} {'story' if count == 1 else 'stories'} for “{feed['query']}”"))
        for start in range(0, count, 2):
            columns = st.columns(2, gap="medium")
            for column, item in zip(columns, feed["results"][start:start + 2]):
                with column:
                    render_story(item)
