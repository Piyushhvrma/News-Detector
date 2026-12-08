import streamlit as st

from core import ui
from core.render import hide_error_details
from core.session import MAX_HISTORY_ENTRIES
from core.validation import InvalidAnalysisError, normalize_analysis

st.set_page_config(page_title=f"History · {ui.APP_NAME}", page_icon=ui.PAGE_ICON,
                   layout="wide", initial_sidebar_state="collapsed")
hide_error_details()

ui.page_setup(ui.HISTORY_PAGE)
ui.hero(
    "History",
    "Your analyses in this session",
    "Results stay in this browser tab only. They are not stored on a server and are "
    f"cleared when you reload or close the page. The latest {MAX_HISTORY_ENTRIES} "
    "are kept.",
)


def restore(item: dict) -> None:
    st.session_state.active_result = item
    if not ui.switch_page(ui.ANALYZE_PAGE):
        st.success("Restored. Open the Analyze page to see this result.")


def entry_markup(item: dict, metrics) -> str:
    verdict = metrics["verdict"] if metrics else "Unreadable entry"
    parts = [ui.badge(verdict)]
    if metrics:
        score = ui.score_value(metrics.get("authenticity_score"))
        if score is not None:
            parts.append(f'<span class="nl-meta">Authenticity {score}/100</span>')
    if item.get("timestamp"):
        parts.append(f'<span class="nl-meta">{ui.text(item.get("timestamp"))}</span>')
    source = ui.host(item.get("source_url"))
    parts.append(f'<span class="nl-chip">{source or "Pasted text"}</span>')
    snippet = ui.text(item.get("snippet") or "Untitled analysis", max_len=140)
    return (f'<div class="nl-entry"><p class="nl-row">{"".join(parts)}</p>'
            f'<p class="nl-snippet">{snippet}</p></div>')


history = st.session_state.get("history") or []
if not history:
    ui.empty_state("No analyses yet",
                   "Results you analyze in this session will appear here, newest first.")
    col_a, col_b = st.columns(2)
    with col_a:
        ui.page_link(ui.ANALYZE_PAGE, "Analyze a story →")
    with col_b:
        ui.page_link(ui.LATEST_PAGE, "Browse latest news →")
else:
    count = len(history)
    ui.section_heading(
        "Archive",
        ui.text(f"{count} {'analysis' if count == 1 else 'analyses'} · newest first"),
        flush=True)
    for idx, item in enumerate(reversed(history)):
        actual_id = len(history) - 1 - idx
        if not isinstance(item, dict):
            continue
        try:
            metrics = normalize_analysis(item.get("metrics"))
        except InvalidAnalysisError:
            metrics = None

        with st.container(border=True, key=f"nl-entry-{actual_id}"):
            ui.html(entry_markup(item, metrics))
            if metrics is None:
                st.caption("This entry could not be read, so it can't be restored.")
                continue
            restore_key = f"restore_{item.get('id') or actual_id}"
            if st.button("Open in analyzer", key=restore_key):
                restore(item)
