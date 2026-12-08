import streamlit as st

from core.render import esc, hide_error_details
from core.validation import InvalidAnalysisError, normalize_analysis

st.set_page_config(page_title="TruthLens · Logs", page_icon="🕒",
                   layout="wide", initial_sidebar_state="collapsed")
hide_error_details()

st.markdown("""
<style>
:root { --bg: #030712; --card: #111827; --accent: #00f2fe; --text: #f3f4f6; --muted: #9ca3af; }
html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; background-color: var(--bg) !important; color: var(--text); }
.nav-bar { display: flex; justify-content: center; gap: 20px; margin-bottom: 30px; padding: 10px; background: #0b0f19; border-radius: 12px; border: 1px solid rgba(255,255,255,0.05); }
.nav-item { padding: 8px 20px; border-radius: 8px; color: var(--muted); text-decoration: none; font-weight: 600; font-size: 0.95rem; }
.nav-active { background: linear-gradient(90deg, #4facfe, #00f2fe); color: #030712 !important; }
.log-card { background: #111827; border: 1px solid rgba(255,255,255,0.04); border-radius: 12px; padding: 16px; margin-bottom: 12px; }
.stButton > button { background: rgba(0,242,254,0.1) !important; color:#00f2fe !important; border:1px solid rgba(0,242,254,0.3) !important; border-radius:8px !important; height:36px;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="nav-bar">
    <span class="nav-item">🔍 Core Verification Gate</span>
    <span class="nav-item nav-active">🕒 Historical Evaluation Index Logs</span>
</div>
""", unsafe_allow_html=True)

st.markdown('<h2 style="font-family:\'Syne\'; margin-bottom:20px;">Session History Logs</h2>',
            unsafe_allow_html=True)

history = st.session_state.get("history") or []
if not history:
    st.info("No query evaluation metrics recorded in the data cache stream yet during this dashboard session.")
else:
    for idx, item in enumerate(reversed(history)):
        actual_id = len(history) - 1 - idx
        if not isinstance(item, dict):
            continue
        try:
            metrics = normalize_analysis(item.get("metrics"))
        except InvalidAnalysisError:
            metrics = None

        verdict = metrics["verdict"] if metrics else "Unreadable entry"
        st.markdown(f"""
        <div class="log-card">
            <div style="display:flex; justify-content:space-between; width:100%;">
                <span style="color:#9ca3af; font-size:0.82rem;">🕒 Timestamp Log: {esc(item.get('timestamp', ''))}</span>
                <span style="font-weight:700; color:var(--accent);">{esc(verdict)}</span>
            </div>
            <h5 style="margin:10px 0 5px; font-family:'Syne';">Query Fragment Snippet: "{esc(item.get('snippet', ''))}..."</h5>
        </div>
        """, unsafe_allow_html=True)
        if metrics is None:
            continue
        restore_key = f"restore_{item.get('id') or actual_id}"
        if st.button("🔄 Restore Analysis Cache into Viewport Workspace", key=restore_key):
            st.session_state.active_result = item
            st.success(
                "Target entry metrics loaded! Go back to the 'Core Verification Gate' to check information metrics.")
