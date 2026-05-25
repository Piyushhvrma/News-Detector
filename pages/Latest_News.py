import streamlit as st
import json
import os
from datetime import datetime
from groq import Groq

try:
    from duckduckgo_search import DDGS
    DDG_AVAILABLE = True
except ImportError:
    DDG_AVAILABLE = False

st.set_page_config(page_title="Latest Streaming News", page_icon="📰",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
:root { --bg: #090d16; --card: #0f172a; --accent: #00f2fe; --text: #f8fafc; --muted: #64748b; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; background-color: var(--bg) !important; color: var(--text); }
.glass-panel { background: var(--card); border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; padding: 22px; margin-bottom: 15px; }
.stButton > button { background: var(--text) !important; color:var(--bg) !important; font-weight:600 !important; border:none !important; border-radius:8px !important; height:38px;}
.stButton > button:hover { background: var(--accent) !important; }
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []
if "active_result" not in st.session_state:
    st.session_state.active_result = None

GROQ_API_TOKEN = os.getenv("GROQ_API_KEY", "")

st.markdown('<h2 style="font-weight:700; color:var(--text); letter-spacing:-0.02em;">Latest Streaming News</h2>', unsafe_allow_html=True)
st.markdown('<p style="color:var(--muted); margin-bottom:25px;">Track live stream channels. Choose any statement or segment to pass directly to accuracy calculation cycles.</p>', unsafe_allow_html=True)

if not DDG_AVAILABLE:
    st.error("Dependency Error: Run 'pip install duckduckgo-search' to enable feeds.")
else:
    stream_topic = st.text_input(
        "🎯 Filter Stream Feed by Topic Keyword", value="IPL Cricket News")

    with st.spinner("Querying active streams..."):
        try:
            with DDGS() as ddgs:
                cards = [c for c in ddgs.news(stream_topic, max_results=6)]
        except:
            cards = []

    if cards:
        for idx, item in enumerate(cards):
            st.markdown(f"""
            <div class="glass-panel">
                <span style="background:rgba(0,242,254,0.08); color:#00f2fe; padding:4px 10px; border-radius:6px; font-size:0.75rem; font-weight:600;">{item.get('source', 'Feed Wire')}</span>
                <h4 style="margin:10px 0 6px; font-weight:600;">{item.get('title', '')}</h4>
                <p style="font-size:0.92rem; color:#cbd5e1; margin-bottom:15px;">{item.get('body', '')}</p>
            </div>
            """, unsafe_allow_html=True)

            if st.button("Intercept & Verify Context Parameters", key=f"stream_{idx}"):
                if not GROQ_API_TOKEN:
                    st.error(
                        "Secret API token configuration missing inside environment variables.")
                else:
                    try:
                        client = Groq(api_key=GROQ_API_TOKEN)
                        prompt = """Analyze the content and return a raw JSON structure object string. Do not use markdown wraps.
                        {
                          "category": "Detected Topic",
                          "authenticity_score": 60,
                          "bias_score": 40,
                          "verdict": "Questionable",
                          "headline_status": "Provide a detailed statement explaining why this heading is accurate or wrong.",
                          "key_findings": ["Insight factor"],
                          "red_flags": []
                        }"""

                        completion = client.chat.completions.create(
                            model="llama-3.3-70b-versatile",
                            response_format={"type": "json_object"},
                            messages=[
                                {"role": "system", "content": prompt},
                                {"role": "user",
                                    "content": f"Title: {item.get('title', '')}\nBody: {item.get('body', '')}"}
                            ],
                            temperature=0.1
                        )

                        parsed = json.loads(
                            completion.choices[0].message.content)
                        record = {
                            "timestamp": datetime.now().strftime("%H:%M · %d %b %Y"),
                            "snippet": item.get('title', '')[:80],
                            "metrics": parsed,
                            "related": []
                        }
                        st.session_state.history.append(record)
                        st.session_state.active_result = record
                        st.success(
                            "Verification packet initialized! View the breakdown metrics in the primary workspace tab.")
                    except Exception as e:
                        st.error(f"Execution Error: {e}")
