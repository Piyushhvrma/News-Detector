import streamlit as st
import os
import json
import re
from datetime import datetime
from dotenv import load_dotenv

# Official Native SDK Import
from groq import Groq

try:
    from newspaper import Article
    NEWSPAPER_AVAILABLE = True
except ImportError:
    NEWSPAPER_AVAILABLE = False

try:
    from duckduckgo_search import DDGS
    DDG_AVAILABLE = True
except ImportError:
    DDG_AVAILABLE = False

load_dotenv()
GROQ_API_TOKEN = os.getenv("GROQ_API_KEY", "")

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


def run_groq_sdk_inference(text_content, category_scope):
    if not GROQ_API_TOKEN:
        raise ValueError(
            "The GROQ_API_KEY environment variable is missing from your secure .env configuration file.")

    client = Groq(api_key=GROQ_API_TOKEN)

    prompt = f"""Analyze the provided news content under the category context: '{category_scope}'.
    Return a structural JSON string containing these parameters exactly. Do not wrap output inside markdown blocks.

    JSON Format Schema:
    {{
      "category": "Topic Category Name",
      "authenticity_score": 80,
      "bias_score": 20,
      "verdict": "Credible" or "Questionable" or "Fake",
      "headline_status": "Provide an in-depth breakdown explaining why this headline claim is wrong, accurate, or deceptive.",
      "key_findings": ["Analytical insight item 1", "Analytical insight item 2"],
      "red_flags": ["Anomaly flag 1"]
    }}"""

    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": text_content[:5000]}
        ],
        temperature=0.1
    )
    return completion.choices[0].message.content


def fetch_live_duck_cross_references(search_query):
    if not DDG_AVAILABLE:
        return []
    try:
        with DDGS() as ddgs:
            return [story for story in ddgs.news(search_query, max_results=3)]
    except:
        return []


# Router Node Handler Logic
target_evaluation_text = ""
if pasted_url and pasted_url.strip().startswith("http"):
    with st.spinner("Scraping webpage text structures..."):
        if NEWSPAPER_AVAILABLE:
            try:
                article = Article(pasted_url.strip())
                article.download()
                article.parse()
                if len(article.text) > 30:
                    target_evaluation_text = article.text
            except:
                pass
        if not target_evaluation_text:
            try:
                import requests
                r = requests.get(pasted_url.strip(), timeout=8, headers={
                                 "User-Agent": "Mozilla/5.0"})
                text_block = re.sub(r"<[^>]+>", " ", r.text)
                target_evaluation_text = re.sub(
                    r"\s+", " ", text_block).strip()[:4000]
            except:
                pass
else:
    target_evaluation_text = pasted_text

st.markdown("<br>", unsafe_allow_html=True)
if st.button("Analyze Content Credibility"):
    if not target_evaluation_text.strip():
        st.error(
            "Input Error: Please paste text context or enter an online link to parse.")
    else:
        with st.spinner("Evaluating data metrics against current open global indexes..."):
            try:
                raw_json_output = run_groq_sdk_inference(
                    target_evaluation_text, selected_topic_category)
                parsed_metrics = json.loads(raw_json_output)

                slug_query = target_evaluation_text[:80].replace("\n", " ")
                live_news_references = fetch_live_duck_cross_references(
                    slug_query)

                compiled_packet = {
                    "timestamp": datetime.now().strftime("%H:%M · %d %b %Y"),
                    "snippet": target_evaluation_text[:90],
                    "metrics": parsed_metrics,
                    "related": live_news_references
                }
                st.session_state.active_result = compiled_packet
                st.session_state.history.append(compiled_packet)
                st.rerun()
            except Exception as system_fault:
                st.error(f"System Exception Encountered: {system_fault}")

# Render Metric Analytics Breakdowns
res_packet = st.session_state.active_result
if res_packet:
    metrics = res_packet["metrics"]
    verdict_level = metrics.get("verdict", "Questionable")

    st.markdown(f"""
    <div class="verdict-banner v-{verdict_level}">
        <h3 style="margin:0; font-weight:600;">System Assessment Status: {verdict_level}</h3>
        <p style="margin:10px 0 0; line-height:1.6; font-size:1.05rem;"><b>Headline Context Analysis:</b> {metrics.get('headline_status', 'N/A')}</p>
    </div>
    """, unsafe_allow_html=True)

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        score = metrics.get("authenticity_score", 0)
        c = "var(--green)" if score > 70 else ("var(--yellow)" if score >
                                               40 else "var(--red)")
        st.markdown(
            f'<div class="metric-card"><div class="metric-value" style="color:{c};">{score}</div><small style="color:var(--muted); font-weight:500;">AUTHENTICITY INDEX</small></div>', unsafe_allow_html=True)
    with col_m2:
        bias = metrics.get("bias_score", 0)
        c = "var(--green)" if bias < 30 else ("var(--yellow)" if bias <
                                              60 else "var(--red)")
        st.markdown(
            f'<div class="metric-card"><div class="metric-value" style="color:{c};">{bias}</div><small style="color:var(--muted); font-weight:500;">BIAS SCORE VARIATION</small></div>', unsafe_allow_html=True)
    with col_m3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value" style="color:var(--accent); font-size:1.5rem; padding-top:6px;">{metrics.get("category", "General")}</div><small style="color:var(--muted); font-weight:500;">TOPIC CATEGORY</small></div>', unsafe_allow_html=True)

    col_out_l, col_out_r = st.columns(2)
    with col_out_l:
        st.markdown(
            '<div class="input-card" style="margin-top:20px;"><h4>📋 Structural Fact-Check Details</h4>', unsafe_allow_html=True)
        for insight in metrics.get("key_findings", []):
            st.write(f"• {insight}")
        st.markdown('</div>', unsafe_allow_html=True)
    with col_out_r:
        st.markdown(
            '<div class="input-card" style="margin-top:20px;"><h4>🚩 Critical Flaws & Red Flags</h4>', unsafe_allow_html=True)
        flags = metrics.get("red_flags", [])
        if flags:
            for flag in flags:
                st.write(f"🔴 {flag}")
        else:
            st.write(
                "🟢 No deceptive reporting patterns or contextual fallacies detected.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="input-card"><h3>🌐 Live Web References & Source Reports</h3>',
                unsafe_allow_html=True)
    if res_packet.get("related"):
        for story in res_packet["related"]:
            st.markdown(f"""
            <div style="padding:15px; background:rgba(255,255,255,0.01); border-radius:8px; margin-bottom:12px; border-left:3px solid var(--accent);">
                <a href="{story.get('url', '#')}" target="_blank" style="color:var(--accent); font-weight:600; text-decoration:none; font-size:1rem;">{story.get('title', '')}</a><br>
                <small style="color:var(--muted);">{story.get('source', '')}</small>
                <p style="margin:6px 0 0; font-size:0.9rem; color:#cbd5e1;">{story.get('body', '')}</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info(
            "No mainstream open web cross-references found for this statement right now.")
    st.markdown('</div>', unsafe_allow_html=True)
