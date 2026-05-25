import streamlit as st
import requests
import json
import os
import re
import time
from dotenv import load_dotenv
from newspaper import Article

# =========================================================
# LOAD ENV VARIABLES
# =========================================================

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="AI News Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at top left, rgba(56,189,248,0.15), transparent 30%),
        radial-gradient(circle at top right, rgba(139,92,246,0.15), transparent 30%),
        linear-gradient(135deg, #020617, #0f172a, #111827);
    color: white;
}

/* Hide Streamlit */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    visibility: hidden;
}

/* Main Layout */

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Title */

.main-title {
    font-size: 4rem;
    font-weight: 900;
    line-height: 1;
    background: linear-gradient(to right, #38bdf8, #8b5cf6, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
}

.subtitle {
    color: #cbd5e1;
    font-size: 1.15rem;
    margin-bottom: 35px;
}

/* Glass Card */

.glass-card {
    background: rgba(255,255,255,0.07);
    backdrop-filter: blur(18px);
    border-radius: 28px;
    border: 1px solid rgba(255,255,255,0.08);
    padding: 28px;
    margin-bottom: 25px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.35);
}

/* Metric Card */

.metric-card {
    background: rgba(255,255,255,0.07);
    backdrop-filter: blur(14px);
    border-radius: 24px;
    padding: 28px;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.06);
    transition: 0.3s ease;
}

.metric-card:hover {
    transform: translateY(-4px);
    border: 1px solid rgba(56,189,248,0.3);
}

.metric-title {
    color: #cbd5e1;
    font-size: 1rem;
    margin-bottom: 12px;
}

.metric-value {
    font-size: 3rem;
    font-weight: 800;
    color: #38bdf8;
}

/* Verdict */

.verdict-card {
    background: linear-gradient(
        135deg,
        rgba(56,189,248,0.18),
        rgba(139,92,246,0.18)
    );
    border-radius: 26px;
    padding: 30px;
    margin-bottom: 25px;
    border: 1px solid rgba(255,255,255,0.08);
}

/* Button */

.stButton button {
    width: 100%;
    height: 64px;
    border-radius: 18px;
    border: none;
    background: linear-gradient(135deg, #0ea5e9, #8b5cf6);
    color: white;
    font-size: 1.1rem;
    font-weight: 700;
    transition: all 0.3s ease;
}

.stButton button:hover {
    transform: scale(1.01);
    box-shadow: 0 10px 35px rgba(139,92,246,0.4);
}

/* Text Area */

textarea {
    background: rgba(15,23,42,0.8) !important;
    color: white !important;
    border-radius: 18px !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
}

/* Input */

input {
    background: rgba(15,23,42,0.8) !important;
    color: white !important;
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
}

.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,0.06);
    border-radius: 16px;
    padding: 12px 24px;
    color: white;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #0ea5e9, #8b5cf6);
}

/* Badge */

.badge {
    display: inline-block;
    padding: 8px 16px;
    border-radius: 999px;
    background: rgba(56,189,248,0.15);
    color: #38bdf8;
    font-weight: 600;
    margin-top: 10px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# SYSTEM PROMPT
# =========================================================

SYSTEM_PROMPT = """
You are an advanced AI-powered News Verification Assistant.

Analyze the article carefully.

Tasks:
1. Detect fake or misleading information.
2. Detect manipulation or sensationalism.
3. Detect category.
4. Detect political/media bias.
5. Generate confidence scores.
6. Explain findings clearly.

Return EXACTLY in this format:

Category: <category>

Authenticity Score: <0-100>

Bias Score: <0-100>

Confidence Score: <0-100>

Verdict: <short verdict>

Detailed Analysis:
- point 1
- point 2
- point 3
- point 4

Final Conclusion:
<final conclusion>
"""

# =========================================================
# ARTICLE EXTRACTION
# =========================================================


def extract_article(url):

    try:

        article = Article(url)
        article.download()
        article.parse()

        return article.text

    except:
        return None

# =========================================================
# GEMINI ANALYSIS
# =========================================================


def get_analysis(text):

    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={API_KEY}"

    headers = {
        "Content-Type": "application/json"
    }

    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": text
                    }
                ]
            }
        ],
        "systemInstruction": {
            "parts": [
                {
                    "text": SYSTEM_PROMPT
                }
            ]
        }
    }

    retries = 3
    wait_time = 3

    for attempt in range(retries):

        try:

            response = requests.post(
                endpoint,
                headers=headers,
                data=json.dumps(payload),
                timeout=120
            )

            if response.status_code == 429:

                if attempt < retries - 1:
                    time.sleep(wait_time)
                    wait_time *= 2
                    continue

            response.raise_for_status()

            result = response.json()

            candidate = result["candidates"][0]

            analysis = candidate["content"]["parts"][0]["text"]

            return analysis

        except Exception as e:

            if attempt == retries - 1:
                raise e

            time.sleep(wait_time)
            wait_time *= 2

# =========================================================
# PARSE FUNCTIONS
# =========================================================


def extract_score(text, label):

    pattern = rf"{label}:\s*(\d+)"

    match = re.search(pattern, text)

    if match:
        return int(match.group(1))

    return 0


def extract_value(text, label):

    pattern = rf"{label}:\s*(.*)"

    match = re.search(pattern, text)

    if match:
        return match.group(1)

    return "Unknown"

# =========================================================
# HEADER
# =========================================================


st.markdown(
    '<div class="main-title">AI News Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Advanced AI-powered real-time news verification and bias analysis platform.</div>',
    unsafe_allow_html=True
)

# =========================================================
# INPUT CARD
# =========================================================

st.markdown('<div class="glass-card">', unsafe_allow_html=True)

input_option = st.radio(
    "Choose Input Method",
    ["📄 Paste Article", "🔗 News URL"],
    horizontal=True
)

article_text = ""

if input_option == "📄 Paste Article":

    article_text = st.text_area(
        "Paste News Article",
        height=320,
        placeholder="Paste complete news article here..."
    )

else:

    url_input = st.text_input(
        "Enter Article URL"
    )

    if url_input:

        with st.spinner("Extracting article..."):

            article_text = extract_article(url_input)

            if article_text:

                st.success("Article extracted successfully.")

                st.text_area(
                    "Extracted Article",
                    article_text,
                    height=320
                )

            else:

                st.error("Failed to extract article.")

st.markdown('</div>', unsafe_allow_html=True)

# =========================================================
# BUTTON
# =========================================================

if st.button("🚀 Analyze News Intelligence"):

    if not API_KEY:

        st.error("API key missing inside .env")

    elif not article_text or len(article_text) < 50:

        st.warning("Please provide valid article.")

    else:

        try:

            trimmed_text = article_text[:7000]

            with st.spinner("AI is analyzing the article..."):

                analysis = get_analysis(trimmed_text)

            authenticity = extract_score(
                analysis,
                "Authenticity Score"
            )

            bias = extract_score(
                analysis,
                "Bias Score"
            )

            confidence = extract_score(
                analysis,
                "Confidence Score"
            )

            category = extract_value(
                analysis,
                "Category"
            )

            verdict = extract_value(
                analysis,
                "Verdict"
            )

            # =========================================================
            # VERDICT
            # =========================================================

            st.markdown(f'''
            <div class="verdict-card">
                <h2>🧾 Final Verdict</h2>
                <h3>{verdict}</h3>
                <div class="badge">{category}</div>
            </div>
            ''', unsafe_allow_html=True)

            # =========================================================
            # METRICS
            # =========================================================

            col1, col2, col3 = st.columns(3)

            with col1:

                st.markdown(f'''
                <div class="metric-card">
                    <div class="metric-title">
                    Authenticity
                    </div>
                    <div class="metric-value">
                    {authenticity}
                    </div>
                </div>
                ''', unsafe_allow_html=True)

            with col2:

                st.markdown(f'''
                <div class="metric-card">
                    <div class="metric-title">
                    Bias
                    </div>
                    <div class="metric-value">
                    {bias}
                    </div>
                </div>
                ''', unsafe_allow_html=True)

            with col3:

                st.markdown(f'''
                <div class="metric-card">
                    <div class="metric-title">
                    Confidence
                    </div>
                    <div class="metric-value">
                    {confidence}
                    </div>
                </div>
                ''', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # =========================================================
            # ANALYSIS
            # =========================================================

            st.markdown(
                '<div class="glass-card">',
                unsafe_allow_html=True
            )

            st.markdown("## 🧠 Detailed AI Analysis")

            st.markdown(analysis)

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )

        except Exception:

            st.error(
                "API limit reached. Please wait a few seconds and try again."
            )
