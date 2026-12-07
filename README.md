# 🔍 Detect Fake News Engine

> A multi-page, AI-assisted news credibility analysis and media bias audit engine powered by Groq (`openai/gpt-oss-120b` by default).

📥 **Live Deployment URL:** [news-detector-piyushvermafromnitrr.streamlit.app](https://news-detector-piyushvermafromnitrr.streamlit.app/)

---

## 📖 About the Project

In the modern digital landscape, the rapid spread of misinformation, sensationalized headlines, and polarized reporting presents a massive algorithmic challenge. **Detect Fake News Engine** is an advanced AI-powered pipeline built to automate web scraping, context parsing, and deep semantic evaluation of news articles or raw user claims.

The engine targets the discrepancy between sensational headlines and objective reality. By analyzing structural patterns, syntactic manipulation, and missing references, the platform generates granular, multi-categorical integrity metrics within seconds. Alongside the AI assessment, it looks up related live news coverage so you can compare the claim with what other outlets are reporting.

### Core Architecture Capabilities
* **Dual-Input Context Parsing:** Seamless switches between raw plain-text claim blocks and direct web URL article scraping frameworks.
* **Validated Inference Layer:** Uses the official `groq` SDK in JSON mode with `openai/gpt-oss-120b` (configurable via `GROQ_MODEL`). Every response is validated and normalized before display, and API failures (invalid key, rate limits, timeouts, retired models) produce clear messages.
* **Live Related Coverage:** Fetches related open-web news stories after each analysis so you can compare sources. The coverage is shown alongside the verdict; it is not fed into the AI's assessment.
* **Session History:** Analyses are kept for the current browser session and can be restored into the main workspace. Nothing is stored server-side.

---

## ✨ System Features

| Module | Technical Implementation Details |
| :--- | :--- |
| **📄 Verification Engine** | Evaluates copy-pasted textual narratives or structured parameters across selected topical audit sectors. |
| **🔗 Web Scraping Layer** | Automates asynchronous DOM extraction using fallback scraping protocols to download webpage frameworks cleanly. |
| **📊 Audit Workspace** | Visualizes Authenticity Scale, Bias Polarization levels, and generates dedicated breakdown cards tracking systemic red flags. |
| **📰 Live Stream Desk** | Connects directly to streaming wire networks allowing manual interception of live global breaking news. |
| **🕒 State Logger** | Maintains structural metrics logs across a user session, providing on-demand restoration capabilities. |

---

## 🛠️ Tech Stack & Dependencies

* **Frontend Framework:** Streamlit (custom minimalist dark theme)
* **LLM Orchestration:** Groq Official Python SDK (`openai/gpt-oss-120b` by default)
* **Live Data Engine:** DuckDuckGo News Streaming Clusters
* **Content Extraction Engine:** Newspaper3k Scraper Library (with robust text fallbacks)
* **Language Runtime:** Python 3.10+

---

## 🚀 Quick Start & Installation

### 1. Clone & Set Up Directory Structures
```bash
git clone https://github.com/Piyushhvrma/News-Detector.git
cd News-Detector
```

### 2. Install Dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Your Groq API Key
Copy `.env.example` to `.env` and set `GROQ_API_KEY` (get one at [console.groq.com](https://console.groq.com/keys)).
On Streamlit Community Cloud, add `GROQ_API_KEY` under **App settings → Secrets** instead.
Never commit `.env` or `.streamlit/secrets.toml`; both are already in `.gitignore`.

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | *(required)* | Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Model used by every page |
| `GROQ_TIMEOUT_SECONDS` | `30` | Per-request timeout |
| `GROQ_MAX_RETRIES` | `1` | Automatic retries for network errors |
| `GROQ_REASONING_EFFORT` | `low` | `low` / `medium` / `high` / `none` (gpt-oss models only) |
| `MAX_INPUT_CHARS` | `5000` | Characters of text sent for analysis |

Environment variables take precedence over Streamlit secrets.

### 4. Run the App
```bash
streamlit run app.py
```

### 5. Run the Tests
```bash
pip install -r requirements-dev.txt
python -m pytest
```
The test suite fakes Groq, web requests and news search, so it needs no API key or network access.

---

## ⚠️ Limitations

The verdict and scores are an AI-generated assessment, not proof that content is true or false. The model judges from its own training knowledge and the text provided, so very recent events, satire and opinion pieces can be misjudged. Always check the linked sources.
