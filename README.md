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

### Interface
* **Pages:** *Analyze* (paste text or an article link, then read the assessment), *Latest news*
  (search recent headlines and verify a story) and *History* (this session's analyses, which
  can be reopened in the analyzer). Navigation is in the page header; direct links such as
  `/Latest_News` and `/History` work.
* **Results:** the AI verdict (shown with an icon and a word, never by color alone), the
  authenticity and bias scores (model estimates on a 0–100 scale, not probabilities), the topic,
  a summary, key findings, red flags and related coverage, followed by an advisory note and a
  plain-text copy of the result.
* **Light and dark mode:** the app follows the device's light/dark setting. Visitors can also
  choose a theme in Streamlit's menu (⋮ → *Settings*). The app sets no `[theme]` configuration.
* **Accessibility and performance:** keyboard focus outlines, 44 px touch targets for the main
  controls, reduced motion when the device asks for it, and no remote fonts or scripts
  (only the fonts bundled with Streamlit are used).

---

## 🛠️ Tech Stack & Dependencies

* **Frontend Framework:** Streamlit, with a small shared design system (`core/ui.py`) that works in light and dark mode
* **LLM Orchestration:** Groq Official Python SDK (`openai/gpt-oss-120b` by default)
* **Live Data Engine:** DuckDuckGo News (via the `ddgs` package)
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
| `SESSION_ANALYSES_PER_MINUTE` | `6` | Analyses one browser session may start per minute (`0` = no limit) |
| `SESSION_SEARCHES_PER_MINUTE` | `10` | Latest News searches one session may start per minute (`0` = no limit) |
| `GLOBAL_ANALYSES_PER_MINUTE` | `60` | AI requests the whole app may make per minute (`0` = no limit) |
| `GLOBAL_SEARCHES_PER_MINUTE` | `30` | News searches the whole app may make per minute (`0` = no limit) |
| `ANALYSIS_CACHE_TTL_SECONDS` | `1800` | How long an identical analysis reuses the earlier result (`0` = off) |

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

## 🔒 Security

The app fetches user-supplied links and sends untrusted text to an AI model, so it has
several layers of protection. They reduce risk; they do not make the app immune to attack.

**Fetching links (SSRF protection)** — `core/netguard.py`
* Only `http`/`https` on ports 80, 443, 8080 and 8443. Links with a username/password,
  backslashes, control characters or more than 2,048 characters are refused.
* `localhost`, internal names (`*.local`, `*.internal`, cloud metadata hostnames, single-label
  names), numeric IP spellings such as `2130706433` or `0x7f000001`, and private, loopback,
  link-local, multicast, reserved and shared addresses (IPv4 and IPv6, including IPv4-mapped,
  NAT64, 6to4 and Teredo forms) are refused.
* The app resolves the hostname itself, refuses it if **any** returned address is not public, and
  then connects to that exact validated address (TLS still verifies the real hostname). A
  second DNS answer cannot redirect the connection (DNS rebinding).
* Redirects are followed manually, at most 5, and every hop is checked again in the same way.
* One 20-second budget covers the whole download (checked after every network read, so a
  single stalled read can add up to 10 more seconds); pages are limited to 5 MB both as received
  and after gzip/deflate decompression, so compressed "zip bombs" are stopped. Only HTML and
  plain-text responses are accepted. Proxy environment variables are not used.

**Prompt injection** — `core/llm.py`
* Article text is treated as data: it is sent only in the user message, inside a random
  per-request boundary, and chat-template control tokens in it are neutralized.
* The system prompt tells the model to ignore instructions found in the content and to report
  manipulation attempts as a red flag. Text hidden on the page (`display:none`, `hidden`,
  `aria-hidden`, HTML comments) is removed before analysis.
* A per-request canary code in the system prompt catches answers that repeat the prompt
  verbatim; such answers are discarded. A paraphrased leak would not be caught.
* Output must be JSON and is size-limited and validated, so only the fixed result fields are
  ever displayed. A model can still be misled by persuasive content: treat verdicts as advisory.

**Displaying untrusted data**
* Model output, search results and user text are HTML-escaped inside the app's HTML, and
  Markdown-escaped where Streamlit renders Markdown, so they cannot add links, images or
  scripts. Story links must be absolute `http(s)` URLs, so `javascript:` links are dropped.
* The app's HTML snippets are always rendered as a single line, so text containing blank
  lines cannot end the HTML block and be read as Markdown.
* Unexpected errors show a generic message instead of a traceback.

**Abuse limits and data limits**
* Per-session and app-wide per-minute limits on analyses and news searches (configurable,
  see above). Identical analysis requests reuse the earlier result for 30 minutes, and identical
  searches for 10 minutes, without calling the services again.
* Pasted text is limited to 100,000 characters, search topics to 200 characters, search result
  fields are truncated, and the session history keeps the latest 50 analyses.
* Limitations: these limits live in the memory of one server process. They reset when the app
  restarts, are not shared between replicas, and per-session limits reset when a visitor
  opens a new session. There is no per-IP limit, because Streamlit does not provide a
  trustworthy client address. For a public deployment with heavy traffic, also set a spending
  limit in the Groq console.

---

## ⚠️ Limitations

The verdict and scores are an AI-generated assessment, not proof that content is true or false. The model judges from its own training knowledge and the text provided, so very recent events, satire and opinion pieces can be misjudged. Always check the linked sources.
