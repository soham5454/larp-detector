# LARP Detector

Check whether a public **Python** GitHub repository's `README` claims are backed by real source code—or just LARP.

- **Live App:** [https://larp-detector-soham.streamlit.app](https://larp-detector-soham.streamlit.app)
- **Demo Test Repo:** [`soham5454/larp-demo`](https://github.com/soham5454/larp-demo) (built-in **Load larp-demo URL** button in the UI)

## Problem

READMEs can promise features the code doesn't have, and checking by hand takes time.

## What It Does

Paste a public Python GitHub repo. LARP Detector extracts up to 5 README claims, marks each **Found**, **Partial**, or **Missing** (or **Not found in checked files** when coverage is incomplete), links to the cited line, and gives a **LARP score** as a percentage (higher means more unproven claims).

## How It Works

Built with the **GitHub API**, **Gemini** (`google-genai`, configurable via `GEMINI_MODEL`, default `gemini-helium`), and **Streamlit** (with per-repo result caching):

- Fetches the README and capped `.py` source files read-only via the GitHub REST API (skipping `.venv`, tests, and vendored folders).
- Extracts up to 5 concrete claims from the README, then judges them against line-numbered Python source code.
- **Plain Python checks** (`src/verifier.py`) verify that every cited snippet exists at that exact file and line (whitespace differences only), and reject comments, docstrings, imports, and bare `class`/`def` header lines as proof on their own.
- Unverified `Found` or `Partial` claims are downgraded to `Missing`, and exact runtime-output claims are capped at `Partial` (`"not executed"`).
- **LARP Score:** `(Missing × 1.0 + Partial × 0.5) / Total Claims`, shown as a percentage.

## Limits

- **Code is read, not run:** Analyzed repositories are never cloned or executed; repo text is treated strictly as untrusted data.
- **Verdicts are AI judgment:** Plain code verifies that the cited line and snippet really exist; whether the code satisfies the claim is the AI's judgment.
- **Python only & up to 5 claims:** Requires a public Python GitHub repo with a README; large repos may be only partly checked due to file (`20` files) and character (`50,000` per file / `100,000` total) caps.
- **No logins or database:** API keys live only in environment variables, git-ignored `.env`, or Streamlit Secrets. Failures return an error instead of a score.

## Local Setup & Run

1. **Clone the repository**

   ```bash
   git clone https://github.com/soham5454/larp-detector.git
   cd larp-detector
   ```

2. **Create and activate a virtual environment**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   On Windows (PowerShell):

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Configure environment variables**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` (git-ignored) and set your keys:

   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-helium
   GITHUB_TOKEN=
   ```

   *(Optional `GITHUB_TOKEN` increases GitHub API rate limits from 60 to 5,000 requests/hour.)*

5. **Run the app locally**

   ```bash
   streamlit run app.py
   ```

   Open the local URL printed by Streamlit (typically `http://localhost:8501`).

6. **Run tests**

   ```bash
   pytest
   ```

## Deploying to Streamlit Community Cloud

1. Push your changes to `https://github.com/soham5454/larp-detector`.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app pointing to repository `soham5454/larp-detector`, branch `main`, main file `app.py`.
3. Add your secrets under **Settings → Secrets** in TOML format:

   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   GEMINI_MODEL = "gemini-helium"
   GITHUB_TOKEN = ""
   ```

## Built With

Built during **Larpathon** with **Antigravity** and AI assistance (including Claude for supervision). The [`larp-demo`](https://github.com/soham5454/larp-demo) repo is a test repo with deliberately false claims.
