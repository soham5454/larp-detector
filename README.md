# LARP Detector

Check whether a public **Python** GitHub repository's `README` claims are backed by real source code—or just LARP.

- **Live App:** [https://larp-detector-soham.streamlit.app](https://larp-detector-soham.streamlit.app)
- **Demo Test Repo:** [`soham5454/larp-demo`](https://github.com/soham5454/larp-demo) (built-in **Load larp-demo URL** button in the UI)

## The Problem

Repository READMEs—especially in rapid hackathons and AI-generated demos—often claim features, integrations, or workflows that only exist as prose, TODO comments, docstrings, or bare stub functions. Checking those claims manually across unfamiliar codebases takes time.

## How It Works

1. **Read-Only GitHub Fetch (`src/github_client.py`):** Validates a public `https://github.com/<owner>/<repo>` URL, verifies it is a Python repository with a readable README, skips `.venv`/test/vendored/build folders, and fetches up to 20 `.py` files (capped at 50,000 chars per file and 100,000 total chars).
2. **Claim Extraction (`src/llm_analyzer.py`):** Calls Google Gemini (`google-genai`, configurable via `GEMINI_MODEL`, defaulting to free-tier `gemini-helium`) once to extract up to 5 concrete, verifiable claims from the README. If zero verifiable claims are found, it stops immediately without a second API call.
3. **Code Matching (`src/llm_analyzer.py`):** Sends the extracted claims and line-numbered Python files in a single structured call to classify each claim as `Found`, `Partial`, or `Missing` with a cited file, 1-based line number, and verbatim snippet.
4. **Plain-Code Verification & Scoring (`src/verifier.py`):** Verifies every citation deterministically in Python and computes the **LARP Score** as a percentage:
   $$\text{LARP Score} = \frac{\text{Missing} \times 1.0 + \text{Partial} \times 0.5}{\text{Total Claims}} \times 100\%$$
   Higher means more unproven claims. Results are cached per repository in Streamlit (`@st.cache_data`) to save API calls.

## How Verification Works

- **Exact Line & Snippet Match:** Plain Python code confirms the cited `.py` file was fetched and the quoted snippet matches at the reported 1-based line number (allowing only whitespace differences).
- **Non-Proof Filtering:** Using Python's `ast` and `tokenize` modules, comments, docstrings, README text, import-only lines, and bare `class`/`def` header lines alone are rejected as proof.
- **Automatic Downgrades:** Any `Found` or `Partial` claim without verified substantive code evidence becomes `Missing` (or **"Not found in checked files"** when repo coverage is incomplete due to size, file, or truncation caps).
- **Runtime Output Cap:** Claims asserting exact runtime outputs or return literals are capped at `Partial` with the reason `"not executed"`.

## Limits & Safety

- **Public Python repositories only:** Non-Python repos, missing READMEs, and invalid or private URLs return clear errors.
- **Up to 5 claims:** Capped at 5 README claims per run; large repositories are bounded by file and character caps (reported in the Coverage summary).
- **Code is never executed:** Analyzed repositories are never cloned, imported, or run; all README and source text is wrapped and treated strictly as untrusted data.
- **Verdicts are AI judgment:** Plain code verifies that the cited file, line, and non-trivial snippet really exist; whether that code fully satisfies the claim remains the AI's judgment.
- **Failures never produce a score:** GitHub/Gemini API errors, rate limits (`429`), or invalid JSON responses show an error message instead of a score.
- **No logins or database:** API keys are stored only in environment variables, git-ignored `.env`, or Streamlit Secrets.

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

Built from scratch during **Larpathon** (December 22, 2026) using **Antigravity** and AI assistance.
