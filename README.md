# LARP Detector

Analyze any public **Python** GitHub repository's `README` claims against its actual source code.

- Extracts up to 5 claims from the repository's `README`
- Locates matching Python code and marks each claim **Found**, **Partial**, or **Missing** with file, line number, and snippet
- Deterministically verifies in plain Python that every cited snippet exists at the reported file and line
- Computes a **LARP Score**: `(Missing * 1.0 + Partial * 0.5) / total_claims`
- Never executes analyzed repository code and treats all fetched repo text strictly as untrusted data

## Stack

- **UI:** Streamlit
- **Code & README Fetching:** GitHub REST API (`requests`)
- **LLM:** Google Gemini via the official `google-genai` SDK (default free-tier model: `gemini-helium`, configurable via `GEMINI_MODEL`)

## Prerequisites

- Python `3.10+`
- A free Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)
- Optional: a GitHub Personal Access Token (public read) to raise GitHub API limits from 60 to 5,000 requests/hour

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

   Edit `.env` (git-ignored) and set your key:

   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-helium
   GITHUB_TOKEN=
   ```

5. **Run the app locally**

   ```bash
   streamlit run app.py
   ```

   Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

6. **Run tests** (once test modules are added)

   ```bash
   pytest
   ```

## Deploying to Streamlit Community Cloud

1. Push your changes to `https://github.com/soham5454/larp-detector`.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create a new app pointing to:
   - **Repository:** `soham5454/larp-detector`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. In the app's **Settings → Secrets**, add your configuration in TOML format:

   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   GEMINI_MODEL = "gemini-helium"
   GITHUB_TOKEN = ""
   ```

4. Deploy—Streamlit Cloud installs `requirements.txt` and serves `app.py` automatically.
