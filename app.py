"""Minimal Streamlit entrypoint for LARP Detector (Step 1 scaffold)."""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

DEFAULT_GEMINI_MODEL = "gemini-helium"

load_dotenv()


def get_config_value(name: str, default: str = "") -> str:
    """Read configuration from environment variables, falling back to Streamlit secrets."""
    env_val = os.getenv(name, "").strip()
    if env_val:
        return env_val

    try:
        if name in st.secrets:
            secret_val = str(st.secrets[name]).strip()
            if secret_val:
                return secret_val
    except Exception:
        # Local runs without .streamlit/secrets.toml raise an error when accessing st.secrets.
        pass

    return default


def main() -> None:
    """Render the initial Step 1 Streamlit scaffold."""
    st.set_page_config(
        page_title="LARP Detector",
        page_icon="🔍",
        layout="wide",
    )

    st.title("🔍 LARP Detector")
    st.caption(
        "Check whether a public Python GitHub repo's README claims actually exist in its code."
    )

    gemini_key_set = bool(get_config_value("GEMINI_API_KEY"))
    github_token_set = bool(get_config_value("GITHUB_TOKEN"))
    gemini_model = get_config_value("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

    with st.sidebar:
        st.header("Configuration")
        st.write(f"**Gemini Model:** `{gemini_model}`")
        st.write(f"**GEMINI_API_KEY:** {'Configured' if gemini_key_set else 'Missing'}")
        st.write(
            f"**GITHUB_TOKEN:** {'Configured (5,000 req/hr)' if github_token_set else 'Not set (60 req/hr unauthenticated)'}"
        )

    st.info(
        "Step 1 scaffold is live and deployable. Next steps add GitHub repo fetching, "
        "plain-code snippet verification, Gemini analysis, and LARP scoring."
    )

    st.text_input(
        "Public Python GitHub Repository URL",
        placeholder="https://github.com/owner/repo",
        disabled=True,
        help="Repo analysis pipeline will be wired up in Steps 2–5.",
    )


if __name__ == "__main__":
    main()
