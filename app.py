"""Streamlit frontend for LARP Detector."""

from __future__ import annotations

import html
import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from src.github_client import GitHubClient, GitHubFetcherError, parse_github_url
from src.llm_analyzer import DEFAULT_GEMINI_MODEL, GeminiAnalysisError, GeminiAnalyzer
from src.models import AnalysisReport, ClaimJudgment, RepoSnapshot, VerifiedClaim
from src.verifier import verify_and_score_claims

DEMO_REPO_URL = "https://github.com/soham5454/larp-demo"

_RADAR_SVG = (
    '<svg class="larp-radar-svg" viewBox="0 0 64 64" width="48" height="48" aria-hidden="true">'
    '<circle cx="32" cy="32" r="28" fill="rgba(0, 245, 212, 0.06)" stroke="rgba(0, 245, 212, 0.35)" stroke-width="1.5"/>'
    '<circle cx="32" cy="32" r="19" fill="none" stroke="rgba(0, 245, 212, 0.22)" stroke-width="1" stroke-dasharray="3 3"/>'
    '<circle cx="32" cy="32" r="10" fill="none" stroke="rgba(0, 245, 212, 0.28)" stroke-width="1"/>'
    '<line x1="32" y1="4" x2="32" y2="60" stroke="rgba(0, 245, 212, 0.16)" stroke-width="1"/>'
    '<line x1="4" y1="32" x2="60" y2="32" stroke="rgba(0, 245, 212, 0.16)" stroke-width="1"/>'
    '<g class="larp-radar-sweep">'
    '<path d="M32,32 L32,4 A28,28 0 0,1 56,18 Z" fill="rgba(0, 245, 212, 0.22)"/>'
    '<line x1="32" y1="32" x2="32" y2="4" stroke="#00F5D4" stroke-width="2" stroke-linecap="round"/>'
    '</g>'
    '<circle class="larp-radar-blip" cx="44" cy="20" r="2.6" fill="#00F5D4"/>'
    '<circle class="larp-radar-blip larp-radar-blip-2" cx="21" cy="43" r="2.2" fill="#FCD34D"/>'
    '<circle cx="32" cy="32" r="2.6" fill="#F0F7FF"/>'
    "</svg>"
)

load_dotenv()


def _fill_demo_repo() -> None:
    """Populate the URL input with the public larp-demo repository URL."""
    st.session_state["repo_url_input"] = DEMO_REPO_URL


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
        # Local runs without .streamlit/secrets.toml raise when accessing st.secrets.
        pass

    return default


def _run_fetch(canonical_url: str, github_token: str) -> dict[str, Any]:
    client = GitHubClient(token=github_token)
    snapshot = client.fetch_repository(canonical_url)
    return snapshot.model_dump()


def _run_gemini(
    snapshot_json: str,
    gemini_model: str,
    gemini_api_key: str,
) -> list[dict[str, Any]]:
    snapshot = RepoSnapshot.model_validate_json(snapshot_json)
    analyzer = GeminiAnalyzer(api_key=gemini_api_key, model_name=gemini_model)
    judgments = analyzer.analyze(snapshot)
    return [item.model_dump() for item in judgments]


@st.cache_data(ttl=1800, show_spinner=False)
def cached_fetch_snapshot(canonical_url: str, _github_token: str) -> dict[str, Any]:
    """Fetch and cache a public Python repository snapshot per canonical repo URL."""
    return _run_fetch(canonical_url, _github_token)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_judge_claims(
    canonical_url: str,  # noqa: ARG001 - included explicitly in Streamlit cache key
    gemini_model: str,
    snapshot_json: str,
    _gemini_api_key: str,
) -> list[dict[str, Any]]:
    """Extract and judge README claims with Gemini, cached per repo URL and model."""
    return _run_gemini(snapshot_json, gemini_model, _gemini_api_key)


def _inject_theme_css() -> None:
    """Apply high-tech dark navy and neon cyan styling with pure-CSS motion and accessibility rules."""
    st.markdown(
        """
        <style>
        @keyframes larpGridDrift {
            0% { background-position: 0 0, 0 0; }
            100% { background-position: 0 36px, 0 36px; }
        }

        @keyframes larpGlowPulse {
            0%, 100% { opacity: 0.55; transform: scale(1); }
            50% { opacity: 0.9; transform: scale(1.06); }
        }

        @keyframes larpRadarSpin {
            from { transform: rotate(0deg); }
            to { transform: rotate(360deg); }
        }

        @keyframes larpBlipPulse {
            0%, 100% { opacity: 0.35; }
            50% { opacity: 1; }
        }

        @keyframes larpFadeSlideUp {
            from { opacity: 0; transform: translateY(14px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes larpFlowMove {
            0% { background-position: 0% 50%; }
            100% { background-position: 200% 50%; }
        }

        @keyframes larpRingFill {
            from { stroke-dashoffset: 301.6; }
            to { stroke-dashoffset: var(--target-offset, 301.6); }
        }

        @keyframes larpCountReveal {
            0% { opacity: 0; transform: translateY(10px) scale(0.92); filter: blur(2px); }
            100% { opacity: 1; transform: translateY(0) scale(1); filter: blur(0); }
        }

        @keyframes larpBarGrow {
            from { transform: scaleX(0); }
            to { transform: scaleX(1); }
        }

        @keyframes larpPipePulse {
            0%, 100% {
                box-shadow: 0 0 0 0 rgba(0, 245, 212, 0.35);
                border-color: rgba(0, 245, 212, 0.65);
            }
            50% {
                box-shadow: 0 0 18px 2px rgba(0, 245, 212, 0.25);
                border-color: #00F5D4;
            }
        }

        .stApp {
            background:
                radial-gradient(circle at 85% 8%, rgba(0, 245, 212, 0.09), transparent 36%),
                radial-gradient(circle at 10% 15%, rgba(56, 189, 248, 0.06), transparent 32%),
                #081020;
            color: #E6F1FF;
        }

        h1, h2, h3, h4,
        [data-testid="stHeading"] * {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace !important;
            letter-spacing: 0.02em;
            color: #F0F7FF;
        }

        h1 {
            border-bottom: 1px solid rgba(0, 245, 212, 0.28);
            padding-bottom: 0.4rem;
        }

        [data-testid="stSidebar"] {
            background-color: #0B152A;
            border-right: 1px solid #1B3258;
        }

        [data-testid="stCaptionContainer"], .stCaption {
            color: #B8C9E5 !important;
        }

        button[kind="primary"],
        button[kind="primaryFormSubmit"],
        [data-testid="stBaseButton-primary"],
        [data-testid="stBaseButton-primaryFormSubmit"] {
            background-color: #00F5D4 !important;
            color: #06101F !important;
            border: 1px solid #00F5D4 !important;
            font-weight: 700 !important;
            transition: transform 0.24s ease, box-shadow 0.24s ease, border-color 0.24s ease, background-color 0.24s ease !important;
        }

        button[kind="primary"]:hover,
        button[kind="primaryFormSubmit"]:hover,
        [data-testid="stBaseButton-primary"]:hover,
        [data-testid="stBaseButton-primaryFormSubmit"]:hover {
            background-color: #3BFBE1 !important;
            border-color: #3BFBE1 !important;
            color: #040B16 !important;
            box-shadow: 0 0 20px rgba(0, 245, 212, 0.45) !important;
        }

        button[kind="secondary"],
        [data-testid="stBaseButton-secondary"],
        [data-testid="stDownloadButton"] button {
            border: 1px solid #244577 !important;
            transition: transform 0.24s ease, box-shadow 0.24s ease, border-color 0.24s ease, background-color 0.24s ease !important;
        }

        button[kind="secondary"]:hover,
        [data-testid="stBaseButton-secondary"]:hover,
        [data-testid="stDownloadButton"] button:hover {
            border-color: rgba(0, 245, 212, 0.65) !important;
            box-shadow: 0 0 15px rgba(0, 245, 212, 0.2) !important;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: rgba(15, 27, 51, 0.85);
            border-color: #1F3B68 !important;
            border-radius: 10px;
            animation: larpFadeSlideUp 0.48s cubic-bezier(0.22, 1, 0.36, 1) both;
            transition: border-color 0.26s ease, box-shadow 0.26s ease;
        }

        [data-testid="stMetric"] {
            background-color: rgba(15, 27, 51, 0.85);
            border: 1px solid #1F3B68;
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            transition: border-color 0.26s ease, box-shadow 0.26s ease;
        }

        [data-testid="stMetricLabel"] {
            color: #A9BEDD !important;
        }

        [data-testid="stMetricValue"] {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
            color: #F0F7FF !important;
            animation: larpCountReveal 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
        }

        .larp-title-row {
            display: flex;
            align-items: center;
            gap: 0.9rem;
            margin-bottom: 0.45rem;
        }

        .larp-radar-svg {
            flex-shrink: 0;
            filter: drop-shadow(0 0 8px rgba(0, 245, 212, 0.35));
        }

        .larp-radar-sweep {
            transform-origin: 32px 32px;
            animation: larpRadarSpin 4.5s linear infinite;
        }

        .larp-radar-blip {
            animation: larpBlipPulse 2.4s ease-in-out infinite;
        }

        .larp-radar-blip-2 {
            animation-delay: 1.1s;
        }

        .larp-score-hero {
            background: linear-gradient(135deg, rgba(15, 27, 51, 0.96), rgba(8, 16, 32, 0.98));
            border: 1px solid rgba(0, 245, 212, 0.45);
            box-shadow: 0 0 24px rgba(0, 245, 212, 0.08);
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.75rem;
        }

        .larp-score-hero-inner {
            display: flex;
            align-items: center;
            gap: 1.1rem;
        }

        .larp-ring-wrap {
            position: relative;
            width: 118px;
            height: 118px;
            flex-shrink: 0;
        }

        .larp-ring-svg {
            width: 118px;
            height: 118px;
            display: block;
        }

        .larp-ring-track {
            fill: none;
            stroke-width: 9;
        }

        .larp-ring-progress {
            fill: none;
            stroke-width: 9;
            stroke-linecap: round;
            stroke-dasharray: 301.6;
            stroke-dashoffset: var(--target-offset, 301.6);
            transform: rotate(-90deg);
            transform-origin: 60px 60px;
            animation: larpRingFill 1s cubic-bezier(0.22, 1, 0.36, 1) both;
        }

        .larp-score-center {
            position: absolute;
            inset: 0;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
        }

        .larp-score-label {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: #00F5D4;
            margin-bottom: 0.2rem;
        }

        .larp-score-value {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 1.85rem;
            font-weight: 800;
            line-height: 1;
            animation: larpCountReveal 0.7s cubic-bezier(0.22, 1, 0.36, 1) 0.12s both;
        }

        .larp-score-sub {
            font-size: 0.9rem;
            color: #C7D7EE;
            line-height: 1.4;
        }

        .larp-dist-wrap {
            background-color: rgba(15, 27, 51, 0.78);
            border: 1px solid #1F3B68;
            border-radius: 10px;
            padding: 0.7rem 0.95rem;
            margin: 0.25rem 0 0.75rem 0;
            transition: border-color 0.26s ease, box-shadow 0.26s ease;
        }

        .larp-dist-bar {
            width: 100%;
            height: 12px;
            background-color: #081020;
            border-radius: 999px;
            overflow: hidden;
            border: 1px solid #1B3258;
            margin-bottom: 0.5rem;
        }

        .larp-dist-bar-inner {
            display: flex;
            width: 100%;
            height: 100%;
            transform-origin: left center;
            animation: larpBarGrow 0.75s cubic-bezier(0.22, 1, 0.36, 1) 0.1s both;
        }

        .larp-dist-seg-found { background-color: #10B981; height: 100%; }
        .larp-dist-seg-partial { background-color: #F59E0B; height: 100%; }
        .larp-dist-seg-missing { background-color: #EF4444; height: 100%; }

        .larp-dist-legend {
            display: flex;
            flex-wrap: wrap;
            gap: 0.9rem;
            font-size: 0.82rem;
            color: #C7D7EE;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }

        .larp-pipe-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
            gap: 0.65rem;
            margin: 0.6rem 0 0.9rem 0;
        }

        .larp-pipe-step {
            background-color: rgba(15, 27, 51, 0.82);
            border: 1px solid #1F3B68;
            border-radius: 10px;
            padding: 0.65rem 0.8rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.84rem;
            color: #9EB4D5;
            transition: border-color 0.25s ease, box-shadow 0.25s ease, color 0.25s ease;
        }

        .larp-pipe-step.is-active {
            color: #F0F7FF;
            background-color: rgba(0, 245, 212, 0.08);
            animation: larpPipePulse 1.6s ease-in-out infinite;
        }

        .larp-pipe-step.is-done {
            color: #6EE7B7;
            border-color: rgba(16, 185, 129, 0.55);
            background-color: rgba(16, 185, 129, 0.09);
        }

        .larp-pipe-step.is-error {
            color: #FCA5A5;
            border-color: rgba(239, 68, 68, 0.65);
            background-color: rgba(239, 68, 68, 0.12);
        }

        .larp-badge {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            white-space: nowrap;
        }

        .larp-badge-found {
            background-color: rgba(16, 185, 129, 0.18);
            border: 1px solid #10B981;
            color: #6EE7B7;
        }

        .larp-badge-partial {
            background-color: rgba(245, 158, 11, 0.18);
            border: 1px solid #F59E0B;
            color: #FCD34D;
        }

        .larp-badge-missing {
            background-color: rgba(239, 68, 68, 0.2);
            border: 1px solid #EF4444;
            color: #FCA5A5;
        }

        .larp-hero {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, rgba(15, 27, 51, 0.96), rgba(8, 16, 32, 0.99));
            border: 1px solid rgba(0, 245, 212, 0.35);
            box-shadow: 0 0 28px rgba(0, 245, 212, 0.08);
            border-radius: 14px;
            padding: 1.45rem 1.55rem;
            margin-bottom: 1.1rem;
        }

        .larp-hero-grid {
            position: absolute;
            inset: -25% -15% -40% -15%;
            background-image:
                linear-gradient(to right, rgba(0, 245, 212, 0.14) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(0, 245, 212, 0.14) 1px, transparent 1px);
            background-size: 36px 36px;
            transform: perspective(360px) rotateX(58deg);
            transform-origin: center top;
            mask-image: linear-gradient(to bottom, transparent 5%, rgba(0, 0, 0, 0.85) 38%, rgba(0, 0, 0, 0.18) 88%, transparent 100%);
            -webkit-mask-image: linear-gradient(to bottom, transparent 5%, rgba(0, 0, 0, 0.85) 38%, rgba(0, 0, 0, 0.18) 88%, transparent 100%);
            animation: larpGridDrift 12s linear infinite;
            pointer-events: none;
            z-index: 0;
        }

        .larp-hero-glow {
            position: absolute;
            width: 340px;
            height: 220px;
            top: -70px;
            right: -50px;
            background: radial-gradient(circle, rgba(0, 245, 212, 0.2), rgba(56, 189, 248, 0.08) 45%, transparent 72%);
            filter: blur(18px);
            animation: larpGlowPulse 7s ease-in-out infinite;
            pointer-events: none;
            z-index: 0;
        }

        .larp-hero-content {
            position: relative;
            z-index: 1;
        }

        .larp-hero-eyebrow {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.78rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #00F5D4;
            margin-bottom: 0.2rem;
        }

        .larp-hero-tagline {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: clamp(1.3rem, 3vw, 1.95rem);
            font-weight: 700;
            color: #F0F7FF;
            line-height: 1.25;
            margin: 0;
        }

        .larp-hero-desc {
            font-size: 0.98rem;
            color: #D2E0F3;
            margin: 0.35rem 0 0 0;
            line-height: 1.5;
        }

        .larp-steps-wrap {
            position: relative;
            margin: 0.5rem 0 1.2rem 0;
        }

        .larp-flow-line {
            position: absolute;
            top: 50%;
            left: 5%;
            right: 5%;
            height: 3px;
            transform: translateY(-50%);
            background: repeating-linear-gradient(
                90deg,
                rgba(0, 245, 212, 0.75) 0 14px,
                rgba(56, 189, 248, 0.2) 14px 26px
            );
            background-size: 200% 100%;
            box-shadow: 0 0 12px rgba(0, 245, 212, 0.32);
            border-radius: 999px;
            animation: larpFlowMove 4s linear infinite;
            pointer-events: none;
            z-index: 0;
        }

        .larp-grid-4 {
            position: relative;
            z-index: 1;
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 0.85rem;
            perspective: 950px;
        }

        .larp-grid-3 {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 0.85rem;
            margin: 0.5rem 0 1.2rem 0;
            perspective: 950px;
        }

        .larp-card {
            background-color: #0D1930;
            border: 1px solid #1F3B68;
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            transform-style: preserve-3d;
            transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.28s ease, box-shadow 0.28s ease;
        }

        .larp-reveal {
            animation: larpFadeSlideUp 0.52s cubic-bezier(0.22, 1, 0.36, 1) both;
        }

        .larp-delay-1 { animation-delay: 0.06s; }
        .larp-delay-2 { animation-delay: 0.14s; }
        .larp-delay-3 { animation-delay: 0.22s; }
        .larp-delay-4 { animation-delay: 0.30s; }
        .larp-delay-5 { animation-delay: 0.38s; }

        .larp-grid-4 > .larp-card:nth-child(1),
        .larp-grid-3 > .larp-card:nth-child(1) { animation: larpFadeSlideUp 0.5s cubic-bezier(0.22, 1, 0.36, 1) 0.06s both; }
        .larp-grid-4 > .larp-card:nth-child(2),
        .larp-grid-3 > .larp-card:nth-child(2) { animation: larpFadeSlideUp 0.5s cubic-bezier(0.22, 1, 0.36, 1) 0.14s both; }
        .larp-grid-4 > .larp-card:nth-child(3),
        .larp-grid-3 > .larp-card:nth-child(3) { animation: larpFadeSlideUp 0.5s cubic-bezier(0.22, 1, 0.36, 1) 0.22s both; }
        .larp-grid-4 > .larp-card:nth-child(4) { animation: larpFadeSlideUp 0.5s cubic-bezier(0.22, 1, 0.36, 1) 0.30s both; }

        @media (hover: hover) and (pointer: fine) and (min-width: 769px) {
            .larp-grid-4 .larp-card:hover,
            .larp-grid-3 .larp-card:hover {
                transform: translateY(-6px) rotateX(5deg) rotateY(-4deg);
                border-color: rgba(0, 245, 212, 0.6);
                box-shadow: 0 14px 28px rgba(0, 0, 0, 0.42), 0 0 18px rgba(0, 245, 212, 0.14);
            }
            .larp-score-hero:hover,
            .larp-example-card:hover,
            .larp-dist-wrap:hover,
            [data-testid="stMetric"]:hover,
            [data-testid="stVerticalBlockBorderWrapper"]:hover {
                border-color: rgba(0, 245, 212, 0.48) !important;
                box-shadow: 0 0 20px rgba(0, 245, 212, 0.14);
            }
        }

        .larp-step-num {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.76rem;
            color: #00F5D4;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }

        .larp-card-title {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 1rem;
            font-weight: 700;
            color: #F0F7FF;
            margin-bottom: 0.35rem;
        }

        .larp-card-body {
            font-size: 0.9rem;
            color: #C7D7EE;
            line-height: 1.45;
            margin: 0;
        }

        .larp-example-card {
            background: linear-gradient(135deg, rgba(15, 27, 51, 0.94), rgba(10, 20, 40, 0.96));
            border: 1px solid #244577;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin: 0.5rem 0 1.2rem 0;
            transition: border-color 0.26s ease, box-shadow 0.26s ease;
        }

        .larp-example-top {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 0.75rem;
        }

        .larp-example-score {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 2rem;
            font-weight: 800;
            color: #FCD34D;
        }

        .larp-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.6rem;
        }

        .larp-footer {
            border-top: 1px solid #1B3258;
            margin-top: 1.5rem;
            padding-top: 0.9rem;
            font-size: 0.88rem;
            color: #B8C9E5;
        }

        .larp-footer a {
            color: #00F5D4;
            text-decoration: none;
        }

        .larp-footer a:hover {
            text-decoration: underline;
        }

        @media (max-width: 820px) {
            .larp-flow-line {
                display: none;
            }
        }

        @media (max-width: 768px), (hover: none) {
            .larp-grid-4 .larp-card,
            .larp-grid-3 .larp-card {
                transition: none;
                transform: none !important;
            }
            .larp-grid-4 .larp-card:hover,
            .larp-grid-3 .larp-card:hover {
                transform: none !important;
                box-shadow: none !important;
            }
            .larp-score-hero-inner {
                flex-wrap: wrap;
                justify-content: center;
                text-align: center;
            }
            .larp-hero {
                padding: 1.15rem 1.05rem;
            }
            .larp-radar-svg {
                width: 40px;
                height: 40px;
            }
        }

        @media (prefers-reduced-motion: reduce) {
            .larp-hero-grid,
            .larp-hero-glow,
            .larp-radar-sweep,
            .larp-radar-blip,
            .larp-flow-line,
            .larp-reveal,
            .larp-score-value,
            .larp-dist-bar-inner,
            .larp-pipe-step.is-active,
            .larp-grid-4 > .larp-card,
            .larp-grid-3 > .larp-card,
            [data-testid="stMetricValue"],
            [data-testid="stVerticalBlockBorderWrapper"] {
                animation: none !important;
                opacity: 1 !important;
                transform: none !important;
                filter: none !important;
                transition: none !important;
            }
            button[kind="primary"],
            button[kind="primaryFormSubmit"],
            button[kind="secondary"],
            [data-testid="stBaseButton-primary"],
            [data-testid="stBaseButton-primaryFormSubmit"],
            [data-testid="stBaseButton-secondary"],
            [data-testid="stDownloadButton"] button {
                transition: none !important;
            }
            .larp-ring-progress {
                animation: none !important;
                stroke-dashoffset: var(--target-offset, 301.6) !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _github_line_url(report: AnalysisReport, claim: VerifiedClaim) -> str | None:
    if not claim.file or not claim.line_number:
        return None
    return (
        f"https://github.com/{report.owner}/{report.repo}/blob/"
        f"{report.default_branch}/{claim.file}#L{claim.line_number}"
    )


def _render_status_badge(claim: VerifiedClaim) -> str:
    label = html.escape(claim.display_status)
    if claim.status == "Found":
        css_class = "larp-badge-found"
    elif claim.status == "Partial":
        css_class = "larp-badge-partial"
    else:
        css_class = "larp-badge-missing"
    return f'<span class="larp-badge {css_class}">{label}</span>'


def _score_accent_color(larp_score: float | None) -> str:
    if larp_score is None:
        return "#00F5D4"
    if larp_score <= 0.0:
        return "#6EE7B7"
    if larp_score <= 0.5:
        return "#FCD34D"
    return "#FCA5A5"


def _render_claim_card(idx: int, claim: VerifiedClaim, report: AnalysisReport) -> None:
    delay_ms = min(max(idx - 1, 0), 5) * 90
    with st.container(border=True):
        top_left, top_right = st.columns([4.5, 1.5])
        with top_left:
            st.markdown(
                f'<div class="larp-reveal" style="animation-delay: {delay_ms}ms;">'
                f"<strong>Claim {idx}:</strong> {html.escape(claim.claim)}</div>",
                unsafe_allow_html=True,
            )
        with top_right:
            st.markdown(
                f'<div class="larp-reveal" style="animation-delay: {delay_ms}ms;">'
                f"{_render_status_badge(claim)}</div>",
                unsafe_allow_html=True,
            )

        if claim.reasoning:
            st.write(claim.reasoning)

        if claim.downgraded or "not executed" in claim.verification_note.lower():
            st.caption(f"Verification note: {claim.verification_note}")

        line_url = _github_line_url(report, claim)
        if line_url and claim.snippet:
            st.markdown(
                f"**Source:** [`{claim.file}:{claim.line_number}`]({line_url})"
            )
            st.code(claim.snippet, language="python")
            st.caption("line verified to exist; the verdict is the AI's judgment")
        elif claim.verification_note and not claim.downgraded:
            st.caption(claim.verification_note)


def _format_markdown_report(report: AnalysisReport) -> str:
    """Build a standalone Markdown report summarizing LARP Detector findings."""
    score_text = f"{report.larp_score * 100:.0f}%" if report.larp_score is not None else "N/A"
    cov = report.coverage
    missing_label = "Not found in checked files" if cov.coverage_incomplete else "Missing"

    lines = [
        f"# LARP Detector Report: {report.owner}/{report.repo}",
        "",
        f"- **Repository:** {report.repo_url}",
        f"- **Branch:** `{report.default_branch}`",
        f"- **README:** `{report.readme_path}`",
        f"- **Model:** `{report.model_name}`",
        f"- **LARP Score:** **{score_text}** *(higher means more unproven claims)*",
        f"- **Counts:** {report.total_claims} total · {report.found_count} Found · "
        f"{report.partial_count} Partial · {report.missing_count} {missing_label}",
        (
            f"- **Coverage:** Checked {cov.files_checked} of {cov.files_discovered} usable Python files "
            f"({cov.total_chars_sent:,} chars); skipped {cov.files_skipped_total} "
            f"({cov.files_skipped_ignored} `.venv`/tests/vendored, {cov.files_skipped_large} large, "
            f"{cov.files_capped} capped); truncated {cov.files_truncated} file(s)."
        ),
        "",
    ]

    if not report.claims:
        lines.append("No verifiable implementation claims were found in this repository's README.")
        return "\n".join(lines) + "\n"

    lines.append("## Claim Breakdown")
    lines.append("")
    for idx, claim in enumerate(report.claims, start=1):
        lines.append(f"### Claim {idx}: {claim.claim}")
        lines.append(f"- **Status:** {claim.display_status}")
        if claim.reasoning:
            lines.append(f"- **Reasoning:** {claim.reasoning}")
        if claim.verification_note:
            lines.append(f"- **Verification:** {claim.verification_note}")
        line_url = _github_line_url(report, claim)
        if line_url and claim.snippet:
            lines.append(f"- **Source:** [`{claim.file}:{claim.line_number}`]({line_url})")
            lines.append("")
            lines.append("```python")
            lines.append(claim.snippet)
            lines.append("```")
            lines.append("*line verified to exist; the verdict is the AI's judgment*")
        lines.append("")

    return "\n".join(lines)


def _render_report(report: AnalysisReport) -> None:
    st.subheader(f"{report.owner}/{report.repo}")
    st.caption(
        f"Repo: {report.repo_url} | Branch: `{report.default_branch}` | "
        f"README: `{report.readme_path}` | Model: `{report.model_name}`"
    )

    missing_metric_label = (
        "Not found in checked files"
        if report.coverage.coverage_incomplete
        else "Missing"
    )

    score_text = (
        f"{report.larp_score * 100:.0f}%"
        if report.larp_score is not None
        else "N/A"
    )
    score_color = _score_accent_color(report.larp_score)
    score_subtitle = (
        f"Higher means more unproven claims · (Missing × 1.0 + Partial × 0.5) / {report.total_claims} = {report.larp_score:.2f}"
        if report.larp_score is not None
        else "Higher means more unproven claims · No verifiable claims found in README"
    )

    ring_circumference = 301.6
    fill_ratio = (
        min(max(report.larp_score, 0.0), 1.0)
        if report.larp_score is not None
        else 0.0
    )
    target_offset = ring_circumference * (1.0 - fill_ratio)

    hero_col, counts_col = st.columns([1.5, 2.5])
    with hero_col:
        ring_html = (
            '<div class="larp-score-hero larp-reveal">'
            '<div class="larp-score-hero-inner">'
            '<div class="larp-ring-wrap">'
            '<svg class="larp-ring-svg" viewBox="0 0 120 120" aria-hidden="true">'
            '<circle class="larp-ring-track" cx="60" cy="60" r="48" stroke="rgba(255, 255, 255, 0.12)" />'
            f'<circle class="larp-ring-progress" cx="60" cy="60" r="48" stroke="{score_color}" '
            f'style="--target-offset: {target_offset:.1f};" />'
            "</svg>"
            '<div class="larp-score-center">'
            f'<div class="larp-score-value" style="color: {score_color};">{html.escape(score_text)}</div>'
            "</div>"
            "</div>"
            "<div>"
            '<div class="larp-score-label">LARP Score</div>'
            f'<div class="larp-score-sub">{html.escape(score_subtitle)}</div>'
            "</div>"
            "</div>"
            "</div>"
        )
        st.markdown(ring_html, unsafe_allow_html=True)

    with counts_col:
        col_total, col_found, col_partial, col_missing = st.columns(4)
        with col_total:
            st.metric("Total Claims", report.total_claims)
        with col_found:
            st.metric("Found", report.found_count)
        with col_partial:
            st.metric("Partial", report.partial_count)
        with col_missing:
            st.metric(missing_metric_label, report.missing_count)

        if report.total_claims > 0:
            found_pct = (report.found_count / report.total_claims) * 100.0
            partial_pct = (report.partial_count / report.total_claims) * 100.0
            missing_pct = (report.missing_count / report.total_claims) * 100.0
            dist_html = (
                '<div class="larp-dist-wrap larp-reveal larp-delay-1">'
                '<div class="larp-dist-bar" role="img" '
                f'aria-label="Found {report.found_count}, Partial {report.partial_count}, Missing {report.missing_count}">'
                '<div class="larp-dist-bar-inner">'
                f'<div class="larp-dist-seg-found" style="width: {found_pct:.2f}%;"></div>'
                f'<div class="larp-dist-seg-partial" style="width: {partial_pct:.2f}%;"></div>'
                f'<div class="larp-dist-seg-missing" style="width: {missing_pct:.2f}%;"></div>'
                "</div>"
                "</div>"
                '<div class="larp-dist-legend">'
                f'<span style="color:#6EE7B7;">Found: {report.found_count}</span>'
                f'<span style="color:#FCD34D;">Partial: {report.partial_count}</span>'
                f'<span style="color:#FCA5A5;">{html.escape(missing_metric_label)}: {report.missing_count}</span>'
                "</div>"
                "</div>"
            )
            st.markdown(dist_html, unsafe_allow_html=True)

        if report.larp_score is not None:
            st.caption(
                f"Higher means more unproven claims. LARP Score = (Missing × 1.0 + Partial × 0.5) / Total Claims = "
                f"{report.larp_score * 100:.0f}% ({report.larp_score:.2f})"
            )
        else:
            st.info(
                "No verifiable implementation claims were found in this repository's README. "
                "LARP Score is N/A."
            )

    cov = report.coverage
    coverage_summary = (
        f"**Coverage:** Checked **{cov.files_checked}** of **{cov.files_discovered}** "
        f"usable Python file(s) ({cov.total_chars_sent:,} chars) | "
        f"Skipped **{cov.files_skipped_total}** "
        f"({cov.files_skipped_ignored} `.venv`/tests/vendored, "
        f"{cov.files_skipped_large} over size limit, {cov.files_capped} capped) | "
        f"Truncated **{cov.files_truncated}** file(s)"
        f"{' (README truncated)' if cov.readme_truncated else ''}"
        f"{' (Git tree truncated)' if cov.tree_truncated else ''}."
    )
    if cov.coverage_incomplete:
        st.warning(
            f"{coverage_summary}\n\n"
            "Coverage is incomplete due to file/size caps or truncation; missing claims "
            'are labeled **"Not found in checked files"**.'
        )
    else:
        st.info(coverage_summary)

    st.download_button(
        label="Download report",
        data=_format_markdown_report(report),
        file_name=f"larp-report-{report.owner}-{report.repo}.md",
        mime="text/markdown",
    )

    if report.claims:
        st.markdown("### Claim Breakdown")
        indexed_claims = list(enumerate(report.claims, start=1))
        tab_all, tab_found, tab_partial, tab_missing = st.tabs(
            [
                f"All ({len(report.claims)})",
                f"Found ({report.found_count})",
                f"Partial ({report.partial_count})",
                f"Missing ({report.missing_count})",
            ]
        )
        tab_groups = [
            (tab_all, indexed_claims, "No claims extracted."),
            (
                tab_found,
                [(i, c) for i, c in indexed_claims if c.status == "Found"],
                "No Found claims in this analysis.",
            ),
            (
                tab_partial,
                [(i, c) for i, c in indexed_claims if c.status == "Partial"],
                "No Partial claims in this analysis.",
            ),
            (
                tab_missing,
                [(i, c) for i, c in indexed_claims if c.status == "Missing"],
                "No Missing claims in this analysis.",
            ),
        ]
        for tab, items, empty_msg in tab_groups:
            with tab:
                if not items:
                    st.info(empty_msg)
                else:
                    for orig_idx, claim in items:
                        _render_claim_card(orig_idx, claim, report)


def _render_home_sections() -> None:
    """Render landing-page explainer sections when no live analysis results are displayed."""
    st.markdown("### How it works")
    steps_html = (
        '<div class="larp-steps-wrap larp-reveal larp-delay-1">'
        '<div class="larp-flow-line" aria-hidden="true"></div>'
        '<div class="larp-grid-4">'
        '<div class="larp-card">'
        '<div class="larp-step-num">Step 1 · →</div>'
        '<div class="larp-card-title">Fetch</div>'
        '<p class="larp-card-body">Reads the public Python repo\'s README and capped <code>.py</code> files via GitHub API, skipping <code>.venv</code>, tests, and vendored folders.</p>'
        "</div>"
        '<div class="larp-card">'
        '<div class="larp-step-num">Step 2 · →</div>'
        '<div class="larp-card-title">Extract claims</div>'
        '<p class="larp-card-body">Gemini extracts up to 5 concrete implementation claims from the README (stopping early if none exist).</p>'
        "</div>"
        '<div class="larp-card">'
        '<div class="larp-step-num">Step 3 · →</div>'
        '<div class="larp-card-title">Judge</div>'
        '<p class="larp-card-body">Gemini inspects line-numbered Python code and proposes <code>Found</code>, <code>Partial</code>, or <code>Missing</code> with file, line, and snippet.</p>'
        "</div>"
        '<div class="larp-card">'
        '<div class="larp-step-num">Step 4</div>'
        '<div class="larp-card-title">Verify lines</div>'
        '<p class="larp-card-body">Plain Python verifies each snippet exists at that exact line and rejects comments, docstrings, imports, or bare <code>def</code>/<code>class</code> lines.</p>'
        "</div>"
        "</div>"
        "</div>"
    )
    st.markdown(steps_html, unsafe_allow_html=True)

    st.markdown("### Verdict badges")
    verdicts_html = (
        '<div class="larp-grid-3 larp-reveal larp-delay-2">'
        '<div class="larp-card">'
        '<div style="margin-bottom: 0.45rem;"><span class="larp-badge larp-badge-found">Found</span></div>'
        '<p class="larp-card-body">Substantive Python code matching the claim is verified at the cited file and line number (weight <code>0</code> in LARP score).</p>'
        "</div>"
        '<div class="larp-card">'
        '<div style="margin-bottom: 0.45rem;"><span class="larp-badge larp-badge-partial">Partial</span></div>'
        '<p class="larp-card-body">Code implements only part of the feature, an unwired helper, or an unexecuted runtime-output claim (weight <code>0.5</code>).</p>'
        "</div>"
        '<div class="larp-card">'
        '<div style="margin-bottom: 0.45rem;"><span class="larp-badge larp-badge-missing">Missing</span></div>'
        '<p class="larp-card-body">No verified implementation exists in checked files, or cited evidence failed plain-code verification (weight <code>1.0</code>).</p>'
        "</div>"
        "</div>"
    )
    st.markdown(verdicts_html, unsafe_allow_html=True)

    st.markdown("### Example: larp-demo")
    example_html = (
        '<div class="larp-example-card larp-reveal larp-delay-3">'
        '<div class="larp-example-top">'
        "<div>"
        '<div class="larp-step-num">Illustrative example · Test repository</div>'
        '<div class="larp-card-title" style="margin-bottom: 0;">Example: larp-demo</div>'
        "</div>"
        '<div class="larp-example-score">50% LARP Score</div>'
        "</div>"
        '<div class="larp-pill-row">'
        '<span class="larp-badge larp-badge-found">2 Found</span>'
        '<span class="larp-badge larp-badge-partial">1 Partial</span>'
        '<span class="larp-badge larp-badge-missing">2 Missing</span>'
        "</div>"
        '<p class="larp-card-body">'
        "<code>soham5454/larp-demo</code> is a test repo with deliberately false claims: "
        "adding tasks and saving JSON are implemented (<strong>2 Found</strong>), "
        "<code>delete_task</code> exists as an uncalled function (<strong>1 Partial</strong>), "
        "and email reminders plus Google login are absent (<strong>2 Missing</strong>). "
        "Use <strong>Load larp-demo URL</strong> above to run it live."
        "</p>"
        "</div>"
    )
    st.markdown(example_html, unsafe_allow_html=True)

    st.markdown("### Limits")
    with st.container(border=True):
        st.markdown(
            "- **Code is read, not run:** Repositories are never cloned or executed; repo text is treated strictly as untrusted data.\n"
            "- **Verdicts are AI judgment:** Plain Python verifies that the cited file, line, and non-trivial snippet really exist; whether that code satisfies the claim is the AI's judgment.\n"
            "- **Python only & capped scope:** Public Python GitHub repos only, up to 5 README claims per run. Large repos may be only partly checked due to file and character caps.\n"
            "- **Errors never produce a score:** API or rate-limit failures show an error instead of a LARP score."
        )

    footer_html = (
        '<div class="larp-footer larp-reveal larp-delay-4">'
        "Built during <strong>Larpathon</strong> with Antigravity and AI assistance · "
        '<a href="https://github.com/soham5454/larp-detector" target="_blank" rel="noopener noreferrer">larp-detector on GitHub</a> · '
        '<a href="https://github.com/soham5454/larp-demo" target="_blank" rel="noopener noreferrer">larp-demo test repo</a>'
        "</div>"
    )
    st.markdown(footer_html, unsafe_allow_html=True)


def _render_header(header_slot: Any, *, show_hero: bool) -> None:
    with header_slot.container():
        if show_hero:
            hero_html = (
                '<div class="larp-hero larp-reveal">'
                '<div class="larp-hero-grid" aria-hidden="true"></div>'
                '<div class="larp-hero-glow" aria-hidden="true"></div>'
                '<div class="larp-hero-content">'
                '<div class="larp-title-row">'
                f"{_RADAR_SVG}"
                "<div>"
                '<div class="larp-hero-eyebrow">LARP Detector · Public Python Repo Auditor</div>'
                '<div class="larp-hero-tagline">Does the code back up the README?</div>'
                "</div>"
                "</div>"
                '<p class="larp-hero-desc">'
                "Paste a public Python GitHub repository URL to extract up to 5 README claims, "
                "verify cited code lines in plain Python, and calculate a LARP score."
                "</p>"
                "</div>"
                "</div>"
            )
            st.markdown(hero_html, unsafe_allow_html=True)
        else:
            compact_html = (
                '<div class="larp-title-row larp-reveal">'
                f"{_RADAR_SVG}"
                "<div>"
                '<h1 style="margin: 0; border-bottom: none; padding-bottom: 0;">LARP Detector</h1>'
                "</div>"
                "</div>"
            )
            st.markdown(compact_html, unsafe_allow_html=True)
            st.caption(
                "Check whether a public Python GitHub repo's README claims actually exist in its code."
            )


def _render_pipeline_status(
    pipeline_slot: Any,
    *,
    active_steps: set[int] | None = None,
    done_steps: set[int] | None = None,
    error_steps: set[int] | None = None,
) -> None:
    """Render the live 4-step pipeline bar reflecting actual execution stage."""
    active = active_steps or set()
    done = done_steps or set()
    errors = error_steps or set()
    steps = [
        (1, "Fetch"),
        (2, "Extract claims"),
        (3, "Judge"),
        (4, "Verify lines"),
    ]
    cards: list[str] = []
    for num, label in steps:
        if num in errors:
            cls, tag = "is-error", "Failed"
        elif num in done:
            cls, tag = "is-done", "Done"
        elif num in active:
            cls, tag = "is-active", "Running"
        else:
            cls, tag = "", "Queued"
        cards.append(
            f'<div class="larp-pipe-step {cls}">'
            f'<div style="font-size:0.72rem;opacity:0.85;">Step {num} · {tag}</div>'
            f'<div style="font-weight:700;">{html.escape(label)}</div>'
            "</div>"
        )
    pipeline_slot.markdown(
        f'<div class="larp-pipe-grid">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the LARP Detector Streamlit application."""
    st.set_page_config(
        page_title="LARP Detector",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_theme_css()

    gemini_key = get_config_value("GEMINI_API_KEY")
    github_token = get_config_value("GITHUB_TOKEN")
    gemini_model = get_config_value("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

    header_slot = st.empty()

    with st.form("analyze_form"):
        repo_url = st.text_input(
            "Public Python GitHub Repository URL",
            key="repo_url_input",
            placeholder="https://github.com/pallets/itsdangerous",
            help="Analyzes public Python repositories read-only via GitHub API. Never runs repo code.",
        )
        submitted = st.form_submit_button("Analyze", type="primary")

    st.button(
        "Load larp-demo URL",
        on_click=_fill_demo_repo,
        help=f"Fill in {DEMO_REPO_URL}",
    )

    with st.expander("Configuration & cache", expanded=False):
        st.write(f"**Gemini Model:** `{gemini_model}`")
        st.write(f"**GEMINI_API_KEY:** {'Configured' if gemini_key else 'Missing'}")
        st.write(
            f"**GITHUB_TOKEN:** {'Configured (5,000 req/hr)' if github_token else 'Not set (60 req/hr public limit)'}"
        )
        if st.button("Clear cached results"):
            st.cache_data.clear()
            st.session_state.pop("last_report", None)
            st.toast("Cleared cached repository analyses.")

    if submitted:
        st.session_state.pop("last_report", None)

        if not gemini_key:
            _render_header(header_slot, show_hero=False)
            st.error(
                "GEMINI_API_KEY is missing. Add it to your local `.env` or Streamlit Secrets before analyzing."
            )
            return

        try:
            owner, repo = parse_github_url(repo_url)
        except GitHubFetcherError as exc:
            _render_header(header_slot, show_hero=False)
            st.error(str(exc))
            return

        canonical_url = f"https://github.com/{owner}/{repo}"
        pipeline_slot = st.empty()
        done_steps: set[int] = set()
        current_step = 1

        with st.status(f"Analyzing {owner}/{repo}...", expanded=True) as status_box:
            try:
                _render_pipeline_status(pipeline_slot, active_steps={1}, done_steps=done_steps)
                status_box.write("1/3 Fetching README and Python source files via GitHub API...")
                snap_dict = cached_fetch_snapshot(canonical_url, github_token)
                snapshot = RepoSnapshot.model_validate(snap_dict)
                done_steps.add(1)

                current_step = 2
                _render_pipeline_status(pipeline_slot, active_steps={2, 3}, done_steps=done_steps)
                status_box.write(
                    f"2/3 Extracting README claims and inspecting {len(snapshot.files)} Python file(s) with Gemini (`{gemini_model}`)..."
                )
                judgment_dicts = cached_judge_claims(
                    canonical_url,
                    gemini_model,
                    snapshot.model_dump_json(),
                    gemini_key,
                )
                judgments = [ClaimJudgment.model_validate(item) for item in judgment_dicts]
                done_steps.update({2, 3})

                current_step = 4
                _render_pipeline_status(pipeline_slot, active_steps={4}, done_steps=done_steps)
                status_box.write("3/3 Verifying cited snippets in plain Python and computing LARP score...")
                report = verify_and_score_claims(
                    snapshot=snapshot,
                    judgments=judgments,
                    model_name=gemini_model,
                )
                done_steps.add(4)
                _render_pipeline_status(pipeline_slot, done_steps=done_steps)

                st.session_state["last_report"] = report.model_dump()
                status_box.update(
                    label=f"Analysis complete for {owner}/{repo}",
                    state="complete",
                    expanded=False,
                )
            except (GitHubFetcherError, GeminiAnalysisError) as exc:
                _render_header(header_slot, show_hero=False)
                _render_pipeline_status(
                    pipeline_slot,
                    done_steps=done_steps,
                    error_steps={current_step},
                )
                status_box.update(label="Analysis failed", state="error", expanded=True)
                st.error(str(exc))
                return
            except Exception as exc:  # noqa: BLE001
                _render_header(header_slot, show_hero=False)
                _render_pipeline_status(
                    pipeline_slot,
                    done_steps=done_steps,
                    error_steps={current_step},
                )
                status_box.update(label="Unexpected error", state="error", expanded=True)
                st.error(f"Unexpected error during analysis: {exc}")
                return

    last_report_dict = st.session_state.get("last_report")
    if isinstance(last_report_dict, dict):
        _render_header(header_slot, show_hero=False)
        _render_report(AnalysisReport.model_validate(last_report_dict))
    else:
        _render_header(header_slot, show_hero=True)
        _render_home_sections()


if __name__ == "__main__":
    main()
