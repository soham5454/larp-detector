"""End-to-end LARP Detector orchestration pipeline."""

from __future__ import annotations

from src.github_client import FetchCaps, GitHubClient
from src.llm_analyzer import DEFAULT_GEMINI_MODEL, GeminiAnalyzer
from src.models import AnalysisReport
from src.verifier import verify_and_score_claims


def analyze_repository(
    repo_url: str,
    *,
    gemini_api_key: str = "",
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    github_token: str = "",
    fetch_caps: FetchCaps | None = None,
    github_client: GitHubClient | None = None,
    analyzer: GeminiAnalyzer | None = None,
) -> AnalysisReport:
    """Fetch a public Python repo, extract & judge README claims with Gemini, verify in code, and score."""
    client = github_client or GitHubClient(token=github_token, caps=fetch_caps)
    llm = analyzer or GeminiAnalyzer(api_key=gemini_api_key, model_name=gemini_model)

    snapshot = client.fetch_repository(repo_url)
    judgments = llm.analyze(snapshot)
    return verify_and_score_claims(
        snapshot=snapshot,
        judgments=judgments,
        model_name=llm.model_name,
    )
