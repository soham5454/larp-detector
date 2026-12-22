"""Streamlit frontend for LARP Detector."""

from __future__ import annotations

import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from src.github_client import GitHubClient, GitHubFetcherError, parse_github_url
from src.llm_analyzer import DEFAULT_GEMINI_MODEL, GeminiAnalysisError, GeminiAnalyzer
from src.models import AnalysisReport, ClaimJudgment, RepoSnapshot, VerifiedClaim
from src.verifier import verify_and_score_claims

DEMO_REPO_URL = "https://github.com/soham5454/larp-demo"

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


def _github_line_url(report: AnalysisReport, claim: VerifiedClaim) -> str | None:
    if not claim.file or not claim.line_number:
        return None
    return (
        f"https://github.com/{report.owner}/{report.repo}/blob/"
        f"{report.default_branch}/{claim.file}#L{claim.line_number}"
    )


def _render_status_badge(claim: VerifiedClaim) -> str:
    if claim.status == "Found":
        return ":green[**Found**]"
    if claim.status == "Partial":
        return ":orange[**Partial**]"
    return f":red[**{claim.display_status}**]"


def _render_claim_card(idx: int, claim: VerifiedClaim, report: AnalysisReport) -> None:
    with st.container(border=True):
        top_left, top_right = st.columns([5, 1])
        with top_left:
            st.markdown(f"**Claim {idx}:** {claim.claim}")
        with top_right:
            st.markdown(_render_status_badge(claim))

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

    col_score, col_total, col_found, col_partial, col_missing = st.columns(5)
    with col_score:
        score_text = (
            f"{report.larp_score * 100:.0f}%"
            if report.larp_score is not None
            else "N/A"
        )
        st.metric(
            "LARP Score",
            score_text,
            help="Higher means more unproven claims.",
        )
    with col_total:
        st.metric("Total Claims", report.total_claims)
    with col_found:
        st.metric("Found", report.found_count)
    with col_partial:
        st.metric("Partial", report.partial_count)
    with col_missing:
        st.metric(missing_metric_label, report.missing_count)

    if report.larp_score is not None:
        st.progress(min(max(report.larp_score, 0.0), 1.0))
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

    if report.claims:
        st.markdown("### Claim Breakdown")
        for idx, claim in enumerate(report.claims, start=1):
            _render_claim_card(idx, claim, report)


def main() -> None:
    """Render the LARP Detector Streamlit application."""
    st.set_page_config(
        page_title="LARP Detector",
        page_icon="🔍",
        layout="wide",
    )

    st.title("🔍 LARP Detector")
    st.caption(
        "Check whether a public Python GitHub repo's README claims actually exist in its code."
    )

    gemini_key = get_config_value("GEMINI_API_KEY")
    github_token = get_config_value("GITHUB_TOKEN")
    gemini_model = get_config_value("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

    with st.sidebar:
        st.header("Configuration")
        st.write(f"**Gemini Model:** `{gemini_model}`")
        st.write(f"**GEMINI_API_KEY:** {'Configured' if gemini_key else 'Missing'}")
        st.write(
            f"**GITHUB_TOKEN:** {'Configured (5,000 req/hr)' if github_token else 'Not set (60 req/hr public limit)'}"
        )
        st.divider()
        if st.button("Clear cached results", use_container_width=True):
            st.cache_data.clear()
            st.session_state.pop("last_report", None)
            st.toast("Cleared cached repository analyses.")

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

    if submitted:
        st.session_state.pop("last_report", None)

        if not gemini_key:
            st.error(
                "GEMINI_API_KEY is missing. Add it to your local `.env` or Streamlit Secrets before analyzing."
            )
            return

        try:
            owner, repo = parse_github_url(repo_url)
        except GitHubFetcherError as exc:
            st.error(str(exc))
            return

        canonical_url = f"https://github.com/{owner}/{repo}"

        with st.status(f"Analyzing {owner}/{repo}...", expanded=True) as status_box:
            try:
                status_box.write("1/3 Fetching README and Python source files via GitHub API...")
                snap_dict = cached_fetch_snapshot(canonical_url, github_token)
                snapshot = RepoSnapshot.model_validate(snap_dict)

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

                status_box.write("3/3 Verifying cited snippets in plain Python and computing LARP score...")
                report = verify_and_score_claims(
                    snapshot=snapshot,
                    judgments=judgments,
                    model_name=gemini_model,
                )
                st.session_state["last_report"] = report.model_dump()
                status_box.update(
                    label=f"Analysis complete for {owner}/{repo}",
                    state="complete",
                    expanded=False,
                )
            except (GitHubFetcherError, GeminiAnalysisError) as exc:
                status_box.update(label="Analysis failed", state="error", expanded=True)
                st.error(str(exc))
                return
            except Exception as exc:  # noqa: BLE001
                status_box.update(label="Unexpected error", state="error", expanded=True)
                st.error(f"Unexpected error during analysis: {exc}")
                return

    last_report_dict = st.session_state.get("last_report")
    if isinstance(last_report_dict, dict):
        _render_report(AnalysisReport.model_validate(last_report_dict))


if __name__ == "__main__":
    main()
