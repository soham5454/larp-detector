"""Streamlit AppTest suite for LARP Detector UI, caching, links, and error states."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

from src.github_client import GitHubClient
from src.llm_analyzer import (
    GeminiAnalyzer,
    GeminiInvalidResponseError,
    GeminiRateLimitError,
)
from src.models import ClaimJudgment, RepoFile, RepoSnapshot

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _fake_snapshot() -> RepoSnapshot:
    code = (
        "def verify_sig(token: str) -> bool:\n"
        "    return token.startswith('ok_')\n"
    )
    return RepoSnapshot(
        owner="acme",
        repo="demo",
        url="https://github.com/acme/demo",
        default_branch="main",
        primary_language="Python",
        readme_path="README.md",
        readme_content="# Demo\n- Verifies signatures.\n- Exports metrics.\n",
        files=[RepoFile(path="src/auth.py", content=code, size_bytes=len(code), line_count=2)],
        discovered_py_paths=["src/auth.py"],
        skipped_ignored_count=2,
        total_chars=len(code),
    )


def _patch_backends(monkeypatch, fetch_fn, analyze_fn) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(GitHubClient, "fetch_repository", fetch_fn)

    def fake_init(self, *, api_key="", model_name="gemini-helium", **kwargs):  # noqa: ARG001
        self.model_name = model_name

    monkeypatch.setattr(GeminiAnalyzer, "__init__", fake_init)
    monkeypatch.setattr(GeminiAnalyzer, "analyze", analyze_fn)


def test_app_renders_score_counts_coverage_links_and_caches_per_repo(monkeypatch) -> None:
    st.cache_data.clear()
    fetch_calls = 0
    gemini_calls = 0

    def fake_fetch(self, repo_url: str) -> RepoSnapshot:  # noqa: ARG001
        nonlocal fetch_calls
        fetch_calls += 1
        return _fake_snapshot()

    def fake_analyze(self, snapshot: RepoSnapshot) -> list[ClaimJudgment]:  # noqa: ARG001
        nonlocal gemini_calls
        gemini_calls += 1
        return [
            ClaimJudgment(
                claim="Verifies signatures",
                status="Found",
                file="src/auth.py",
                line_number=1,
                snippet="def verify_sig(token: str) -> bool:\n    return token.startswith('ok_')",
                reasoning="Implemented in verify_sig.",
            ),
            ClaimJudgment(
                claim="Exports metrics",
                status="Missing",
                reasoning="No metrics exporter found.",
            ),
        ]

    _patch_backends(monkeypatch, fake_fetch, fake_analyze)

    at = AppTest.from_file(APP_PATH).run()
    assert not at.exception

    at.text_input[0].set_value("https://github.com/acme/demo")
    at.button[0].click().run()
    assert not at.exception
    assert fetch_calls == 1
    assert gemini_calls == 1

    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Total Claims"] == "2"
    assert metric_values["Found"] == "1"
    assert metric_values["Missing"] == "1"

    md_text = "\n".join(m.value for m in at.markdown)
    assert '<div class="larp-score-hero' in md_text
    assert ">50%<" in md_text
    assert "larp-badge-found" in md_text
    assert "larp-badge-missing" in md_text
    assert "https://github.com/acme/demo/blob/main/src/auth.py#L1" in md_text

    caption_text = "\n".join(c.value for c in at.caption)
    assert "Higher means more unproven claims." in caption_text
    assert "line verified to exist; the verdict is the AI's judgment" in caption_text

    info_text = "\n".join(i.value for i in at.info)
    assert "Checked **1**" in info_text
    assert "Skipped **2**" in info_text
    assert "Truncated **0**" in info_text

    # Re-submitting same repo URL (even with trailing slash) uses cache and saves API calls
    at.text_input[0].set_value("https://github.com/acme/demo/")
    at.button[0].click().run()
    assert fetch_calls == 1
    assert gemini_calls == 1


def test_app_shows_error_and_no_score_on_gemini_failure(monkeypatch) -> None:
    st.cache_data.clear()

    def failing_analyze(self, snapshot: RepoSnapshot) -> list[ClaimJudgment]:  # noqa: ARG001
        raise GeminiRateLimitError("Gemini API rate limit exceeded (429).")

    _patch_backends(
        monkeypatch,
        lambda self, url: _fake_snapshot(),  # noqa: ARG005
        failing_analyze,
    )

    at = AppTest.from_file(APP_PATH).run()
    at.text_input[0].set_value("https://github.com/acme/demo")
    at.button[0].click().run()

    assert not at.exception
    assert len(at.error) == 1
    assert "429" in at.error[0].value
    assert len(at.metric) == 0
    assert not any('<div class="larp-score-hero' in m.value for m in at.markdown)


def test_app_shows_error_on_invalid_gemini_response_without_score(monkeypatch) -> None:
    st.cache_data.clear()

    def bad_json_analyze(self, snapshot: RepoSnapshot) -> list[ClaimJudgment]:  # noqa: ARG001
        raise GeminiInvalidResponseError("Gemini returned invalid JSON.")

    _patch_backends(
        monkeypatch,
        lambda self, url: _fake_snapshot(),  # noqa: ARG005
        bad_json_analyze,
    )

    at = AppTest.from_file(APP_PATH).run()
    at.text_input[0].set_value("https://github.com/acme/demo")
    at.button[0].click().run()

    assert not at.exception
    assert len(at.error) == 1
    assert "invalid JSON" in at.error[0].value
    assert len(at.metric) == 0
    assert not any('<div class="larp-score-hero' in m.value for m in at.markdown)


def test_app_handles_zero_claims_and_invalid_url(monkeypatch) -> None:
    st.cache_data.clear()
    _patch_backends(
        monkeypatch,
        lambda self, url: _fake_snapshot(),  # noqa: ARG005
        lambda self, snap: [],  # noqa: ARG005
    )

    at = AppTest.from_file(APP_PATH).run()
    at.text_input[0].set_value("https://gitlab.com/acme/demo")
    at.button[0].click().run()
    assert len(at.error) == 1
    assert "github.com" in at.error[0].value
    assert len(at.metric) == 0

    at.text_input[0].set_value("https://github.com/acme/demo")
    at.button[0].click().run()
    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Total Claims"] == "0"
    assert any(">N/A<" in m.value for m in at.markdown)


def test_demo_button_fills_larp_demo_url() -> None:
    at = AppTest.from_file(APP_PATH).run()
    demo_btn = next(b for b in at.button if b.label == "Load larp-demo URL")
    demo_btn.click().run()

    assert not at.exception
    assert at.text_input[0].value == "https://github.com/soham5454/larp-demo"


def test_app_renders_amber_badge_for_partial_claim(monkeypatch) -> None:
    st.cache_data.clear()
    _patch_backends(
        monkeypatch,
        lambda self, url: _fake_snapshot(),  # noqa: ARG005
        lambda self, snap: [  # noqa: ARG005
            ClaimJudgment(
                claim="Partial helper check",
                status="Partial",
                file="src/auth.py",
                line_number=1,
                snippet="def verify_sig(token: str) -> bool:\n    return token.startswith('ok_')",
                reasoning="Only basic prefix check implemented.",
            )
        ],
    )

    at = AppTest.from_file(APP_PATH).run()
    at.text_input[0].set_value("https://github.com/acme/demo")
    at.button[0].click().run()

    assert not at.exception
    md_text = "\n".join(m.value for m in at.markdown)
    assert "larp-badge-partial" in md_text
    assert ">50%<" in md_text


def test_home_sections_render_and_hide_when_real_results_shown(monkeypatch) -> None:
    st.cache_data.clear()
    _patch_backends(
        monkeypatch,
        lambda self, url: _fake_snapshot(),  # noqa: ARG005
        lambda self, snap: [  # noqa: ARG005
            ClaimJudgment(
                claim="Verifies signatures",
                status="Found",
                file="src/auth.py",
                line_number=1,
                snippet="def verify_sig(token: str) -> bool:\n    return token.startswith('ok_')",
                reasoning="Implemented in verify_sig.",
            )
        ],
    )

    at = AppTest.from_file(APP_PATH).run()
    assert not at.exception
    assert len(at.expander) == 1
    assert at.expander[0].label == "Configuration & cache"
    assert at.expander[0].proto.expanded is False

    home_md = "\n".join(m.value for m in at.markdown)
    assert "Does the code back up the README?" in home_md
    assert "Fetch" in home_md
    assert "Extract claims" in home_md
    assert "Judge" in home_md
    assert "Verify lines" in home_md
    assert "Example: larp-demo" in home_md
    assert "2 Found" in home_md
    assert "1 Partial" in home_md
    assert "2 Missing" in home_md
    assert "50% LARP Score" in home_md
    assert "Limits" in home_md
    assert "https://github.com/soham5454/larp-detector" in home_md
    assert "https://github.com/soham5454/larp-demo" in home_md
    assert "larp-hero-grid" in home_md
    assert "larp-hero-glow" in home_md
    assert "larp-radar-svg" in home_md
    assert "larp-flow-line" in home_md
    assert "prefers-reduced-motion" in home_md
    assert "<script" not in home_md.lower()

    # Submit a real analysis and verify home sections hide immediately
    at.text_input[0].set_value("https://github.com/acme/demo")
    at.button[0].click().run()
    assert not at.exception

    results_md = "\n".join(m.value for m in at.markdown)
    assert '<div class="larp-score-hero' in results_md
    assert "larp-ring-svg" in results_md
    assert "larp-ring-progress" in results_md
    assert "larp-radar-svg" in results_md
    assert "Does the code back up the README?" not in results_md
    assert "Example: larp-demo" not in results_md
    assert "### How it works" not in results_md
    assert "### Limits" not in results_md


def test_final_ui_pipeline_bar_tabs_and_markdown_download(monkeypatch) -> None:
    import app as app_module

    st.cache_data.clear()
    _patch_backends(
        monkeypatch,
        lambda self, url: _fake_snapshot(),  # noqa: ARG005
        lambda self, snap: [  # noqa: ARG005
            ClaimJudgment(
                claim="Verifies signatures",
                status="Found",
                file="src/auth.py",
                line_number=1,
                snippet="def verify_sig(token: str) -> bool:\n    return token.startswith('ok_')",
                reasoning="Implemented in verify_sig.",
            ),
            ClaimJudgment(
                claim="Partial rate limiter",
                status="Partial",
                file="src/auth.py",
                line_number=1,
                snippet="def verify_sig(token: str) -> bool:\n    return token.startswith('ok_')",
                reasoning="Only stubbed check.",
            ),
            ClaimJudgment(
                claim="Exports Prometheus metrics",
                status="Missing",
                reasoning="Not present.",
            ),
        ],
    )

    at = AppTest.from_file(APP_PATH).run()
    at.text_input[0].set_value("https://github.com/acme/demo")
    at.button[0].click().run()
    assert not at.exception

    results_md = "\n".join(m.value for m in at.markdown)
    assert "larp-pipe-grid" in results_md
    assert "larpCountReveal" in results_md
    assert "larpBarGrow" in results_md
    assert "larp-dist-bar" in results_md
    assert "larp-dist-seg-found" in results_md
    assert "larp-dist-seg-partial" in results_md
    assert "larp-dist-seg-missing" in results_md
    assert "<script" not in results_md.lower()

    assert len(at.tabs) == 4
    assert [t.label for t in at.tabs] == [
        "All (3)",
        "Found (1)",
        "Partial (1)",
        "Missing (1)",
    ]

    download_buttons = at.get("download_button")
    assert len(download_buttons) == 1
    assert download_buttons[0].label == "Download report"

    # Also test _format_markdown_report directly
    from src.verifier import verify_and_score_claims

    report = verify_and_score_claims(
        _fake_snapshot(),
        [
            ClaimJudgment(
                claim="Verifies signatures",
                status="Found",
                file="src/auth.py",
                line_number=1,
                snippet="def verify_sig(token: str) -> bool:\n    return token.startswith('ok_')",
                reasoning="Implemented in verify_sig.",
            )
        ],
        model_name="gemini-helium",
    )
    md_report = app_module._format_markdown_report(report)
    assert "# LARP Detector Report: acme/demo" in md_report
    assert "**LARP Score:** **0%**" in md_report
    assert "https://github.com/acme/demo/blob/main/src/auth.py#L1" in md_report
    assert "line verified to exist; the verdict is the AI's judgment" in md_report




