"""Data models for fetched GitHub repositories, claim verification, and LARP reports."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ClaimStatus = Literal["Found", "Partial", "Missing"]


class RepoFile(BaseModel):
    """Plain-text representation of a single Python source file fetched via GitHub API."""

    path: str
    content: str
    size_bytes: int
    line_count: int
    truncated: bool = False

    def numbered_content(self) -> str:
        """Return file contents formatted with 1-based line numbers for LLM inspection."""
        lines = self.content.splitlines()
        return "\n".join(f"{idx}: {line}" for idx, line in enumerate(lines, start=1))


class RepoSnapshot(BaseModel):
    """Read-only snapshot of a public Python repository fetched from GitHub."""

    owner: str
    repo: str
    url: str
    default_branch: str
    primary_language: str | None = None
    readme_path: str
    readme_content: str
    readme_truncated: bool = False
    files: list[RepoFile] = Field(default_factory=list)
    discovered_py_paths: list[str] = Field(default_factory=list)
    skipped_ignored_count: int = 0
    skipped_large_count: int = 0
    capped_files_count: int = 0
    total_chars: int = 0
    tree_truncated: bool = False


class ClaimJudgment(BaseModel):
    """Claim and candidate code evidence proposed by the LLM before deterministic verification."""

    claim: str
    status: ClaimStatus
    file: str | None = None
    line_number: int | None = None
    snippet: str | None = None
    reasoning: str = ""


class VerifiedClaim(BaseModel):
    """Claim after deterministic plain-code verification against fetched source files."""

    claim: str
    status: ClaimStatus
    display_status: str
    original_status: ClaimStatus
    file: str | None = None
    line_number: int | None = None
    snippet: str | None = None
    reasoning: str = ""
    evidence_verified: bool = False
    downgraded: bool = False
    verification_note: str = ""


class CoverageStats(BaseModel):
    """Summary of how many repository files were checked, skipped, or truncated."""

    files_checked: int
    files_discovered: int
    files_skipped_ignored: int
    files_skipped_large: int
    files_capped: int
    files_truncated: int
    readme_truncated: bool
    tree_truncated: bool
    total_chars_sent: int
    coverage_incomplete: bool

    @property
    def files_skipped_total(self) -> int:
        """Total Python files excluded or deferred across ignore rules, size caps, and file caps."""
        return self.files_skipped_ignored + self.files_skipped_large + self.files_capped


class AnalysisReport(BaseModel):
    """Final verified LARP Detector output for a public Python repository."""

    repo_url: str
    owner: str
    repo: str
    default_branch: str
    readme_path: str
    model_name: str
    claims: list[VerifiedClaim] = Field(default_factory=list)
    total_claims: int = 0
    found_count: int = 0
    partial_count: int = 0
    missing_count: int = 0
    larp_score: float | None = None
    coverage: CoverageStats
