"""Data models for fetched GitHub repositories and analysis results."""

from __future__ import annotations

from pydantic import BaseModel, Field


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
