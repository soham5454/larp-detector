"""Read-only GitHub REST API client for public Python repositories."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import PurePosixPath
import re
from typing import Any
from urllib.parse import urlparse

import requests

from src.models import RepoFile, RepoSnapshot

GITHUB_API_BASE = "https://api.github.com"

IGNORED_DIRS = frozenset(
    {
        # Virtual environments
        ".venv",
        "venv",
        "env",
        ".env",
        "virtualenv",
        ".virtualenv",
        ".conda",
        "conda-env",
        ".tox",
        ".nox",
        # Test directories
        "test",
        "tests",
        "testing",
        "__tests__",
        "unit_tests",
        "integration_tests",
        "e2e",
        "e2e_tests",
        "testdata",
        "fixtures",
        # Vendored / third-party / build / VCS directories
        "vendor",
        "_vendor",
        "vendored",
        "_vendored",
        "third_party",
        "third-party",
        "3rdparty",
        "external",
        "extern",
        "deps",
        "node_modules",
        "bower_components",
        "site-packages",
        "dist-packages",
        "build",
        "dist",
        ".eggs",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".git",
        ".hg",
        ".svn",
    }
)

IGNORED_DIR_SUFFIXES = (".egg-info",)
LOWER_PRIORITY_DIRS = frozenset({"scripts", "script", "examples", "example", "docs", "doc", "benchmarks", "benchmark"})
ENTRYPOINT_NAMES = frozenset({"main.py", "app.py", "cli.py", "server.py", "api.py", "core.py", "run.py", "__main__.py"})

OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
REPO_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class GitHubFetcherError(Exception):
    """Base error raised when fetching or validating a GitHub repository."""


class InvalidGitHubURLError(GitHubFetcherError):
    """Raised when the provided URL is not a valid GitHub repository URL."""


class RepoNotFoundOrPrivateError(GitHubFetcherError):
    """Raised when the repository does not exist or is private."""


class NonPythonRepoError(GitHubFetcherError):
    """Raised when the repository is not a Python repository or has no Python source files."""


class MissingReadmeError(GitHubFetcherError):
    """Raised when the repository has no readable README."""


class GitHubRateLimitError(GitHubFetcherError):
    """Raised when GitHub API rate limits are exceeded."""


class GitHubAPIError(GitHubFetcherError):
    """Raised for unexpected GitHub API or network failures."""


@dataclass(frozen=True)
class FetchCaps:
    """Limits applied when fetching README and Python source files."""

    max_files: int = 20
    max_total_chars: int = 100_000
    max_file_bytes: int = 100_000
    max_file_chars: int = 15_000
    max_readme_chars: int = 20_000
    request_timeout_s: int = 15


def parse_github_url(raw_url: str) -> tuple[str, str]:
    """Parse and validate a public github.com repository URL into (owner, repo)."""
    url = raw_url.strip()
    if not url:
        raise InvalidGitHubURLError("Please enter a GitHub repository URL.")

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise InvalidGitHubURLError(
            "Invalid URL scheme. Use https://github.com/<owner>/<repo>."
        )

    host = (parsed.netloc or "").lower()
    if host not in {"github.com", "www.github.com"}:
        raise InvalidGitHubURLError(
            f"Unsupported host '{parsed.netloc}'. Only public github.com repositories are supported."
        )

    if parsed.query or parsed.fragment:
        raise InvalidGitHubURLError(
            "Please provide the clean repository URL without query parameters or fragments."
        )

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) != 2:
        raise InvalidGitHubURLError(
            "Expected a repository root URL like https://github.com/<owner>/<repo>."
        )

    owner, repo = parts
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not OWNER_RE.match(owner) or not repo or repo in {".", ".."} or not REPO_RE.match(repo):
        raise InvalidGitHubURLError(
            f"Invalid GitHub owner or repository name in URL: {raw_url}"
        )

    return owner, repo


def should_skip_python_path(path: str) -> bool:
    """Return True if a repository file path belongs to .venv, tests, or vendored/build dirs."""
    posix = PurePosixPath(path)
    parts = [part.lower() for part in posix.parts]
    if not parts:
        return True

    filename = parts[-1]
    if not filename.endswith(".py"):
        return True

    for directory in parts[:-1]:
        if directory in IGNORED_DIRS or directory.endswith(IGNORED_DIR_SUFFIXES):
            return True

    if filename == "conftest.py" or filename.startswith("test_") or filename.endswith("_test.py"):
        return True

    return False


def rank_python_path(path: str, repo_name: str) -> tuple[int, int, str]:
    """Sort key that prioritizes core source modules before auxiliary scripts/examples."""
    posix = PurePosixPath(path)
    parts = [part.lower() for part in posix.parts]
    filename = parts[-1]
    dirs = parts[:-1]
    repo_slug = repo_name.lower().replace("-", "_")

    if any(d in LOWER_PRIORITY_DIRS for d in dirs) or filename == "setup.py":
        bucket = 2
    elif (
        (dirs and dirs[0] in {"src", repo_slug, "app", "core"})
        or filename in ENTRYPOINT_NAMES
        or len(parts) == 1
    ):
        bucket = 0
    else:
        bucket = 1

    return (bucket, len(parts), path.lower())


def truncate_on_line_boundary(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate text cleanly at or before max_chars without splitting lines mid-way if avoidable."""
    if len(text) <= max_chars:
        return text, False

    clipped = text[:max_chars]
    last_newline = clipped.rfind("\n")
    if last_newline > max_chars // 2:
        clipped = clipped[:last_newline]
    return clipped, True


def _decode_github_base64(content: str) -> str:
    """Decode GitHub API base64 payload into UTF-8 text safely."""
    raw_bytes = base64.b64decode(content.encode("ascii"), validate=False)
    return raw_bytes.decode("utf-8", errors="replace")


def _format_rate_limit_message(response: requests.Response, has_token: bool) -> str:
    """Build a clear error message explaining rate limits and reset time."""
    reset_raw = response.headers.get("X-RateLimit-Reset")
    reset_note = ""
    if reset_raw and reset_raw.isdigit():
        reset_dt = datetime.fromtimestamp(int(reset_raw), tz=timezone.utc)
        reset_note = f" Resets at {reset_dt.strftime('%Y-%m-%d %H:%M:%S UTC')}."

    token_hint = (
        ""
        if has_token
        else " Set GITHUB_TOKEN in your environment or Streamlit secrets to raise the limit from 60 to 5,000 req/hr."
    )
    return f"GitHub API rate limit exceeded.{reset_note}{token_hint}"


class GitHubClient:
    """Read-only GitHub REST API client for fetching public Python repositories."""

    def __init__(
        self,
        token: str | None = None,
        caps: FetchCaps | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self._token = (token or "").strip() or None
        self.caps = caps or FetchCaps()
        self._session = session or requests.Session()
        self._session.headers.update(
            {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "larp-detector",
            }
        )
        if self._token:
            self._session.headers["Authorization"] = f"Bearer {self._token}"

    def _get_json(self, endpoint: str, *, allow_404: bool = False) -> dict[str, Any] | None:
        """Perform a GET request against GitHub REST API and raise structured errors."""
        url = f"{GITHUB_API_BASE}{endpoint}"
        try:
            response = self._session.get(url, timeout=self.caps.request_timeout_s)
        except requests.RequestException as exc:
            raise GitHubAPIError(f"Network error contacting GitHub API: {exc}") from exc

        if response.status_code == 404 and allow_404:
            return None

        if response.status_code == 404:
            raise RepoNotFoundOrPrivateError(
                "Repository was not found or is private. Only public GitHub repositories are supported."
            )

        if response.status_code == 429 or (
            response.status_code == 403 and self._is_rate_limited(response)
        ):
            raise GitHubRateLimitError(
                _format_rate_limit_message(response, has_token=self._token is not None)
            )

        if response.status_code == 403:
            raise GitHubAPIError(
                f"GitHub API access forbidden ({response.status_code}): {self._extract_message(response)}"
            )

        if response.status_code == 409:
            raise NonPythonRepoError("Repository appears to be empty (no commits yet).")

        if not response.ok:
            raise GitHubAPIError(
                f"GitHub API error ({response.status_code}): {self._extract_message(response)}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise GitHubAPIError("GitHub API returned invalid JSON.") from exc

        if not isinstance(payload, dict):
            raise GitHubAPIError("Unexpected JSON payload returned by GitHub API.")
        return payload

    @staticmethod
    def _extract_message(response: requests.Response) -> str:
        try:
            data = response.json()
            if isinstance(data, dict) and "message" in data:
                return str(data["message"])
        except ValueError:
            pass
        return response.text[:200] or "Unknown error"

    @classmethod
    def _is_rate_limited(cls, response: requests.Response) -> bool:
        if response.headers.get("X-RateLimit-Remaining") == "0":
            return True
        msg = cls._extract_message(response).lower()
        return "rate limit" in msg

    def fetch_repository(self, repo_url: str) -> RepoSnapshot:
        """Validate a public Python GitHub repo and fetch its README and capped .py files."""
        owner, repo = parse_github_url(repo_url)
        repo_meta = self._get_json(f"/repos/{owner}/{repo}")
        assert repo_meta is not None

        if repo_meta.get("private"):
            raise RepoNotFoundOrPrivateError(
                f"Repository '{owner}/{repo}' is private. Only public repositories are supported."
            )

        primary_language = repo_meta.get("language")
        if primary_language is not None and str(primary_language).lower() != "python":
            raise NonPythonRepoError(
                f"Repository '{owner}/{repo}' has primary language '{primary_language}'. "
                "Only Python repositories are supported."
            )

        if primary_language is None:
            languages_data = self._get_json(f"/repos/{owner}/{repo}/languages") or {}
            if "Python" not in languages_data:
                raise NonPythonRepoError(
                    f"Repository '{owner}/{repo}' does not appear to contain Python code."
                )

        default_branch = str(repo_meta.get("default_branch") or "main")

        readme_data = self._get_json(f"/repos/{owner}/{repo}/readme", allow_404=True)
        if readme_data is None:
            raise MissingReadmeError(
                f"Repository '{owner}/{repo}' does not have a README file."
            )

        readme_raw = self._read_content_payload(readme_data, owner=owner, repo=repo)
        if not readme_raw.strip():
            raise MissingReadmeError(
                f"Repository '{owner}/{repo}' has an empty README file."
            )
        readme_text, readme_truncated = truncate_on_line_boundary(
            readme_raw, self.caps.max_readme_chars
        )
        readme_path = str(readme_data.get("path") or "README.md")

        tree_data = self._get_json(
            f"/repos/{owner}/{repo}/git/trees/{default_branch}?recursive=1"
        )
        assert tree_data is not None

        tree_items = tree_data.get("tree") or []
        tree_truncated = bool(tree_data.get("truncated", False))

        candidate_entries: list[dict[str, Any]] = []
        skipped_ignored_count = 0
        skipped_large_count = 0

        for item in tree_items:
            if item.get("type") != "blob":
                continue
            path = str(item.get("path") or "")
            if not path.endswith(".py"):
                continue
            if should_skip_python_path(path):
                skipped_ignored_count += 1
                continue

            size_bytes = int(item.get("size") or 0)
            if size_bytes == 0:
                continue
            if size_bytes > self.caps.max_file_bytes:
                skipped_large_count += 1
                continue

            candidate_entries.append(item)

        if not candidate_entries:
            raise NonPythonRepoError(
                f"No usable Python source files found in '{owner}/{repo}' "
                "(after skipping .venv, tests, and vendored folders)."
            )

        candidate_entries.sort(key=lambda entry: rank_python_path(str(entry["path"]), repo))
        discovered_py_paths = [str(entry["path"]) for entry in candidate_entries]

        fetched_files: list[RepoFile] = []
        total_chars = 0

        for entry in candidate_entries:
            if len(fetched_files) >= self.caps.max_files:
                break
            remaining_budget = self.caps.max_total_chars - total_chars
            if remaining_budget <= 0:
                break

            path = str(entry["path"])
            sha = str(entry.get("sha") or "")
            size_bytes = int(entry.get("size") or 0)
            if not sha:
                continue

            blob_data = self._get_json(f"/repos/{owner}/{repo}/git/blobs/{sha}")
            assert blob_data is not None
            raw_code = self._read_content_payload(blob_data)
            if not raw_code.strip():
                continue

            per_file_cap = min(self.caps.max_file_chars, remaining_budget)
            clipped_code, was_truncated = truncate_on_line_boundary(raw_code, per_file_cap)
            if not clipped_code:
                continue

            fetched_files.append(
                RepoFile(
                    path=path,
                    content=clipped_code,
                    size_bytes=size_bytes,
                    line_count=len(clipped_code.splitlines()),
                    truncated=was_truncated,
                )
            )
            total_chars += len(clipped_code)

        if not fetched_files:
            raise NonPythonRepoError(
                f"No non-empty Python source files could be loaded from '{owner}/{repo}'."
            )

        return RepoSnapshot(
            owner=owner,
            repo=repo,
            url=f"https://github.com/{owner}/{repo}",
            default_branch=default_branch,
            primary_language=primary_language,
            readme_path=readme_path,
            readme_content=readme_text,
            readme_truncated=readme_truncated,
            files=fetched_files,
            discovered_py_paths=discovered_py_paths,
            skipped_ignored_count=skipped_ignored_count,
            skipped_large_count=skipped_large_count,
            capped_files_count=max(0, len(candidate_entries) - len(fetched_files)),
            total_chars=total_chars,
            tree_truncated=tree_truncated,
        )

    def _read_content_payload(self, payload: dict[str, Any], *, owner: str = "", repo: str = "") -> str:
        """Read base64-encoded file/blob content from GitHub API JSON payload."""
        content = payload.get("content")
        encoding = payload.get("encoding")
        size = int(payload.get("size") or 0)

        if isinstance(content, str):
            if content:
                return _decode_github_base64(content) if encoding == "base64" else content
            if size == 0:
                return ""

        sha = payload.get("sha")
        if owner and repo and isinstance(sha, str) and sha:
            blob = self._get_json(f"/repos/{owner}/{repo}/git/blobs/{sha}")
            if blob is not None:
                return self._read_content_payload(blob)

        raise GitHubAPIError("GitHub API payload did not include readable text content.")
