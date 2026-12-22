"""Unit tests for GitHub URL validation, path filtering, caps, and error handling."""

from __future__ import annotations

import base64
from typing import Any

import pytest

from src.github_client import (
    FetchCaps,
    GitHubClient,
    GitHubRateLimitError,
    InvalidGitHubURLError,
    MissingReadmeError,
    NonPythonRepoError,
    RepoNotFoundOrPrivateError,
    parse_github_url,
    should_skip_python_path,
)


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


class FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        json_data: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.headers = headers or {}
        self.text = text

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300

    def json(self) -> dict[str, Any]:
        if self._json_data is None:
            raise ValueError("No JSON payload")
        return self._json_data


class FakeSession:
    def __init__(self, routes: dict[str, FakeResponse]) -> None:
        self.routes = routes
        self.headers: dict[str, str] = {}
        self.calls: list[str] = []

    def get(self, url: str, timeout: int = 15) -> FakeResponse:  # noqa: ARG002
        self.calls.append(url)
        endpoint = url.removeprefix("https://api.github.com")
        if endpoint not in self.routes:
            return FakeResponse(status_code=404, json_data={"message": "Not Found"})
        return self.routes[endpoint]


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.com/psf/requests", ("psf", "requests")),
        ("https://github.com/psf/requests/", ("psf", "requests")),
        ("https://github.com/psf/requests.git", ("psf", "requests")),
        ("https://www.github.com/pallets/flask", ("pallets", "flask")),
    ],
)
def test_parse_github_url_valid(url: str, expected: tuple[str, str]) -> None:
    assert parse_github_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "github.com/psf/requests",
        "ftp://github.com/psf/requests",
        "https://gitlab.com/psf/requests",
        "https://github.com/psf",
        "https://github.com/psf/requests/issues/1",
        "https://github.com/psf/requests?tab=readme",
        "https://github.com/psf/requests#section",
        "https://github.com/-bad/repo",
    ],
)
def test_parse_github_url_invalid(url: str) -> None:
    with pytest.raises(InvalidGitHubURLError):
        parse_github_url(url)


def test_should_skip_python_path() -> None:
    assert should_skip_python_path(".venv/lib/python3.10/site-packages/pkg.py")
    assert should_skip_python_path("venv/scripts/helper.py")
    assert should_skip_python_path("tests/test_core.py")
    assert should_skip_python_path("src/testing/mock_server.py")
    assert should_skip_python_path("vendor/dep/mod.py")
    assert should_skip_python_path("pkg/_vendor/urllib3/util.py")
    assert should_skip_python_path("third_party/tool.py")
    assert should_skip_python_path("node_modules/x/build.py")
    assert should_skip_python_path("test_standalone.py")
    assert should_skip_python_path("api_test.py")
    assert should_skip_python_path("conftest.py")
    assert should_skip_python_path("README.md")

    assert not should_skip_python_path("app.py")
    assert not should_skip_python_path("src/detector/core.py")
    assert not should_skip_python_path("scripts/sync.py")


def test_fetch_repository_filters_and_enforces_caps() -> None:
    readme_text = "# Demo\nSupports async pipelines.\n" + ("x" * 200)
    core_code = "def run():\n    return 42\n"
    cli_code = "def main():\n    print('hi')\n"
    extra_code = "def unused():\n    pass\n"

    session = FakeSession(
        {
            "/repos/acme/demo": FakeResponse(
                json_data={
                    "private": False,
                    "language": "Python",
                    "default_branch": "main",
                }
            ),
            "/repos/acme/demo/readme": FakeResponse(
                json_data={
                    "path": "README.md",
                    "encoding": "base64",
                    "content": _b64(readme_text),
                    "size": len(readme_text),
                }
            ),
            "/repos/acme/demo/git/trees/main?recursive=1": FakeResponse(
                json_data={
                    "truncated": False,
                    "tree": [
                        {"type": "blob", "path": ".venv/site.py", "sha": "s0", "size": 20},
                        {"type": "blob", "path": "tests/test_run.py", "sha": "s1", "size": 20},
                        {"type": "blob", "path": "vendor/lib.py", "sha": "s2", "size": 20},
                        {"type": "blob", "path": "src/generated.py", "sha": "s3", "size": 5000},
                        {"type": "blob", "path": "scripts/extra.py", "sha": "s4", "size": len(extra_code)},
                        {"type": "blob", "path": "src/core.py", "sha": "s5", "size": len(core_code)},
                        {"type": "blob", "path": "cli.py", "sha": "s6", "size": len(cli_code)},
                    ],
                }
            ),
            "/repos/acme/demo/git/blobs/s5": FakeResponse(
                json_data={"encoding": "base64", "content": _b64(core_code), "size": len(core_code)}
            ),
            "/repos/acme/demo/git/blobs/s6": FakeResponse(
                json_data={"encoding": "base64", "content": _b64(cli_code), "size": len(cli_code)}
            ),
            "/repos/acme/demo/git/blobs/s4": FakeResponse(
                json_data={"encoding": "base64", "content": _b64(extra_code), "size": len(extra_code)}
            ),
        }
    )

    caps = FetchCaps(
        max_files=2,
        max_total_chars=200,
        max_file_bytes=1000,
        max_file_chars=100,
        max_readme_chars=40,
    )
    client = GitHubClient(caps=caps, session=session)  # type: ignore[arg-type]
    snap = client.fetch_repository("https://github.com/acme/demo")

    assert snap.owner == "acme"
    assert snap.repo == "demo"
    assert snap.readme_truncated is True
    assert len(snap.readme_content) <= 40
    assert snap.skipped_ignored_count == 3
    assert snap.skipped_large_count == 1
    assert snap.capped_files_count == 1
    assert [f.path for f in snap.files] == ["cli.py", "src/core.py"]
    assert snap.files[1].numbered_content() == "1: def run():\n2:     return 42"


def test_fetch_repository_rejects_non_python_repo() -> None:
    session = FakeSession(
        {
            "/repos/acme/web": FakeResponse(
                json_data={"private": False, "language": "TypeScript", "default_branch": "main"}
            )
        }
    )
    client = GitHubClient(session=session)  # type: ignore[arg-type]
    with pytest.raises(NonPythonRepoError, match="TypeScript"):
        client.fetch_repository("https://github.com/acme/web")


def test_fetch_repository_rejects_missing_readme() -> None:
    session = FakeSession(
        {
            "/repos/acme/noreadme": FakeResponse(
                json_data={"private": False, "language": "Python", "default_branch": "main"}
            )
        }
    )
    client = GitHubClient(session=session)  # type: ignore[arg-type]
    with pytest.raises(MissingReadmeError, match="does not have a README"):
        client.fetch_repository("https://github.com/acme/noreadme")


def test_fetch_repository_reports_not_found_or_private() -> None:
    session = FakeSession({})
    client = GitHubClient(session=session)  # type: ignore[arg-type]
    with pytest.raises(RepoNotFoundOrPrivateError):
        client.fetch_repository("https://github.com/acme/secret")


def test_fetch_repository_reports_rate_limit() -> None:
    session = FakeSession(
        {
            "/repos/acme/demo": FakeResponse(
                status_code=403,
                json_data={"message": "API rate limit exceeded"},
                headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1766400000"},
            )
        }
    )
    client = GitHubClient(session=session)  # type: ignore[arg-type]
    with pytest.raises(GitHubRateLimitError, match="GITHUB_TOKEN"):
        client.fetch_repository("https://github.com/acme/demo")


def test_default_per_file_cap_avoids_normal_file_truncation_while_keeping_total_cap() -> None:
    normal_file_code = "\n".join(f"val_{i} = {i}" for i in range(1800))  # ~21k chars
    assert 15_000 < len(normal_file_code) < FetchCaps().max_file_chars

    session = FakeSession(
        {
            "/repos/acme/normal": FakeResponse(
                json_data={"private": False, "language": "Python", "default_branch": "main"}
            ),
            "/repos/acme/normal/readme": FakeResponse(
                json_data={
                    "path": "README.md",
                    "encoding": "base64",
                    "content": _b64("# Normal\n- Runs stuff.\n"),
                    "size": 24,
                }
            ),
            "/repos/acme/normal/git/trees/main?recursive=1": FakeResponse(
                json_data={
                    "truncated": False,
                    "tree": [
                        {"type": "blob", "path": "src/a.py", "sha": "a1", "size": len(normal_file_code)},
                        {"type": "blob", "path": "src/b.py", "sha": "b1", "size": len(normal_file_code)},
                        {"type": "blob", "path": "src/c.py", "sha": "c1", "size": len(normal_file_code)},
                        {"type": "blob", "path": "src/d.py", "sha": "d1", "size": len(normal_file_code)},
                        {"type": "blob", "path": "src/e.py", "sha": "e1", "size": len(normal_file_code)},
                        {"type": "blob", "path": "src/f.py", "sha": "f1", "size": len(normal_file_code)},
                    ],
                }
            ),
            "/repos/acme/normal/git/blobs/a1": FakeResponse(
                json_data={"encoding": "base64", "content": _b64(normal_file_code), "size": len(normal_file_code)}
            ),
            "/repos/acme/normal/git/blobs/b1": FakeResponse(
                json_data={"encoding": "base64", "content": _b64(normal_file_code), "size": len(normal_file_code)}
            ),
            "/repos/acme/normal/git/blobs/c1": FakeResponse(
                json_data={"encoding": "base64", "content": _b64(normal_file_code), "size": len(normal_file_code)}
            ),
            "/repos/acme/normal/git/blobs/d1": FakeResponse(
                json_data={"encoding": "base64", "content": _b64(normal_file_code), "size": len(normal_file_code)}
            ),
            "/repos/acme/normal/git/blobs/e1": FakeResponse(
                json_data={"encoding": "base64", "content": _b64(normal_file_code), "size": len(normal_file_code)}
            ),
            "/repos/acme/normal/git/blobs/f1": FakeResponse(
                json_data={"encoding": "base64", "content": _b64(normal_file_code), "size": len(normal_file_code)}
            ),
        }
    )

    client = GitHubClient(session=session)  # type: ignore[arg-type]
    snap = client.fetch_repository("https://github.com/acme/normal")

    assert snap.files[0].truncated is False
    assert len(snap.files[0].content) == len(normal_file_code)
    assert snap.total_chars <= FetchCaps().max_total_chars
    assert snap.capped_files_count >= 1

