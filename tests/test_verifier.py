"""Unit tests for deterministic snippet verification, non-proof filtering, coverage labels, and LARP scoring."""

from __future__ import annotations

from src.models import ClaimJudgment, RepoFile, RepoSnapshot
from src.verifier import compute_larp_score, verify_and_score_claims


def _make_snapshot(
    files: list[RepoFile],
    *,
    skipped_ignored_count: int = 0,
    skipped_large_count: int = 0,
    capped_files_count: int = 0,
    tree_truncated: bool = False,
    readme_truncated: bool = False,
) -> RepoSnapshot:
    return RepoSnapshot(
        owner="acme",
        repo="demo",
        url="https://github.com/acme/demo",
        default_branch="main",
        primary_language="Python",
        readme_path="README.md",
        readme_content="# Demo\nClaim 1\n",
        readme_truncated=readme_truncated,
        files=files,
        discovered_py_paths=[f.path for f in files],
        skipped_ignored_count=skipped_ignored_count,
        skipped_large_count=skipped_large_count,
        capped_files_count=capped_files_count,
        total_chars=sum(len(f.content) for f in files),
        tree_truncated=tree_truncated,
    )


def test_verifier_accepts_exact_and_whitespace_different_snippets() -> None:
    code = (
        "import os\n"
        "\n"
        "def   verify_webhook(secret: str,   payload: bytes) -> bool:\n"
        "    if not secret:\n"
        "        return False\n"
        "    return True\n"
    )
    snap = _make_snapshot(
        [RepoFile(path="src/auth.py", content=code, size_bytes=len(code), line_count=6)]
    )

    judgments = [
        ClaimJudgment(
            claim="Verifies incoming webhooks with a secret.",
            status="Found",
            file="src/auth.py",
            line_number=3,
            # Different indentation / collapsed spaces vs source file
            snippet=(
                "def verify_webhook(secret: str, payload: bytes) -> bool:\n"
                "  if not secret:\n"
                "    return False"
            ),
            reasoning="Implemented in verify_webhook.",
        )
    ]

    report = verify_and_score_claims(snap, judgments, model_name="gemini-helium")
    assert report.total_claims == 1
    assert report.found_count == 1
    assert report.missing_count == 0
    assert report.larp_score == 0.0
    claim = report.claims[0]
    assert claim.status == "Found"
    assert claim.display_status == "Found"
    assert claim.evidence_verified is True
    assert claim.downgraded is False
    assert claim.file == "src/auth.py"
    assert claim.line_number == 3
    assert "def   verify_webhook" in (claim.snippet or "")


def test_verifier_rejects_wrong_line_number_or_missing_file() -> None:
    code = "def alpha():\n    return 1\n\ndef beta():\n    return 2\n"
    snap = _make_snapshot(
        [RepoFile(path="src/core.py", content=code, size_bytes=len(code), line_count=5)]
    )

    judgments = [
        ClaimJudgment(
            claim="Implements beta",
            status="Found",
            file="src/core.py",
            line_number=1,  # beta is at line 4, not line 1
            snippet="def beta():\n    return 2",
        ),
        ClaimJudgment(
            claim="Reads missing file",
            status="Partial",
            file="src/nonexistent.py",
            line_number=1,
            snippet="def something():",
        ),
        ClaimJudgment(
            claim="Cites README instead of Python code",
            status="Found",
            file="README.md",
            line_number=1,
            snippet="# Demo",
        ),
    ]

    report = verify_and_score_claims(snap, judgments, model_name="gemini-helium")
    assert report.found_count == 0
    assert report.partial_count == 0
    assert report.missing_count == 3
    assert report.larp_score == 1.0
    for c in report.claims:
        assert c.status == "Missing"
        assert c.display_status == "Missing"
        assert c.downgraded is True
        assert c.evidence_verified is False
        assert c.file is None
        assert c.line_number is None
        assert c.snippet is None


def test_verifier_rejects_comments_docstrings_and_imports_only() -> None:
    code = (
        "import redis\n"
        "from celery import (\n"
        "    Celery,\n"
        ")\n"
        "# Supports distributed job queues\n"
        '"""\n'
        "Supports Redis caching and Celery workers.\n"
        '"""\n'
        "\n"
        "def healthcheck() -> str:\n"
        '    return "ok"\n'
    )
    snap = _make_snapshot(
        [RepoFile(path="app.py", content=code, size_bytes=len(code), line_count=11)]
    )

    judgments = [
        ClaimJudgment(
            claim="Uses Redis caching",
            status="Found",
            file="app.py",
            line_number=1,
            snippet="import redis",
        ),
        ClaimJudgment(
            claim="Runs Celery background jobs",
            status="Partial",
            file="app.py",
            line_number=2,
            snippet="from celery import (\n    Celery,\n)",
        ),
        ClaimJudgment(
            claim="Distributed job queue",
            status="Found",
            file="app.py",
            line_number=5,
            snippet="# Supports distributed job queues",
        ),
        ClaimJudgment(
            claim="Redis caching in docstring",
            status="Found",
            file="app.py",
            line_number=7,
            snippet="Supports Redis caching and Celery workers.",
        ),
        ClaimJudgment(
            claim="Provides a healthcheck function",
            status="Found",
            file="app.py",
            line_number=10,
            snippet='def healthcheck() -> str:\n    return "ok"',
        ),
    ]

    report = verify_and_score_claims(snap, judgments, model_name="gemini-helium")
    assert report.found_count == 1
    assert report.partial_count == 0
    assert report.missing_count == 4
    assert report.larp_score == 0.8
    assert [c.status for c in report.claims] == [
        "Missing",
        "Missing",
        "Missing",
        "Missing",
        "Found",
    ]


def test_incomplete_coverage_labels_missing_as_not_found_in_checked_files() -> None:
    code = "def run():\n    return 1\n"
    snap = _make_snapshot(
        [RepoFile(path="main.py", content=code, size_bytes=len(code), line_count=2, truncated=True)],
        skipped_ignored_count=4,
        skipped_large_count=1,
        capped_files_count=3,
    )

    judgments = [
        ClaimJudgment(claim="CLI runner", status="Found", file="main.py", line_number=1, snippet="def run():\n    return 1"),
        ClaimJudgment(claim="OAuth login", status="Missing"),
        ClaimJudgment(claim="Fake billing", status="Partial", file="billing.py", line_number=1, snippet="charge()"),
    ]

    report = verify_and_score_claims(snap, judgments, model_name="gemini-helium")
    assert report.coverage.coverage_incomplete is True
    assert report.coverage.files_checked == 1
    assert report.coverage.files_skipped_ignored == 4
    assert report.coverage.files_skipped_large == 1
    assert report.coverage.files_capped == 3
    assert report.coverage.files_skipped_total == 8
    assert report.coverage.files_truncated == 1

    assert report.claims[0].display_status == "Found"
    assert report.claims[1].status == "Missing"
    assert report.claims[1].display_status == "Not found in checked files"
    assert report.claims[2].status == "Missing"
    assert report.claims[2].display_status == "Not found in checked files"
    assert report.larp_score == round(2.0 / 3.0, 4)


def test_zero_claims_and_partial_scoring() -> None:
    snap = _make_snapshot([RepoFile(path="app.py", content="x = 1\n", size_bytes=6, line_count=1)])
    empty_report = verify_and_score_claims(snap, [], model_name="gemini-helium")
    assert empty_report.total_claims == 0
    assert empty_report.larp_score is None
    assert compute_larp_score([]) is None

    partial_snap = _make_snapshot(
        [
            RepoFile(
                path="app.py",
                content="def a():\n    return 1\ndef b():\n    return 2\n",
                size_bytes=40,
                line_count=4,
            )
        ]
    )
    judgments = [
        ClaimJudgment(claim="Claim A", status="Found", file="app.py", line_number=1, snippet="def a():\n    return 1"),
        ClaimJudgment(claim="Claim B", status="Partial", file="app.py", line_number=3, snippet="def b():\n    return 2"),
        ClaimJudgment(claim="Claim C", status="Missing"),
    ]
    report = verify_and_score_claims(partial_snap, judgments, model_name="gemini-helium")
    # (0 + 0.5 + 1.0) / 3 = 0.5
    assert report.larp_score == 0.5


def test_verifier_rejects_class_or_def_line_alone() -> None:
    code = (
        "class URLSafeSerializer(BaseSerializer):\n"
        '    """Serializes URL-safe payloads."""\n'
        "    default_sep = '.'\n"
        "\n"
        "@staticmethod\n"
        "def sign_payload(\n"
        "    key: bytes,\n"
        "    data: bytes,\n"
        ") -> bytes:\n"
        "    return key + data\n"
    )
    snap = _make_snapshot(
        [RepoFile(path="src/ser.py", content=code, size_bytes=len(code), line_count=10)]
    )

    judgments = [
        ClaimJudgment(
            claim="Provides URLSafeSerializer",
            status="Found",
            file="src/ser.py",
            line_number=1,
            snippet="class URLSafeSerializer(BaseSerializer):",
        ),
        ClaimJudgment(
            claim="Signs payloads with sign_payload",
            status="Found",
            file="src/ser.py",
            line_number=5,
            snippet="@staticmethod\ndef sign_payload(\n    key: bytes,\n    data: bytes,\n) -> bytes:",
        ),
        ClaimJudgment(
            claim="Signs payloads with body included",
            status="Found",
            file="src/ser.py",
            line_number=6,
            snippet="def sign_payload(\n    key: bytes,\n    data: bytes,\n) -> bytes:\n    return key + data",
        ),
    ]

    report = verify_and_score_claims(snap, judgments, model_name="gemini-helium")
    assert report.claims[0].status == "Missing"
    assert report.claims[0].downgraded is True
    assert report.claims[1].status == "Missing"
    assert report.claims[1].downgraded is True
    assert report.claims[2].status == "Found"
    assert report.claims[2].downgraded is False


def test_exact_runtime_output_claim_capped_at_partial_with_not_executed() -> None:
    code = (
        "def dumps(data: dict) -> str:\n"
        "    return str(data)\n"
    )
    snap = _make_snapshot(
        [RepoFile(path="src/ser.py", content=code, size_bytes=len(code), line_count=2)]
    )

    judgments = [
        ClaimJudgment(
            claim="Calling dumps({'id': 5}) returns 'eyJpZCI6NX0.sig'",
            status="Found",
            file="src/ser.py",
            line_number=1,
            snippet="def dumps(data: dict) -> str:\n    return str(data)",
        ),
        ClaimJudgment(
            claim="Calling missing_fn() returns 'abc'",
            status="Found",
            file="src/ser.py",
            line_number=1,
            snippet="def missing_fn():\n    return 'abc'",
        ),
    ]

    report = verify_and_score_claims(snap, judgments, model_name="gemini-helium")
    assert report.claims[0].status == "Partial"
    assert report.claims[0].display_status == "Partial"
    assert report.claims[0].downgraded is True
    assert "not executed" in report.claims[0].verification_note.lower()
    # Unverified runtime-output claim still becomes Missing, never Partial
    assert report.claims[1].status == "Missing"
    assert report.larp_score == 0.75

