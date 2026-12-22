"""Deterministic plain-code verification of LLM-cited snippets and LARP score calculation."""

from __future__ import annotations

import ast
import io
import re
import tokenize

from src.models import (
    AnalysisReport,
    ClaimJudgment,
    CoverageStats,
    RepoFile,
    RepoSnapshot,
    VerifiedClaim,
)

EXACT_RUNTIME_OUTPUT_RE = re.compile(
    r"(?:"
    r"\b(?:returns?|outputs?|prints?|produces?|yields?|emits?|evaluates?\s+to)\b"
    r"\s+(?:the\s+(?:exact\s+)?(?:string|output|value|result|dict|list|json|text|number)\s+)?"
    r"(?:['\"`\[{]|-?\d+\b)"
    r"|(?:==|->|=>)\s*(?:['\"`\[{]|-?\d+\b|(?:True|False|None)\b)"
    r"|\bexact\s+(?:runtime\s+)?(?:output|stdout|return\s+value|result)\b"
    r")",
    re.IGNORECASE,
)


def is_exact_runtime_output_claim(claim: str) -> bool:
    """Return True if a README claim asserts an exact runtime output or return literal."""
    return bool(EXACT_RUNTIME_OUTPUT_RE.search(claim))


def _normalize_ws(line: str) -> str:
    """Collapse whitespace runs so only non-whitespace tokens are compared."""
    return " ".join(line.split())


def _normalize_repo_path(path: str | None) -> str:
    if not path:
        return ""
    cleaned = path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def _find_matching_span(
    file_lines: list[str],
    start_line: int,
    snippet_lines: list[str],
) -> tuple[int, int] | None:
    """Verify snippet_lines start at 1-based start_line allowing only whitespace differences.

    Returns inclusive 1-based (start_line, end_line) on match, or None if not found there.
    """
    if start_line < 1 or start_line > len(file_lines):
        return None
    if not snippet_lines:
        return None

    trimmed_snippet = list(snippet_lines)
    while trimmed_snippet and not trimmed_snippet[0].strip():
        trimmed_snippet.pop(0)
    while trimmed_snippet and not trimmed_snippet[-1].strip():
        trimmed_snippet.pop()
    if not trimmed_snippet:
        return None

    idx = start_line - 1
    needed_norm = [_normalize_ws(line) for line in trimmed_snippet]

    # Exact line-count match at start_line (allowing any per-line whitespace differences).
    if idx + len(needed_norm) <= len(file_lines):
        window_norm = [
            _normalize_ws(file_lines[idx + offset]) for offset in range(len(needed_norm))
        ]
        if window_norm == needed_norm:
            return (start_line, start_line + len(needed_norm) - 1)

    # Also allow matching when blank lines inside a multi-line snippet differ from the file,
    # while still requiring the first non-empty line to be right at start_line.
    non_empty_needed = [line for line in needed_norm if line]
    if not non_empty_needed or _normalize_ws(file_lines[idx]) != non_empty_needed[0]:
        return None

    matched = 0
    cursor = idx
    while cursor < len(file_lines) and matched < len(non_empty_needed):
        line_norm = _normalize_ws(file_lines[cursor])
        if not line_norm:
            cursor += 1
            continue
        if line_norm != non_empty_needed[matched]:
            return None
        matched += 1
        cursor += 1

    if matched == len(non_empty_needed):
        return (start_line, cursor)
    return None


def _non_substantive_lines_from_ast(content: str) -> set[int] | None:
    """Return 1-based line numbers belonging strictly to imports, standalone docstrings, or bare class/def headers."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return None

    lines: set[int] = set()
    for node in ast.walk(tree):
        is_import = isinstance(node, (ast.Import, ast.ImportFrom))
        is_standalone_str = (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
        if (is_import or is_standalone_str) and hasattr(node, "lineno"):
            end_lineno = getattr(node, "end_lineno", node.lineno) or node.lineno
            lines.update(range(node.lineno, end_lineno + 1))
            continue

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                dec_end = getattr(dec, "end_lineno", dec.lineno) or dec.lineno
                lines.update(range(dec.lineno, dec_end + 1))
            if node.body:
                first_body_line = node.body[0].lineno
                if first_body_line > node.lineno:
                    lines.update(range(node.lineno, first_body_line))
    return lines


def _is_header_only_statement(stmt_tokens: list[tuple[int, str, int, int]]) -> bool:
    """Return True if tokenized statement is only a decorator or class/def signature with no inline body."""
    if not stmt_tokens:
        return False
    first_type, first_str, _, _ = stmt_tokens[0]
    if first_type == tokenize.OP and first_str == "@":
        return True

    is_def_or_class = (
        first_type == tokenize.NAME and first_str in {"def", "class"}
    ) or (
        len(stmt_tokens) >= 2
        and first_type == tokenize.NAME
        and first_str == "async"
        and stmt_tokens[1][0] == tokenize.NAME
        and stmt_tokens[1][1] == "def"
    )
    if not is_def_or_class:
        return False

    depth = 0
    for idx, (tok_type, tok_str, _, _) in enumerate(stmt_tokens):
        if tok_type == tokenize.OP:
            if tok_str in {"(", "[", "{"}:
                depth += 1
            elif tok_str in {")", "]", "}"}:
                depth = max(0, depth - 1)
            elif tok_str == ":" and depth == 0:
                return idx == len(stmt_tokens) - 1
    return True


def _collect_substantive_code_lines(content: str) -> set[int]:
    """Identify 1-based lines containing executable/declarative code beyond comments, docstrings, imports, and bare class/def headers."""
    ast_non_substantive = _non_substantive_lines_from_ast(content)
    substantive_lines: set[int] = set()

    ignored_tok_types = {
        tokenize.ENCODING,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.COMMENT,
        tokenize.ENDMARKER,
    }

    paren_depth = 0
    at_statement_start = True
    in_import_stmt = False
    stmt_tokens: list[tuple[int, str, int, int]] = []

    def flush_statement() -> None:
        if not stmt_tokens or in_import_stmt:
            return
        if _is_header_only_statement(stmt_tokens):
            return
        # When AST parsing failed (e.g. truncated file), treat standalone string-literal statements as docstrings.
        if ast_non_substantive is None and all(
            tok_type == tokenize.STRING for tok_type, _, _, _ in stmt_tokens
        ):
            return
        for _, _, start_line, end_line in stmt_tokens:
            for line_no in range(start_line, end_line + 1):
                if ast_non_substantive is None or line_no not in ast_non_substantive:
                    substantive_lines.add(line_no)

    try:
        token_stream = tokenize.generate_tokens(io.StringIO(content).readline)
        for tok in token_stream:
            tok_type = tok.type
            tok_str = tok.string
            start_line = tok.start[0]
            end_line = tok.end[0]

            if tok_type in {tokenize.ENCODING, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT}:
                continue

            if tok_type in {tokenize.NEWLINE, tokenize.ENDMARKER}:
                flush_statement()
                stmt_tokens = []
                in_import_stmt = False
                at_statement_start = True
                continue

            if tok_type == tokenize.NL:
                continue

            if tok_type == tokenize.OP and tok_str == ";" and paren_depth == 0:
                flush_statement()
                stmt_tokens = []
                in_import_stmt = False
                at_statement_start = True
                continue

            if tok_type == tokenize.OP:
                if tok_str in {"(", "[", "{"}:
                    paren_depth += 1
                elif tok_str in {")", "]", "}"}:
                    paren_depth = max(0, paren_depth - 1)

            if at_statement_start and tok_type == tokenize.NAME and tok_str in {"import", "from"}:
                in_import_stmt = True

            at_statement_start = False
            if tok_type not in ignored_tok_types:
                stmt_tokens.append((tok_type, tok_str, start_line, end_line))
    except (tokenize.TokenError, IndentationError):
        flush_statement()

    return substantive_lines


def verify_claim_against_files(
    judgment: ClaimJudgment,
    files_by_path: dict[str, RepoFile],
    substantive_cache: dict[str, set[int]],
    readme_path: str,
    coverage_incomplete: bool,
) -> VerifiedClaim:
    """Verify a single claim judgment deterministically against fetched Python source files."""
    missing_label = "Not found in checked files" if coverage_incomplete else "Missing"

    if judgment.status == "Missing":
        return VerifiedClaim(
            claim=judgment.claim,
            status="Missing",
            display_status=missing_label,
            original_status="Missing",
            file=None,
            line_number=None,
            snippet=None,
            reasoning=judgment.reasoning,
            evidence_verified=False,
            downgraded=False,
            verification_note="No matching implementation cited.",
        )

    def downgrade(reason: str) -> VerifiedClaim:
        return VerifiedClaim(
            claim=judgment.claim,
            status="Missing",
            display_status=missing_label,
            original_status=judgment.status,
            file=None,
            line_number=None,
            snippet=None,
            reasoning=judgment.reasoning,
            evidence_verified=False,
            downgraded=True,
            verification_note=reason,
        )

    cited_path = _normalize_repo_path(judgment.file)
    if not cited_path:
        return downgrade(f"Downgraded from {judgment.status}: no source file cited.")

    if cited_path == _normalize_repo_path(readme_path) or not cited_path.endswith(".py"):
        return downgrade(
            f"Downgraded from {judgment.status}: '{cited_path}' is not a checked Python source file."
        )

    repo_file = files_by_path.get(cited_path)
    if repo_file is None:
        return downgrade(
            f"Downgraded from {judgment.status}: file '{cited_path}' was not among checked files."
        )

    if judgment.line_number is None or judgment.line_number < 1:
        return downgrade(
            f"Downgraded from {judgment.status}: missing or invalid line number."
        )

    if not judgment.snippet or not judgment.snippet.strip():
        return downgrade(
            f"Downgraded from {judgment.status}: no code snippet provided."
        )

    file_lines = repo_file.content.splitlines()
    snippet_lines = judgment.snippet.splitlines()
    span = _find_matching_span(file_lines, judgment.line_number, snippet_lines)
    if span is None:
        return downgrade(
            f"Downgraded from {judgment.status}: cited snippet does not match "
            f"'{cited_path}' at line {judgment.line_number}."
        )

    start_line, end_line = span
    if cited_path not in substantive_cache:
        substantive_cache[cited_path] = _collect_substantive_code_lines(repo_file.content)
    substantive_lines = substantive_cache[cited_path]

    if not any(line_no in substantive_lines for line_no in range(start_line, end_line + 1)):
        return downgrade(
            f"Downgraded from {judgment.status}: snippet at '{cited_path}:{start_line}' "
            "contains only comments, docstrings, imports, or bare class/def headers."
        )

    exact_snippet = "\n".join(file_lines[start_line - 1 : end_line])

    if is_exact_runtime_output_claim(judgment.claim):
        capped_from_found = judgment.status == "Found"
        return VerifiedClaim(
            claim=judgment.claim,
            status="Partial",
            display_status="Partial",
            original_status=judgment.status,
            file=cited_path,
            line_number=start_line,
            snippet=exact_snippet,
            reasoning=judgment.reasoning,
            evidence_verified=True,
            downgraded=capped_from_found,
            verification_note=(
                f"Not executed: exact runtime output cannot be verified statically; capped at Partial. "
                f"Verified in {cited_path} at line {start_line}."
            ),
        )

    return VerifiedClaim(
        claim=judgment.claim,
        status=judgment.status,
        display_status=judgment.status,
        original_status=judgment.status,
        file=cited_path,
        line_number=start_line,
        snippet=exact_snippet,
        reasoning=judgment.reasoning,
        evidence_verified=True,
        downgraded=False,
        verification_note=f"Verified in {cited_path} at line {start_line}.",
    )


def compute_larp_score(claims: list[VerifiedClaim]) -> float | None:
    """Compute LARP score: (Missing * 1.0 + Partial * 0.5) / total_claims."""
    if not claims:
        return None
    penalty = 0.0
    for item in claims:
        if item.status == "Missing":
            penalty += 1.0
        elif item.status == "Partial":
            penalty += 0.5
    return round(penalty / len(claims), 4)


def build_coverage_stats(snapshot: RepoSnapshot) -> CoverageStats:
    """Compute file coverage, skip, and truncation counters from a RepoSnapshot."""
    files_truncated = sum(1 for repo_file in snapshot.files if repo_file.truncated)
    coverage_incomplete = (
        snapshot.capped_files_count > 0
        or snapshot.skipped_large_count > 0
        or files_truncated > 0
        or snapshot.tree_truncated
    )
    return CoverageStats(
        files_checked=len(snapshot.files),
        files_discovered=len(snapshot.discovered_py_paths),
        files_skipped_ignored=snapshot.skipped_ignored_count,
        files_skipped_large=snapshot.skipped_large_count,
        files_capped=snapshot.capped_files_count,
        files_truncated=files_truncated,
        readme_truncated=snapshot.readme_truncated,
        tree_truncated=snapshot.tree_truncated,
        total_chars_sent=snapshot.total_chars,
        coverage_incomplete=coverage_incomplete,
    )


def verify_and_score_claims(
    snapshot: RepoSnapshot,
    judgments: list[ClaimJudgment],
    model_name: str,
) -> AnalysisReport:
    """Verify all claim judgments against snapshot files and compute the final LARP report."""
    coverage = build_coverage_stats(snapshot)
    files_by_path = {repo_file.path: repo_file for repo_file in snapshot.files}
    substantive_cache: dict[str, set[int]] = {}

    verified_claims = [
        verify_claim_against_files(
            judgment=judgment,
            files_by_path=files_by_path,
            substantive_cache=substantive_cache,
            readme_path=snapshot.readme_path,
            coverage_incomplete=coverage.coverage_incomplete,
        )
        for judgment in judgments
    ]

    found_count = sum(1 for c in verified_claims if c.status == "Found")
    partial_count = sum(1 for c in verified_claims if c.status == "Partial")
    missing_count = sum(1 for c in verified_claims if c.status == "Missing")

    return AnalysisReport(
        repo_url=snapshot.url,
        owner=snapshot.owner,
        repo=snapshot.repo,
        default_branch=snapshot.default_branch,
        readme_path=snapshot.readme_path,
        model_name=model_name,
        claims=verified_claims,
        total_claims=len(verified_claims),
        found_count=found_count,
        partial_count=partial_count,
        missing_count=missing_count,
        larp_score=compute_larp_score(verified_claims),
        coverage=coverage,
    )
