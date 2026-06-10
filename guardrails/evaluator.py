import ast
import builtins
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from config import RUNS_DIR, TARGET_REPO_PATH
from schemas import EvalCheck, EvalReport, PipelineState
from tools.symbol_reader import find_symbol_block, select_symbol_name


STOPWORDS = {
    "about",
    "after",
    "again",
    "against",
    "also",
    "because",
    "before",
    "being",
    "between",
    "could",
    "current",
    "field",
    "from",
    "have",
    "into",
    "itself",
    "message",
    "only",
    "other",
    "remaining",
    "request",
    "should",
    "that",
    "their",
    "there",
    "these",
    "this",
    "with",
}


def evaluate_artifact_dir(run_dir: Path) -> EvalReport:
    state_path = run_dir / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    return evaluate_state(state, run_dir)


def evaluate_state(state: PipelineState | dict[str, Any], run_dir: Path | None = None) -> EvalReport:
    diff = str(state.get("diff") or "")
    checks = [
        _pipeline_completed(state),
        _prd_is_actionable(state),
        _tech_doc_paths_exist(state),
        _dev_result_has_patch(state),
        _patch_is_git_diff(diff),
        _files_changed_match_diff(state, diff),
        _patch_touches_selected_source_symbols(state, diff),
        _required_payload_fields_present(state, diff),
        _request_terms_reflected(state, diff),
        _test_plan_present(state, diff),
        _source_python_files_have_code_changes(state, diff),
        _patch_applies_cleanly(diff),
        _python_added_names_are_defined(diff),
        _python_tuple_literals_are_not_called(diff),
        _python_logging_format_args_match(diff),
        _markdown_headings_are_not_duplicated(diff),
        _target_repo_clean(),
        _model_report_check(str(state.get("run_id", "unknown")), run_dir),
    ]
    score = sum(check.score for check in checks)
    max_score = sum(check.max_score for check in checks)
    return EvalReport(
        run_id=str(state.get("run_id", "unknown")),
        score=score,
        max_score=max_score,
        grade=_grade(score, max_score, checks),
        checks=checks,
        notes=[
            "This evaluator is repository-agnostic and checks artifact quality, patch applicability, tests, model visibility, and non-mutation.",
            "It does not replace the target repository's own test suite; run the generated test command for runtime proof.",
        ],
    )


def eval_report_passed(report: EvalReport) -> bool:
    return report.score == report.max_score and all(check.status == "pass" for check in report.checks)


def format_eval_report(report: EvalReport) -> str:
    lines = [
        f"# Evaluation Report {report.run_id}",
        "",
        f"- Score: {report.score}/{report.max_score}",
        f"- Grade: {report.grade}",
        "",
        "| Check | Status | Score | Details |",
        "|---|---|---:|---|",
    ]
    for check in report.checks:
        details = check.details.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {check.name} | {check.status} | {check.score}/{check.max_score} | {details} |"
        )
    lines.extend(["", "## Notes", ""])
    lines.extend(f"- {note}" for note in report.notes)
    return "\n".join(lines) + "\n"


def _check(name: str, passed: bool, max_score: int, details: str, *, warn: bool = False) -> EvalCheck:
    status = "pass" if passed else "warn" if warn else "fail"
    return EvalCheck(
        name=name,
        status=status,
        score=max_score if passed else 0,
        max_score=max_score,
        details=details,
    )


def _pipeline_completed(state: PipelineState | dict[str, Any]) -> EvalCheck:
    status = state.get("status")
    return _check(
        "pipeline status is valid",
        status in {"running", "validated", "needs_review"} and not state.get("error"),
        5,
        f"status={status}, error={state.get('error')}",
    )


def _prd_is_actionable(state: PipelineState | dict[str, Any]) -> EvalCheck:
    prd = _as_dict(state.get("prd"))
    criteria = prd.get("acceptance_criteria", [])
    has_problem = bool(str(prd.get("problem", "")).strip())
    has_scope = bool(str(prd.get("scope", "")).strip())
    passed = has_problem and has_scope and bool(criteria)
    return _check(
        "prd is actionable",
        passed,
        10,
        f"problem={has_problem}, scope={has_scope}, acceptance_criteria={len(criteria)}",
    )


def _tech_doc_paths_exist(state: PipelineState | dict[str, Any]) -> EvalCheck:
    tech_doc = _as_dict(state.get("tech_doc"))
    paths = tech_doc.get("affected_files", [])
    missing = [
        path
        for path in paths
        if not (TARGET_REPO_PATH / path).exists()
        or not str((TARGET_REPO_PATH / path).resolve()).startswith(str(TARGET_REPO_PATH))
    ]
    return _check(
        "tech doc paths exist",
        bool(paths) and not missing,
        10,
        "all affected files exist" if not missing else f"missing or unsafe paths: {missing}",
    )


def _dev_result_has_patch(state: PipelineState | dict[str, Any]) -> EvalCheck:
    dev_result = _as_dict(state.get("dev_result"))
    diff = str(dev_result.get("proposed_diff") or "")
    has_patch = bool(diff.strip()) and diff.strip() != "NO_SAFE_PATCH_GENERATED"
    has_tests = bool(dev_result.get("test_commands"))
    return _check(
        "dev result has patch and tests",
        has_patch and has_tests,
        10,
        f"patch={has_patch}, test_commands={len(dev_result.get('test_commands', []))}",
    )


def _patch_is_git_diff(diff: str) -> EvalCheck:
    passed = diff.startswith("diff --git ") and "--- a/" in diff and "+++ b/" in diff
    return _check(
        "patch has git diff format",
        passed,
        10,
        "patch starts with diff --git headers" if passed else "patch is missing git diff headers",
    )


def _files_changed_match_diff(state: PipelineState | dict[str, Any], diff: str) -> EvalCheck:
    dev_result = _as_dict(state.get("dev_result"))
    files_changed = dev_result.get("files_changed", [])
    missing = [path for path in files_changed if f"diff --git a/{path} b/{path}" not in diff]
    return _check(
        "files_changed match diff",
        bool(files_changed) and not missing,
        10,
        "every files_changed entry appears in the diff" if not missing else f"missing from diff: {missing}",
    )


def _patch_touches_selected_source_symbols(state: PipelineState | dict[str, Any], diff: str) -> EvalCheck:
    if not diff.strip() or diff.strip() == "NO_SAFE_PATCH_GENERATED":
        return _check("patch touches selected source symbols", False, 15, "empty or missing patch")

    tech_doc = _as_dict(state.get("tech_doc"))
    query = " ".join(
        [
            str(tech_doc.get("approach", "")),
            " ".join(str(task.get("description", "")) for task in tech_doc.get("task_breakdown", [])),
        ]
    )
    source_files = [
        path
        for path in tech_doc.get("affected_files", [])
        if isinstance(path, str)
        and path.endswith(".py")
        and "test" not in Path(path).name.lower()
        and "/test" not in path.lower()
    ]
    if not source_files:
        return _check("patch touches selected source symbols", True, 15, "no source Python symbol target")

    hunks_by_file = _diff_old_hunks_by_file(diff)
    missing: list[str] = []
    for file_path in source_files:
        symbol = select_symbol_name(TARGET_REPO_PATH, file_path, query)
        if not symbol:
            continue
        try:
            block = find_symbol_block(TARGET_REPO_PATH, file_path, symbol)
        except Exception as exc:
            missing.append(f"{file_path}::{symbol} lookup failed: {exc}")
            continue
        hunks = hunks_by_file.get(file_path, [])
        if not any(_ranges_overlap(start, end, block.start, block.end) for start, end in hunks):
            missing.append(f"{file_path}::{symbol}")

    return _check(
        "patch touches selected source symbols",
        not missing,
        15,
        "patch modifies the selected source symbol target"
        if not missing
        else f"missing selected symbol modifications: {missing}",
    )


FIELD_STOPWORDS = {
    "the",
    "a",
    "an",
    "new",
    "this",
    "that",
    "each",
    "into",
    "output",
    "input",
    "same",
    "single",
    "multiple",
    "separate",
    "remaining",
    "other",
    "payload",
    "request",
    "response",
    "data",
    "format",
    "value",
    "values",
    "all",
    "its",
}


def _required_payload_fields_present(state: PipelineState | dict[str, Any], diff: str) -> EvalCheck:
    """Verify that payload fields the PRD asks for are actually emitted as keys.

    Catches the silent miss where a patch references a field name but never adds
    it as a ("field", ...) tuple / "field": ... dict entry in the request payload.
    """
    if not diff.strip() or diff.strip() == "NO_SAFE_PATCH_GENERATED":
        return _check("required payload fields present", False, 10, "empty or missing patch")

    dev_result = _as_dict(state.get("dev_result"))
    source_files = [
        path
        for path in dev_result.get("files_changed", [])
        if isinstance(path, str)
        and path.endswith(".py")
        and "test" not in Path(path).name.lower()
        and "/test" not in path.lower()
    ]
    if not source_files:
        return _check("required payload fields present", True, 10, "no source Python payload changes")

    prd = _as_dict(state.get("prd"))
    criteria_text = " ".join(
        [
            str(state.get("request", "")),
            str(prd.get("scope", "")),
            " ".join(str(item) for item in prd.get("acceptance_criteria", [])),
        ]
    )
    fields = _required_field_names(criteria_text)
    if not fields:
        return _check(
            "required payload fields present",
            True,
            10,
            "no explicit payload field requirements found",
            warn=True,
        )

    added_lines = _added_source_lines(diff, set(source_files))
    missing = sorted(field for field in fields if not _payload_key_present(field, added_lines))
    return _check(
        "required payload fields present",
        not missing,
        10,
        f"required payload fields emitted as keys: {sorted(fields)}"
        if not missing
        else f'required payload fields not added as keys (expected ("field", ...) entries): {missing}',
    )


def _required_field_names(text: str) -> set[str]:
    lowered = text.lower()
    fields: set[str] = set()
    for left, right in re.findall(r"\b(\w+)\s+and\s+(\w+)\s+fields?\b", lowered):
        fields.update([left, right])
    for name in re.findall(r"\b(\w+)\s+fields?\b", lowered):
        fields.add(name)
    return {field for field in fields if len(field) >= 2 and field not in FIELD_STOPWORDS}


def _added_source_lines(diff: str, source_files: set[str]) -> list[str]:
    current_file: str | None = None
    added: list[str] = []
    for line in diff.splitlines():
        match = re.match(r"^\+\+\+ b/(.*)$", line)
        if match:
            current_file = match.group(1)
            continue
        if current_file in source_files and line.startswith("+") and not line.startswith("+++"):
            added.append(line[1:])
    return added


def _payload_key_present(field: str, added_lines: list[str]) -> bool:
    # Match the field as a tuple key ("field", ...) or a dict key "field": ...,
    # while excluding subscripts like event["field"].
    pattern = re.compile(r'[(\{,]\s*["\']' + re.escape(field) + r'["\']\s*[:,]')
    return any(pattern.search(line) for line in added_lines)


def _request_terms_reflected(state: PipelineState | dict[str, Any], diff: str) -> EvalCheck:
    terms = _keywords(" ".join([str(state.get("request", "")), json.dumps(_as_dict(state.get("prd")))]))
    if not terms:
        return _check("request terms reflected", False, 10, "no meaningful request terms extracted", warn=True)
    diff_lower = diff.lower()
    matched = [term for term in terms if term in diff_lower]
    ratio = len(matched) / len(terms)
    return _check(
        "request terms reflected",
        ratio >= 0.25,
        10,
        f"matched {len(matched)}/{len(terms)} extracted terms: {matched[:8]}",
    )


def _test_plan_present(state: PipelineState | dict[str, Any], diff: str) -> EvalCheck:
    dev_result = _as_dict(state.get("dev_result"))
    commands = dev_result.get("test_commands", [])
    changed_test_file = bool(re.search(r"diff --git a/.*test.* b/.*test.*", diff, flags=re.IGNORECASE))
    command_mentions_test = any("test" in command.lower() for command in commands)
    return _check(
        "test plan present",
        bool(commands) and (changed_test_file or command_mentions_test),
        10,
        f"test_commands={len(commands)}, changed_test_file={changed_test_file}",
    )


def _source_python_files_have_code_changes(state: PipelineState | dict[str, Any], diff: str) -> EvalCheck:
    dev_result = _as_dict(state.get("dev_result"))
    files_changed = dev_result.get("files_changed", [])
    source_files = [
        path
        for path in files_changed
        if path.endswith(".py") and "test" not in Path(path).name.lower() and "/test" not in path.lower()
    ]
    if not source_files:
        return _check(
            "source python files have code changes",
            True,
            10,
            "no source Python files were changed",
        )

    changed_code_by_file = _changed_code_lines(diff)
    missing = [
        path
        for path in source_files
        if not any(_is_executable_python_line(line) for line in changed_code_by_file.get(path, []))
    ]
    return _check(
        "source python files have code changes",
        not missing,
        10,
        "changed source Python files include executable code changes"
        if not missing
        else f"source Python files changed only comments/blank lines: {missing}",
    )


def _patch_applies_cleanly(diff: str) -> EvalCheck:
    if not diff.strip() or diff.strip() == "NO_SAFE_PATCH_GENERATED":
        return _check("patch applies cleanly", False, 15, "empty or missing patch")
    result = subprocess.run(
        ["git", "apply", "--check", "--whitespace=nowarn", "-"],
        cwd=TARGET_REPO_PATH,
        input=diff.encode("utf-8"),
        capture_output=True,
        check=False,
    )
    return _check(
        "patch applies cleanly",
        result.returncode == 0,
        15,
        "git apply --check passed"
        if result.returncode == 0
        else result.stderr.decode("utf-8", errors="replace").strip(),
    )


def _python_added_names_are_defined(diff: str) -> EvalCheck:
    if not diff.strip() or diff.strip() == "NO_SAFE_PATCH_GENERATED":
        return _check("python added names are defined", False, 10, "empty or missing patch")

    patched_files = _patched_file_texts(diff)
    problems: list[str] = []
    added_identifiers_by_file = _added_identifiers(diff)

    for file_path, text in patched_files.items():
        if not file_path.endswith(".py"):
            continue
        added_identifiers = added_identifiers_by_file.get(file_path, set())
        if not added_identifiers:
            continue
        try:
            tree = ast.parse(text, filename=file_path)
        except SyntaxError as exc:
            problems.append(f"{file_path}: syntax error: {exc.msg} line {exc.lineno}")
            continue
        defined, used = _defined_and_used_names(tree)
        missing = sorted((used & added_identifiers) - defined - set(dir(builtins)))
        if missing:
            problems.append(f"{file_path}: added names used but not defined/imported: {missing[:8]}")

    return _check(
        "python added names are defined",
        not problems,
        10,
        "no undefined added Python names detected" if not problems else "; ".join(problems),
    )


def _python_tuple_literals_are_not_called(diff: str) -> EvalCheck:
    if not diff.strip() or diff.strip() == "NO_SAFE_PATCH_GENERATED":
        return _check("python tuple literals are not called", False, 10, "empty or missing patch")

    patched_files = _patched_file_texts(diff)
    problems: list[str] = []
    for file_path, text in patched_files.items():
        if not file_path.endswith(".py"):
            continue
        try:
            tree = ast.parse(text, filename=file_path)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Tuple):
                problems.append(f"{file_path}: line {node.lineno} tuple literal is called; likely missing comma")

    return _check(
        "python tuple literals are not called",
        not problems,
        10,
        "no tuple literal call expressions detected" if not problems else "; ".join(problems[:4]),
    )


def _python_logging_format_args_match(diff: str) -> EvalCheck:
    if not diff.strip() or diff.strip() == "NO_SAFE_PATCH_GENERATED":
        return _check("python logging format args match", False, 10, "empty or missing patch")

    patched_files = _patched_file_texts(diff)
    changed_python_files = [path for path in patched_files if path.endswith(".py")]
    added_line_numbers = _added_line_numbers(diff)
    problems: list[str] = []
    for file_path in changed_python_files:
        changed_lines = added_line_numbers.get(file_path, set())
        text = patched_files[file_path]
        try:
            tree = ast.parse(text, filename=file_path)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr not in {"debug", "info", "warning", "error", "exception", "critical"}:
                continue
            if not node.args or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
                continue
            node_lines = set(range(node.lineno, getattr(node, "end_lineno", node.lineno) + 1))
            if changed_lines and not node_lines.intersection(changed_lines):
                continue
            expected = _logging_placeholder_count(node.args[0].value)
            actual = len(node.args) - 1
            if expected != actual and actual > 0:
                problems.append(
                    f"{file_path}: line {node.lineno} logging call has {expected} placeholders but {actual} args"
                )

    return _check(
        "python logging format args match",
        not problems,
        10,
        "changed Python logging calls have matching placeholder counts"
        if not problems
        else "; ".join(problems[:4]),
    )


def _markdown_headings_are_not_duplicated(diff: str) -> EvalCheck:
    if not diff.strip() or diff.strip() == "NO_SAFE_PATCH_GENERATED":
        return _check("markdown headings are not duplicated", False, 10, "empty or missing patch")

    patched_files = _patched_file_texts(diff)
    problems: list[str] = []
    for file_path, text in patched_files.items():
        if not file_path.endswith((".md", ".mdx")):
            continue
        headings: dict[tuple[int, str], list[int]] = {}
        for line_number, line in enumerate(text.splitlines(), start=1):
            match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
            if not match:
                continue
            key = (len(match.group(1)), match.group(2).strip().lower())
            headings.setdefault(key, []).append(line_number)
        duplicates = [
            f"{'#' * level} {heading} at lines {lines[:4]}"
            for (level, heading), lines in headings.items()
            if len(lines) > 1
        ]
        if duplicates:
            problems.append(f"{file_path}: duplicate headings: {duplicates[:4]}")

    return _check(
        "markdown headings are not duplicated",
        not problems,
        10,
        "no duplicate markdown headings introduced" if not problems else "; ".join(problems),
    )


def _logging_placeholder_count(format_string: str) -> int:
    placeholders = re.findall(
        r"(?<!%)%(?:\([^)]+\))?[#0 +\-]*(?:\*|\d+)?(?:\.(?:\*|\d+))?[hlL]?[diouxXeEfFgGcrs]",
        format_string,
    )
    return len(placeholders)


def _patched_file_texts(diff: str) -> dict[str, str]:
    file_paths = _changed_files_from_diff(diff)
    if not file_paths:
        return {}

    with tempfile.TemporaryDirectory(prefix="zocket-eval-patch-") as temp_dir:
        temp_root = Path(temp_dir)
        for file_path in file_paths:
            source = TARGET_REPO_PATH / file_path
            if not source.exists() or not str(source.resolve()).startswith(str(TARGET_REPO_PATH)):
                continue
            target = temp_root / file_path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        result = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            cwd=temp_root,
            input=diff.encode("utf-8"),
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            return {}
        return {
            file_path: (temp_root / file_path).read_text(encoding="utf-8", errors="replace")
            for file_path in file_paths
            if (temp_root / file_path).exists()
        }


def _changed_files_from_diff(diff: str) -> list[str]:
    return re.findall(r"^diff --git a/(.*?) b/\1$", diff, flags=re.MULTILINE)


def _diff_old_hunks_by_file(diff: str) -> dict[str, list[tuple[int, int]]]:
    current_file: str | None = None
    hunks: dict[str, list[tuple[int, int]]] = {}
    for line in diff.splitlines():
        file_match = re.match(r"^diff --git a/(.*?) b/\1$", line)
        if file_match:
            current_file = file_match.group(1)
            hunks.setdefault(current_file, [])
            continue
        hunk_match = re.match(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", line)
        if current_file and hunk_match:
            start = int(hunk_match.group(1))
            length = int(hunk_match.group(2) or "1")
            hunks[current_file].append((start, start + max(length, 1) - 1))
    return hunks


def _ranges_overlap(left_start: int, left_end: int, right_start: int, right_end: int) -> bool:
    return left_start <= right_end and left_end >= right_start


def _added_identifiers(diff: str) -> dict[str, set[str]]:
    current_file: str | None = None
    identifiers: dict[str, set[str]] = {}
    for line in diff.splitlines():
        match = re.match(r"^\+\+\+ b/(.*)$", line)
        if match:
            current_file = match.group(1)
            identifiers.setdefault(current_file, set())
            continue
        if current_file is None or not line.startswith("+") or line.startswith("+++"):
            continue
        stripped = line[1:].strip()
        if not stripped or stripped.startswith("#"):
            continue
        identifiers[current_file].update(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", stripped))
    return identifiers


def _changed_code_lines(diff: str) -> dict[str, list[str]]:
    current_file: str | None = None
    changed_lines: dict[str, list[str]] = {}
    for line in diff.splitlines():
        match = re.match(r"^\+\+\+ b/(.*)$", line)
        if match:
            current_file = match.group(1)
            changed_lines.setdefault(current_file, [])
            continue
        if current_file is None:
            continue
        if line.startswith(("+++", "---", "diff --git", "@@")):
            continue
        if line.startswith(("+", "-")):
            changed_lines[current_file].append(line[1:])
    return changed_lines


def _is_executable_python_line(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith("#")


def _added_line_numbers(diff: str) -> dict[str, set[int]]:
    current_file: str | None = None
    current_new_line: int | None = None
    line_numbers: dict[str, set[int]] = {}
    for line in diff.splitlines():
        file_match = re.match(r"^\+\+\+ b/(.*)$", line)
        if file_match:
            current_file = file_match.group(1)
            line_numbers.setdefault(current_file, set())
            continue

        hunk_match = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
        if hunk_match:
            current_new_line = int(hunk_match.group(1))
            continue

        if current_file is None or current_new_line is None:
            continue
        if line.startswith("+") and not line.startswith("+++"):
            line_numbers[current_file].add(current_new_line)
            current_new_line += 1
        elif line.startswith("-") and not line.startswith("---"):
            continue
        else:
            current_new_line += 1
    return line_numbers


def _defined_and_used_names(tree: ast.AST) -> tuple[set[str], set[str]]:
    defined: set[str] = set()
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                used.add(node.id)
            elif isinstance(node.ctx, (ast.Store, ast.Del)):
                defined.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                defined.add(alias.asname or alias.name)
    return defined, used


def _target_repo_clean() -> EvalCheck:
    result = subprocess.run(
        ["git", "status", "--short"],
        cwd=TARGET_REPO_PATH,
        text=True,
        capture_output=True,
        check=False,
    )
    clean = result.returncode == 0 and not result.stdout.strip()
    return _check(
        "target repo not mutated",
        clean,
        5,
        "target checkout is clean" if clean else result.stdout.strip() or result.stderr.strip(),
    )


def _model_report_check(run_id: str, run_dir: Path | None) -> EvalCheck:
    log_path = RUNS_DIR / f"{run_id}.jsonl"
    if log_path.exists():
        events = _read_usage_events(log_path)
        has_error = any(event.get("validation") in {"model_error", "fallback"} for event in events)
        dev_events = [event for event in events if event.get("agent") == "dev_agent"]
        final_dev_pass = bool(dev_events) and dev_events[-1].get("validation") == "pass"
        passed = not has_error or final_dev_pass
        if not has_error:
            details = "local usage log exists with no model errors/fallbacks"
        elif final_dev_pass:
            details = "local usage log includes recovered model errors/fallbacks before a final Dev pass"
        else:
            details = "local usage log contains unrecovered model errors or fallbacks"
        return _check("model usage log recovered", passed, 5, details)

    if run_dir is None:
        log_path = RUNS_DIR / f"{run_id}.jsonl"
        if not log_path.exists():
            return _check("model usage log exists", False, 5, f"{log_path} is missing")
        text = log_path.read_text(encoding="utf-8").lower()
        has_error = "model_error" in text or '"validation": "fallback"' in text
        return _check(
            "model usage log is clean",
            not has_error,
            5,
            "local usage log exists with no model errors/fallbacks"
            if not has_error
            else "local usage log contains model errors or fallbacks",
        )
    report_path = run_dir / "model_report.md"
    if not report_path.exists():
        return _check("model report exists", False, 5, "model_report.md is missing")
    text = report_path.read_text(encoding="utf-8").lower()
    has_error = "model_error" in text or "fallback:" in text
    has_pass = "pass:" in text
    return _check(
        "model report recovered",
        not has_error or has_pass,
        5,
        "model report exists with no model errors/fallbacks"
        if not has_error
        else "model report includes recovered model errors/fallbacks"
        if has_pass
        else "model report contains unrecovered model errors/fallbacks",
    )


def _read_usage_events(log_path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _keywords(text: str, limit: int = 24) -> list[str]:
    candidates = re.findall(r"[a-zA-Z][a-zA-Z0-9_/-]{3,}", text.lower())
    seen: set[str] = set()
    terms: list[str] = []
    for term in candidates:
        normalized = term.strip("_-/")
        if normalized in STOPWORDS or normalized in seen:
            continue
        seen.add(normalized)
        terms.append(normalized)
        if len(terms) >= limit:
            break
    return terms


def _grade(score: int, max_score: int, checks: list[EvalCheck]) -> str:
    if max_score == 0:
        return "n/a"
    if any(check.status == "fail" for check in checks):
        return "needs work"
    pct = score / max_score
    if pct >= 0.9:
        return "excellent"
    if pct >= 0.8:
        return "good"
    if pct >= 0.7:
        return "acceptable"
    return "needs work"


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return {}
