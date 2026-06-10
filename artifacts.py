import json
from pathlib import Path
from typing import Any

from config import (
    APPLY_TO_WORKTREE,
    ARTIFACTS_DIR,
    RUN_WORKTREE_TESTS,
    TARGET_REPO_PATH,
    WORKTREE_PATH,
    WORKTREE_TEST_TIMEOUT_SECONDS,
)
from guardrails.evaluator import evaluate_state, eval_report_passed, format_eval_report
from observability.token_usage import UsageRow, load_usage
from schemas import PipelineState
from tools.worktree import apply_patch_in_worktree, run_test_in_worktree


def _json_default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, default=_json_default, indent=2), encoding="utf-8")


def write_run_artifacts(state: PipelineState) -> Path:
    run_dir = ARTIFACTS_DIR / state["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "request.txt").write_text(state["request"], encoding="utf-8")
    _write_json(run_dir / "state.json", state)

    if state["prd"] is not None:
        _write_json(run_dir / "prd.json", state["prd"])
    if state["tech_doc"] is not None:
        _write_json(run_dir / "tech_doc.json", state["tech_doc"])
    if state["dev_result"] is not None:
        _write_json(run_dir / "dev_result.json", state["dev_result"])

    proposed_diff = state.get("diff") or ""
    (run_dir / "proposed.patch").write_text(proposed_diff, encoding="utf-8")
    (run_dir / "model_report.md").write_text(_build_model_report(state["run_id"]), encoding="utf-8")
    eval_report = evaluate_state(state, run_dir)
    state["eval_report"] = eval_report
    state["status"] = "validated" if eval_report_passed(eval_report) else "needs_review"
    _write_json(run_dir / "eval_report.json", eval_report)
    (run_dir / "eval_report.md").write_text(format_eval_report(eval_report), encoding="utf-8")

    _materialize_worktree(state, run_dir, proposed_diff)

    (run_dir / "summary.md").write_text(_build_summary(state, run_dir), encoding="utf-8")

    state["artifacts_dir"] = str(run_dir)
    _write_json(run_dir / "state.json", state)
    return run_dir


def _materialize_worktree(state: PipelineState, run_dir: Path, proposed_diff: str) -> None:
    """Apply a validated patch to an isolated worktree so the change becomes real files.

    The main target working tree is never modified. Failures here are recorded but do
    not change the run status — worktree materialization is evidence, not a gate.
    """
    if not APPLY_TO_WORKTREE or state["status"] != "validated":
        return
    result = apply_patch_in_worktree(TARGET_REPO_PATH, WORKTREE_PATH, proposed_diff)
    state["worktree"] = result.as_dict()
    if result.diff:
        (run_dir / "worktree.diff").write_text(result.diff, encoding="utf-8")

    if result.applied and RUN_WORKTREE_TESTS:
        _run_worktree_test(state, run_dir)


def _run_worktree_test(state: PipelineState, run_dir: Path) -> None:
    """Run the Dev-provided targeted test in the worktree and gate `validated` on it.

    Opt-in (RUN_WORKTREE_TESTS). A non-zero exit downgrades the run to `needs_review`
    so `validated` means "applies cleanly + evaluator passed + targeted test passed".
    Skipped silently if the Dev result has no usable test command.
    """
    dev_result = state.get("dev_result")
    commands = getattr(dev_result, "test_commands", None) or []
    command = next((cmd for cmd in commands if cmd and cmd.strip()), "")
    if not command:
        return

    test = run_test_in_worktree(WORKTREE_PATH, command, WORKTREE_TEST_TIMEOUT_SECONDS)
    state["worktree_test"] = test.summary_dict()
    _write_json(run_dir / "test_result.json", test.summary_dict())
    (run_dir / "test_output.txt").write_text(test.output or "", encoding="utf-8")
    if not test.passed:
        state["status"] = "needs_review"


def _build_summary(state: PipelineState, run_dir: Path) -> str:
    lines = [
        f"# Run {state['run_id']}",
        "",
        f"- Status: {state['status']}",
        f"- Artifacts: `{run_dir}`",
    ]
    if state["error"]:
        lines.append(f"- Error: {state['error']}")
    lines.append("- Model report: `model_report.md`")
    lines.append("- Evaluation report: `eval_report.md`")
    worktree = state.get("worktree")
    if worktree:
        applied = "applied" if worktree.get("applied") else "not applied"
        lines.append(f"- Isolated worktree ({applied}): `{worktree.get('path')}` — {worktree.get('detail')}")
        if worktree.get("applied"):
            lines.append("  - Inspect: `git -C \"%s\" diff`" % worktree.get("path"))
            lines.append("  - Worktree diff also saved as `worktree.diff`")
    worktree_test = state.get("worktree_test")
    if worktree_test:
        verdict = "passed" if worktree_test.get("passed") else "FAILED"
        lines.append(
            f"- Targeted test ({verdict}): `{worktree_test.get('command')}` "
            f"(exit={worktree_test.get('exit_code')})"
        )
        lines.append("  - Full output saved as `test_output.txt`")
    if state["prd"] is not None:
        lines.extend(
            [
                "",
                "## PRD",
                "",
                f"- Problem: {state['prd'].problem}",
                f"- Scope: {state['prd'].scope}",
            ]
        )
    if state["tech_doc"] is not None:
        lines.extend(
            [
                "",
                "## Technical Plan",
                "",
                f"- Approach: {state['tech_doc'].approach}",
                "- Affected files:",
                *[f"  - `{path}`" for path in state["tech_doc"].affected_files],
            ]
        )
    if state["dev_result"] is not None:
        lines.extend(
            [
                "",
                "## Developer Result",
                "",
                f"- Summary: {state['dev_result'].summary}",
                "- Files changed:",
                *[f"  - `{path}`" for path in state["dev_result"].files_changed],
                "- Test commands:",
                *[f"  - `{command}`" for command in state["dev_result"].test_commands],
                "- Notes:",
                *[f"  - {note}" for note in state["dev_result"].notes],
                "",
                "Patch: `proposed.patch`",
            ]
        )
    return "\n".join(lines) + "\n"


def _build_model_report(run_id: str) -> str:
    rows = [row for row in load_usage() if row.run_id == run_id]
    lines = [
        f"# Model Report {run_id}",
        "",
    ]
    if not rows:
        lines.extend(
            [
                "No local model usage events were found for this run.",
                "",
                "This can happen if the run failed before any agent call was logged.",
            ]
        )
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| Agent | Model | Calls | Input | Output | Total | Ms | Status |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    totals = {"calls": 0, "input": 0, "output": 0, "ms": 0}
    for row in rows:
        status = _format_status(row)
        lines.append(
            f"| {row.agent} | `{row.model}` | {row.calls} | {row.input_tokens} | "
            f"{row.output_tokens} | {row.total_tokens} | {row.duration_ms} | {status} |"
        )
        totals["calls"] += row.calls
        totals["input"] += row.input_tokens
        totals["output"] += row.output_tokens
        totals["ms"] += row.duration_ms

    lines.extend(
        [
            "",
            f"- Total calls: {totals['calls']}",
            f"- Total estimated tokens: {totals['input'] + totals['output']}",
            f"- Total duration: {totals['ms']} ms",
            "",
            "## Fallback Details",
            "",
        ]
    )
    detail_rows = [row for row in rows if row.last_detail]
    if not detail_rows:
        lines.append("- No model errors or fallback details were logged.")
    else:
        lines.extend(_format_detail(row) for row in detail_rows)
    return "\n".join(lines) + "\n"


def _format_status(row: UsageRow) -> str:
    return ", ".join(f"{name}: {count}" for name, count in sorted(row.validations.items()))


def _format_detail(row: UsageRow) -> str:
    detail = row.last_detail.replace("|", "\\|").replace("\n", " ")
    return f"- `{row.agent}` / `{row.model}`: {detail}"
