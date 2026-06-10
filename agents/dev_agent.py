import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

from agents.base import BaseAgent
from config import (
    DEV_JSON_MODE,
    DEV_MODEL,
    DEV_MODEL_FALLBACKS,
    MAX_AGENT_RETRIES,
    MAX_DEV_RETRIES,
    TARGET_REPO_PATH,
)
from guardrails import validate_output
from observability import traced
from schemas import DevLLMOutput, DevResult, DevSymbolLLMOutput, FileEdit, TechDoc
from tools.symbol_reader import read_symbol_context, replace_symbol, select_symbol_name


DEV_SYSTEM_PROMPT = """\
/no_think
You are the Developer agent in a PM -> EM -> Developer code pipeline.
Use the technical design and repository context to produce structured edits.

Return only JSON with these keys:
- summary: string describing what you changed and why
- edits: list of objects, each with:
  - file_path: repository-relative path
  - old_lines: exact lines to replace, copied from context
  - new_lines: replacement lines
- test_commands: list of shell commands
- notes: list of strings

Rules:
- Do not claim the patch has been applied.
- Do not mutate the target repository.
- Do not use placeholder diffs.
- Do not return prose outside the JSON object.
- Do not include or hand-write a diff.
- Use `edits` only. Every edit must include file_path, old_lines, and new_lines.
- Copy old_lines exactly from the provided context.
- Context lines may be prefixed with `123:` line numbers; do not include that prefix in old_lines/new_lines.
- Limit the patch to at most 3 focused edits.
- Prefer the source change and one direct test change; edit docs only when the technical design requires it and enough context is present.
- Do not introduce new classes, constants, functions, imports, interfaces, settings, or enum values unless that symbol already appears in the repository context.
- Modify existing behavior in the selected implementation file; do not satisfy a behavior request by changing only comments, examples, docs, fixtures, or tests.
- Tests must assert the behavior or payload being requested, not unrelated response messages or placeholder values.
- Documentation edits must update the existing relevant section in place; never duplicate an existing heading or whole section.
- When editing Python collection entries, preserve required trailing commas.
- When requirements ask to separate one value into multiple fields, transform the source value so each output field contains only its requested portion.
- If a safe implementation would require code outside the provided context, return no edits and explain the missing context in notes.
- If you are not confident a safe patch can be produced from the provided context, explain that in notes and still return your best minimal artifact.
"""


DEV_SYMBOL_SYSTEM_PROMPT = """\
/no_think
You are the Developer agent in a PM -> EM -> Developer code pipeline.
Rewrite bounded Python symbols. Do not generate raw patches.

Return only JSON with these keys:
- summary: string
- edits: list of objects, each with:
  - file_path: repository-relative path
  - symbol: exact symbol name provided in the prompt
  - replacement_code: full replacement symbol, including decorators and the def/class line
- test_commands: list of shell commands
- notes: list of strings

Rules:
- Return exactly one edit for each requested symbol.
- replacement_code must be valid Python and must include the full symbol block.
- Preserve existing imports and public interfaces unless the requested change requires otherwise.
- Do not edit tests, docs, fixtures, or unrelated symbols in this response.
- Do not include markdown fences unless they are inside the JSON string value.
- Do not return prose outside the JSON object.
"""


class DevAgent(BaseAgent):
    agent_name = "dev_agent"
    model_name = DEV_MODEL

    @traced(name="dev_agent.run", run_type="chain", tags=["zocket-agent", "dev"])
    def run(self, tech_doc: TechDoc, evaluator_feedback: str | None = None) -> DevResult:
        worktree_result = subprocess.run(
            ["git", "diff", "--", *tech_doc.affected_files],
            cwd=TARGET_REPO_PATH,
            text=True,
            capture_output=True,
            check=False,
        )
        symbol_targets = self._select_symbol_targets(tech_doc)
        if symbol_targets:
            symbol_result = self._run_symbol_rewrite_or_none(
                tech_doc,
                symbol_targets,
                evaluator_feedback,
            )
            if symbol_result:
                symbol_result.worktree_diff = worktree_result.stdout
                return symbol_result
            failure_result = self._safe_symbol_failure_result(tech_doc, symbol_targets)
            failure_result.worktree_diff = worktree_result.stdout
            return failure_result

        context = self._build_context(tech_doc)
        prompt = self._build_prompt(tech_doc, context, evaluator_feedback)
        dev_result = self._run_llm_or_fallback(
            prompt,
            tech_doc,
            repair_mode=bool(evaluator_feedback),
        )
        dev_result.worktree_diff = worktree_result.stdout
        return dev_result

    def _run_symbol_rewrite_or_none(
        self,
        tech_doc: TechDoc,
        targets: list[dict[str, str]],
        evaluator_feedback: str | None = None,
    ) -> DevResult | None:
        corrective = ""
        for retry_count in range(2):
            prompt = self._build_symbol_prompt(tech_doc, targets, evaluator_feedback, corrective)
            started_at = time.perf_counter()
            try:
                raw = self.groq_chat(prompt, model_name=DEV_MODEL, json_mode=DEV_JSON_MODE)
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                self.log_call(
                    input_text=prompt,
                    output_text=json.dumps({"fallback_reason": detail, "next_path": "safe_symbol_failure"}),
                    started_at=started_at,
                    validation="model_error",
                    retry_count=retry_count,
                    model_name=DEV_MODEL,
                    detail=detail,
                )
                corrective = detail
                continue

            symbol_output, corrective = validate_output(raw, DevSymbolLLMOutput)
            if symbol_output is None:
                self.log_call(
                    input_text=prompt,
                    output_text=raw,
                    started_at=started_at,
                    validation="fail",
                    retry_count=retry_count,
                    model_name=DEV_MODEL,
                    detail=corrective,
                )
                continue

            try:
                dev_result = self._build_symbol_dev_result(symbol_output)
                diff_error = self._validate_proposed_diff(dev_result)
            except Exception as exc:
                corrective = (
                    f"{type(exc).__name__}: {exc}. Return the same requested symbol with a full, "
                    "valid replacement symbol including decorators and the def/class line."
                )
                self.log_call(
                    input_text=prompt,
                    output_text=raw,
                    started_at=started_at,
                    validation="fail",
                    retry_count=retry_count,
                    model_name=DEV_MODEL,
                    detail=corrective,
                )
                continue

            self.log_call(
                input_text=prompt,
                output_text=raw,
                started_at=started_at,
                validation="pass" if not diff_error else "fail",
                retry_count=retry_count,
                model_name=DEV_MODEL,
                detail=diff_error,
            )
            if diff_error:
                corrective = (
                    f"{diff_error} Return the same requested symbol with a smaller valid replacement."
                )
                continue
            dev_result.notes.append(
                "Developer source patch was generated by symbol rewrite and validated with git apply --check."
            )
            return dev_result
        return None

    def _select_symbol_targets(self, tech_doc: TechDoc) -> list[dict[str, str]]:
        query = self._symbol_query(tech_doc)
        targets: list[dict[str, str]] = []
        for file_path in tech_doc.affected_files:
            path = Path(file_path)
            lower_path = file_path.lower()
            if path.suffix != ".py" or "test" in path.name.lower() or "/test" in lower_path:
                continue
            symbol = select_symbol_name(TARGET_REPO_PATH, file_path, query)
            if not symbol:
                continue
            context = read_symbol_context(TARGET_REPO_PATH, file_path, query, max_symbols=1)
            targets.append({"file_path": file_path, "symbol": symbol, "context": context})
        return targets[:2]

    def _symbol_query(self, tech_doc: TechDoc) -> str:
        return " ".join(
            [
                tech_doc.approach,
                " ".join(task.description for task in tech_doc.task_breakdown),
            ]
        )

    def _build_symbol_prompt(
        self,
        tech_doc: TechDoc,
        targets: list[dict[str, str]],
        evaluator_feedback: str | None,
        corrective: str = "",
    ) -> str:
        prompt_parts = [
            DEV_SYMBOL_SYSTEM_PROMPT,
            "Technical design JSON:",
            tech_doc.model_dump_json(indent=2),
            "Requested symbol targets JSON:",
            json.dumps(targets, indent=2),
        ]
        if evaluator_feedback:
            prompt_parts.extend(["Evaluator feedback:", evaluator_feedback])
        if corrective:
            prompt_parts.extend(["Previous symbol rewrite failure:", corrective])
        prompt_parts.append(
            "Return JSON with summary, edits, test_commands, and notes only. "
            "Use the exact file_path and symbol values from Requested symbol targets JSON."
        )
        return "\n\n".join(prompt_parts)

    def _build_symbol_dev_result(self, llm_output: DevSymbolLLMOutput) -> DevResult:
        diffs: list[str] = []
        files_changed = _unique_in_order([edit.file_path for edit in llm_output.edits])
        for edit in llm_output.edits:
            before, after = replace_symbol(
                TARGET_REPO_PATH,
                edit.file_path,
                edit.symbol,
                edit.replacement_code,
            )
            diffs.append(_git_diff(edit.file_path, before, after))
        proposed_diff = "\n".join(diff for diff in diffs if diff.strip())
        test_commands = llm_output.test_commands or self._default_test_commands(files_changed)
        return DevResult(
            summary=llm_output.summary,
            files_changed=files_changed,
            proposed_diff=proposed_diff,
            test_commands=test_commands,
            notes=llm_output.notes,
        )

    def _build_context(self, tech_doc: TechDoc) -> dict[str, str]:
        context: dict[str, str] = {}
        for file_path in tech_doc.affected_files:
            context[file_path] = self._read_relevant_context(tech_doc, file_path)
        return context

    def _read_relevant_context(self, tech_doc: TechDoc, file_path: str) -> str:
        target = (TARGET_REPO_PATH / file_path).resolve()
        if not str(target).startswith(str(TARGET_REPO_PATH)) or not target.exists():
            raise FileNotFoundError(file_path)

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        query = " ".join(
            [
                tech_doc.approach,
                " ".join(task.description for task in tech_doc.task_breakdown),
                Path(file_path).stem.replace("_", " "),
            ]
        )
        symbol_context = read_symbol_context(TARGET_REPO_PATH, file_path, query)
        if symbol_context:
            return symbol_context

        terms = _keywords(query)
        windows: list[tuple[int, int, int]] = []
        for index, line in enumerate(lines):
            lowered = line.lower()
            score = sum(1 for term in terms if term in lowered)
            if score:
                start = max(0, index - 12)
                end = min(len(lines), index + 13)
                windows.append((score, start, end))

        if not windows:
            return _line_numbered(lines[:80])

        selected: list[tuple[int, int]] = []
        for _, start, end in sorted(windows, reverse=True)[:3]:
            if any(start <= existing_end and end >= existing_start for existing_start, existing_end in selected):
                continue
            selected.append((start, end))
        selected.sort()

        blocks: list[str] = []
        for start, end in selected:
            blocks.append(f"# {file_path}:{start + 1}-{end}")
            blocks.append(_line_numbered(lines[start:end], start_line=start + 1))
        return "\n...\n".join(blocks)

    def _build_prompt(
        self,
        tech_doc: TechDoc,
        context: dict[str, str],
        evaluator_feedback: str | None = None,
    ) -> str:
        prompt_parts = [
            DEV_SYSTEM_PROMPT,
            "Technical design JSON:",
            tech_doc.model_dump_json(indent=2),
            "Repository context JSON:",
            json.dumps(context, indent=2),
        ]
        if evaluator_feedback:
            prompt_parts.extend(
                [
                    "Evaluator feedback from the previous Dev attempt:",
                    evaluator_feedback,
                    (
                        "Repair the patch by addressing the evaluator failures. "
                        "Do not repeat the same invalid edit. If the evaluator reports "
                        "undefined names, syntax errors, missing tests, or missing patch "
                        "headers, return a smaller valid structured edit that fixes those issues. "
                        "If you cannot repair safely from context, return no edits and explain why."
                    ),
                ]
            )
        prompt_parts.append(
            "Return JSON with summary, edits, test_commands, and notes only. "
            "The local runner will convert your structured edits into a git-apply-checkable patch."
        )
        return "\n\n".join(prompt_parts)

    def _run_llm_or_fallback(
        self,
        prompt: str,
        tech_doc: TechDoc,
        *,
        repair_mode: bool = False,
    ) -> DevResult:
        model_candidates = [DEV_MODEL] if repair_mode else [DEV_MODEL, *DEV_MODEL_FALLBACKS]
        max_dev_retries = 0 if repair_mode else MAX_DEV_RETRIES
        max_generic_retries = 0 if repair_mode else MAX_AGENT_RETRIES
        model_attempt = 0
        for model_name in model_candidates:
            corrective = ""
            retry_count = 0
            generic_retries_used = 0
            dev_retries_used = 0
            while True:
                started_at = time.perf_counter()
                attempt_prompt = f"{prompt}\n\n{corrective}" if corrective else prompt
                try:
                    raw = self.groq_chat(attempt_prompt, model_name=model_name, json_mode=DEV_JSON_MODE)
                except Exception as exc:
                    detail = f"{type(exc).__name__}: {exc}"
                    self.log_call(
                        input_text=attempt_prompt,
                        output_text=json.dumps(
                            {
                                "fallback_reason": detail,
                                "next_model": (
                                    model_candidates[model_attempt + 1]
                                    if model_attempt + 1 < len(model_candidates)
                                    else "deterministic"
                                ),
                            }
                        ),
                        started_at=started_at,
                        validation="model_error",
                        retry_count=retry_count,
                        model_name=model_name,
                        detail=detail,
                    )
                    break

                llm_output, corrective = validate_output(raw, DevLLMOutput)
                dev_result = None
                should_retry = False
                if llm_output:
                    try:
                        dev_result = self._build_dev_result(llm_output)
                    except EditApplicationError as exc:
                        corrective = self._build_edit_failure_feedback(exc)
                        dev_result = None
                        if dev_retries_used < max_dev_retries:
                            dev_retries_used += 1
                            should_retry = True
                    except ValueError as exc:
                        corrective = (
                            "Your previous edits did not match the repository context exactly. "
                            f"{exc} Return exact old_lines copied from the context."
                        )
                        dev_result = None
                        if dev_retries_used < max_dev_retries:
                            dev_retries_used += 1
                            should_retry = True
                elif generic_retries_used < max_generic_retries:
                    generic_retries_used += 1
                    should_retry = True

                diff_error = self._validate_proposed_diff(dev_result) if dev_result else None
                if diff_error:
                    corrective = (
                        "Your previous output had an invalid patch. "
                        f"{diff_error} Return the full DevResult JSON again using structured edits copied from context."
                    )
                    if dev_retries_used < max_dev_retries:
                        dev_retries_used += 1
                        should_retry = True
                self.log_call(
                    input_text=attempt_prompt,
                    output_text=raw,
                    started_at=started_at,
                    validation="pass" if dev_result and not diff_error else "fail",
                    retry_count=retry_count,
                    model_name=model_name,
                    detail=corrective if not dev_result or diff_error else None,
                )
                if dev_result and not diff_error:
                    dev_result.notes.append(
                        "Developer patch was generated by the model and validated with git apply --check."
                    )
                    return dev_result
                if should_retry:
                    retry_count += 1
                    continue
                break
            model_attempt += 1

        started_at = time.perf_counter()
        fallback_result = self._safe_failure_result(tech_doc)
        self.log_call(
            input_text=prompt,
            output_text=fallback_result.model_dump_json(),
            started_at=started_at,
            validation="fallback",
            retry_count=0,
            model_name="deterministic",
            detail="All DevAgent model candidates failed or returned invalid patches.",
        )
        return fallback_result

    def _build_dev_result(self, llm_output: DevLLMOutput) -> DevResult:
        self._validate_edits_before_apply(llm_output.edits)
        files_changed = _unique_in_order([edit.file_path for edit in llm_output.edits])
        proposed_diff = self._build_diff_from_edits(llm_output.edits)
        test_commands = llm_output.test_commands or self._default_test_commands(files_changed)
        worktree_result = subprocess.run(
            ["git", "diff", "--", *files_changed],
            cwd=TARGET_REPO_PATH,
            text=True,
            capture_output=True,
            check=False,
        )
        return DevResult(
            summary=llm_output.summary,
            files_changed=files_changed,
            proposed_diff=proposed_diff,
            edits=llm_output.edits,
            test_commands=test_commands,
            notes=llm_output.notes,
            worktree_diff=worktree_result.stdout,
        )

    def _validate_edits_before_apply(self, edits: list[FileEdit]) -> None:
        for edit in edits:
            old_lines = [_clean_context_line(line) for line in edit.old_lines]
            duplicate_index = _first_consecutive_duplicate_index(old_lines)
            if duplicate_index is None:
                continue
            duplicate_line = old_lines[duplicate_index]
            raise EditApplicationError(
                file_path=edit.file_path,
                old_lines=old_lines,
                reason=(
                    "old_lines contains the same consecutive source line more than once after "
                    f"line-number cleanup: {duplicate_line!r}. Remove the duplicate old_lines entry "
                    "and include each source line only once."
                ),
                nearby_context=self._nearby_context_for_failed_edit(edit.file_path, old_lines),
            )

    def _default_test_commands(self, files_changed: list[str]) -> list[str]:
        test_files = [path for path in files_changed if "test" in path.lower()]
        if test_files:
            return [f"Run the target repository test suite for: {', '.join(test_files)}"]
        return ["Run the target repository tests relevant to the changed files."]

    def _build_diff_from_edits(self, edits: list[FileEdit]) -> str:
        diffs: list[str] = []
        for edit in edits:
            before = (TARGET_REPO_PATH / edit.file_path).read_text(encoding="utf-8", errors="replace")
            old_lines = [_clean_context_line(line) for line in edit.old_lines]
            new_lines = [_clean_context_line(line) for line in edit.new_lines]
            old = "\n".join(old_lines)
            new = "\n".join(new_lines)
            after = self._replace_once_flexible(before, old, new, edit.file_path, old_lines)
            diffs.append(_git_diff(edit.file_path, before, after))
        return "\n".join(diff for diff in diffs if diff.strip())

    def _replace_once_flexible(
        self,
        text: str,
        old: str,
        new: str,
        file_path: str,
        old_lines: list[str],
    ) -> str:
        line_endings = ["\n"]
        if "\r\n" in text:
            line_endings.insert(0, "\r\n")

        candidates: list[tuple[str, str]] = []
        for line_ending in line_endings:
            candidate_old = line_ending.join(old_lines)
            candidate_new = line_ending.join(new.split("\n"))
            candidates.append((candidate_old, candidate_new))
            candidates.append((candidate_old + line_ending, candidate_new))

        for candidate in candidates:
            candidate_old, candidate_new = candidate
            if candidate_old and candidate_old in text:
                trailing_newline = "\r\n" if candidate_old.endswith("\r\n") else "\n" if candidate_old.endswith("\n") else ""
                replacement = candidate_new
                if trailing_newline and not replacement.endswith(trailing_newline):
                    replacement += trailing_newline
                return text.replace(candidate_old, replacement, 1)

        indent_normalized = self._replace_by_stripped_lines(text, new, old_lines)
        if indent_normalized:
            return indent_normalized

        trimmed = self._replace_trimmed_context(text, new, file_path, old_lines, line_endings)
        if trimmed:
            return trimmed
        raise EditApplicationError(
            file_path=file_path,
            old_lines=old_lines,
            reason=f"Could not find exact old_lines snippet in {file_path}",
            nearby_context=self._nearby_context_for_failed_edit(file_path, old_lines),
        )

    def _replace_by_stripped_lines(self, text: str, new: str, old_lines: list[str]) -> str | None:
        file_lines = text.splitlines()
        old_stripped = [line.strip() for line in old_lines]
        if not old_stripped or any(not line for line in old_stripped):
            return None

        matches: list[int] = []
        width = len(old_stripped)
        for index in range(0, len(file_lines) - width + 1):
            candidate = [line.strip() for line in file_lines[index : index + width]]
            if candidate == old_stripped:
                matches.append(index)
        if len(matches) != 1:
            return None

        start = matches[0]
        end = start + width
        actual_indent = re.match(r"\s*", file_lines[start]).group(0)
        new_lines = new.split("\n")
        model_indent = ""
        for line in new_lines:
            if line.strip():
                model_indent = re.match(r"\s*", line).group(0)
                break

        adjusted_lines: list[str] = []
        for line in new_lines:
            if model_indent and line.startswith(model_indent):
                adjusted_lines.append(actual_indent + line[len(model_indent) :])
            else:
                adjusted_lines.append(line)

        line_ending = "\r\n" if "\r\n" in text else "\n"
        replacement_lines = file_lines[:start] + adjusted_lines + file_lines[end:]
        return line_ending.join(replacement_lines) + (line_ending if text.endswith(("\n", "\r\n")) else "")

    def _replace_trimmed_context(
        self,
        text: str,
        new: str,
        file_path: str,
        old_lines: list[str],
        line_endings: list[str],
    ) -> str | None:
        min_lines = max(2, len(old_lines) - 1)
        for trim_left in range(0, len(old_lines)):
            for trim_right in range(0, len(old_lines) - trim_left):
                if trim_left == 0 and trim_right == 0:
                    continue
                core_lines = old_lines[trim_left : len(old_lines) - trim_right]
                if len(core_lines) < min_lines:
                    continue
                for line_ending in line_endings:
                    core_old = line_ending.join(core_lines)
                    if not core_old:
                        continue
                    occurrence_count = text.count(core_old)
                    if occurrence_count != 1:
                        continue
                    replacement = line_ending.join(new.split("\n"))
                    if not replacement.endswith(line_ending) and core_old.endswith(line_ending):
                        replacement += line_ending
                    return text.replace(core_old, replacement, 1)
        return None

    def _build_edit_failure_feedback(self, exc: "EditApplicationError") -> str:
        payload = {
            "failed_file": exc.file_path,
            "reason": exc.reason,
            "failed_old_lines": exc.old_lines[:12],
            "nearby_context": exc.nearby_context,
            "retry_instruction": (
                "Return the full DevResult JSON again. Keep proposed_diff empty, use edits only, "
                "and copy old_lines exactly from nearby_context without line-number prefixes."
            ),
        }
        return "Your previous structured edit failed to apply:\n" + json.dumps(payload, indent=2)

    def _nearby_context_for_failed_edit(self, file_path: str, old_lines: list[str]) -> str:
        target = (TARGET_REPO_PATH / file_path).resolve()
        if not target.exists() or not str(target).startswith(str(TARGET_REPO_PATH)):
            return "No nearby context available because the file path was missing or unsafe."

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        terms = _keywords("\n".join(old_lines))
        best_index = 0
        best_score = -1
        for index, line in enumerate(lines):
            lowered = line.lower()
            score = sum(1 for term in terms if term in lowered)
            if score > best_score:
                best_index = index
                best_score = score

        start = max(0, best_index - 8)
        end = min(len(lines), best_index + 9)
        return _line_numbered(lines[start:end], start_line=start + 1)

    def _validate_proposed_diff(self, dev_result: DevResult | None) -> str | None:
        if dev_result is None:
            return None
        proposed_diff = dev_result.proposed_diff
        if not proposed_diff.startswith("diff --git "):
            return "The proposed_diff must start with a git diff header."
        for file_path in dev_result.files_changed:
            if f"diff --git a/{file_path} b/{file_path}" not in proposed_diff:
                return f"Missing diff header for {file_path}."
            if f"--- a/{file_path}" not in proposed_diff:
                return f"Missing old-file header for {file_path}."
            if f"+++ b/{file_path}" not in proposed_diff:
                return f"Missing new-file header for {file_path}."
        return self._git_apply_check(proposed_diff)

    def _git_apply_check(self, proposed_diff: str) -> str | None:
        result = subprocess.run(
            ["git", "apply", "--check", "--whitespace=nowarn", "-"],
            cwd=TARGET_REPO_PATH,
            input=proposed_diff.encode("utf-8"),
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            return None
        return result.stderr.decode("utf-8", errors="replace").strip() or "git apply --check failed."

    def _safe_failure_result(self, tech_doc: TechDoc) -> DevResult:
        return DevResult(
            summary="No safe generic patch was produced by the Developer agent.",
            files_changed=tech_doc.affected_files,
            proposed_diff="NO_SAFE_PATCH_GENERATED",
            test_commands=[
                "Review the Developer notes and rerun with more focused repository context.",
            ],
            notes=[
                "The deterministic fallback no longer contains issue-specific solution code.",
                "This result intentionally avoids pretending that an unvalidated patch is safe.",
            ],
        )

    def _safe_symbol_failure_result(
        self,
        tech_doc: TechDoc,
        targets: list[dict[str, str]],
    ) -> DevResult:
        target_descriptions = [
            f"{target['file_path']}::{target['symbol']}" for target in targets
        ]
        return DevResult(
            summary="No safe source-symbol patch was produced by the Developer agent.",
            files_changed=[target["file_path"] for target in targets],
            proposed_diff="NO_SAFE_PATCH_GENERATED",
            test_commands=[
                "Review the Developer notes and rerun the symbol rewrite with focused context.",
            ],
            notes=[
                "A Python source symbol target was selected, so legacy old_lines fallback was disabled.",
                "This prevents applyable but semantically wrong patches from editing unrelated symbols.",
                f"Selected symbol targets: {', '.join(target_descriptions)}",
                f"Original affected files: {', '.join(tech_doc.affected_files)}",
            ],
        )


class EditApplicationError(ValueError):
    def __init__(self, file_path: str, old_lines: list[str], reason: str, nearby_context: str) -> None:
        super().__init__(reason)
        self.file_path = file_path
        self.old_lines = old_lines
        self.reason = reason
        self.nearby_context = nearby_context


def _unique_in_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    unique_items: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        unique_items.append(item)
    return unique_items


def _git_diff(file_path: str, before: str, after: str) -> str:
    with tempfile.TemporaryDirectory(prefix="zocket-agent-diff-") as temp_dir:
        temp_root = Path(temp_dir)
        old_path = temp_root / "a" / file_path
        new_path = temp_root / "b" / file_path
        old_path.parent.mkdir(parents=True, exist_ok=True)
        new_path.parent.mkdir(parents=True, exist_ok=True)
        old_path.write_bytes(before.encode("utf-8"))
        new_path.write_bytes(after.encode("utf-8"))
        result = subprocess.run(
            ["git", "diff", "--no-index", "--", str(old_path), str(new_path)],
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode not in (0, 1):
            raise RuntimeError(result.stderr.strip() or f"git diff failed for {file_path}")
    return _normalize_git_diff_paths(result.stdout, file_path)


def _normalize_git_diff_paths(diff_text: str, file_path: str) -> str:
    lines: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            lines.append(f"diff --git a/{file_path} b/{file_path}")
        elif line.startswith("--- "):
            lines.append(f"--- a/{file_path}")
        elif line.startswith("+++ "):
            lines.append(f"+++ b/{file_path}")
        else:
            lines.append(line)
    return "\n".join(lines) + ("\n" if diff_text else "")


def _clean_context_line(line: str) -> str:
    cleaned = line.rstrip("\n")
    return re.sub(r"^\s*\d+:\s?", "", cleaned)


def _first_consecutive_duplicate_index(lines: list[str]) -> int | None:
    previous: str | None = None
    for index, line in enumerate(lines):
        normalized = line.strip()
        if normalized and normalized == previous:
            return index
        previous = normalized
    return None


def _keywords(text: str) -> list[str]:
    stopwords = {
        "according",
        "change",
        "field",
        "fields",
        "format",
        "logic",
        "modify",
        "payload",
        "requirements",
        "separate",
        "tests",
        "update",
        "validating",
    }
    terms: list[str] = []
    for term in re.findall(r"[a-zA-Z][a-zA-Z0-9_]{3,}", text.lower()):
        if term in stopwords or term in terms:
            continue
        terms.append(term)
    return terms[:24]


def _line_numbered(lines: list[str], start_line: int = 1) -> str:
    width = len(str(start_line + len(lines)))
    return "\n".join(f"{line_no:>{width}}: {line}" for line_no, line in enumerate(lines, start=start_line))
