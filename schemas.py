import re
from typing import Literal, Optional, TypedDict

from pydantic import BaseModel, Field, field_validator


class PRD(BaseModel):
    problem: str = Field(..., min_length=10)
    scope: str = Field(..., min_length=10)
    acceptance_criteria: list[str] = Field(..., min_length=1)
    out_of_scope: list[str] = Field(default_factory=list)
    affected_subsystem: str = Field(..., min_length=2)


class Task(BaseModel):
    description: str = Field(..., min_length=5)
    file_path: str = Field(..., min_length=1)
    change_type: Literal["add", "modify", "delete"]


class TechDoc(BaseModel):
    affected_files: list[str] = Field(..., min_length=1)
    approach: str = Field(..., min_length=10)
    risks: list[str] = Field(default_factory=list)
    task_breakdown: list[Task] = Field(..., min_length=1)


class FileEdit(BaseModel):
    file_path: str = Field(..., min_length=1)
    old_lines: list[str] = Field(..., min_length=1)
    new_lines: list[str] = Field(..., min_length=1)

    @field_validator("old_lines", "new_lines", mode="before")
    @classmethod
    def coerce_multiline_string(cls, value: object) -> object:
        if isinstance(value, str):
            return value.splitlines()
        return value

    @field_validator("old_lines", "new_lines", mode="after")
    @classmethod
    def split_embedded_line_breaks(cls, value: list[str]) -> list[str]:
        flattened: list[str] = []
        for line in value:
            flattened.extend(line.splitlines() or [""])
        return flattened

    @field_validator("old_lines", mode="after")
    @classmethod
    def dedupe_consecutive_old_lines(cls, value: list[str]) -> list[str]:
        deduped: list[str] = []
        previous_normalized: str | None = None
        for line in value:
            normalized = _normalize_context_line(line)
            if normalized == previous_normalized:
                continue
            deduped.append(line)
            previous_normalized = normalized
        return deduped


class SymbolEdit(BaseModel):
    file_path: str = Field(..., min_length=1)
    symbol: str = Field(..., min_length=1)
    replacement_code: str = Field(..., min_length=10)

    @field_validator("replacement_code", mode="before")
    @classmethod
    def clean_replacement_code(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        cleaned = value.strip()
        match = re.search(r"```(?:python)?\s*(.*?)```", cleaned, flags=re.DOTALL)
        if match:
            cleaned = match.group(1).strip()
        lines = [re.sub(r"^\s*\d+:\s?", "", line.rstrip()) for line in cleaned.splitlines()]
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        return "\n".join(lines)


class DevSymbolLLMOutput(BaseModel):
    summary: str = Field(..., min_length=10)
    edits: list[SymbolEdit] = Field(..., min_length=1)
    test_commands: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class DevLLMOutput(BaseModel):
    summary: str = Field(..., min_length=10)
    edits: list[FileEdit] = Field(..., min_length=1)
    test_commands: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class DevResult(BaseModel):
    summary: str = Field(..., min_length=10)
    files_changed: list[str] = Field(..., min_length=1)
    proposed_diff: str = ""
    proposed_diff_lines: list[str] = Field(default_factory=list)
    edits: list[FileEdit] = Field(default_factory=list)
    test_commands: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    worktree_diff: str = ""


class EvalCheck(BaseModel):
    name: str
    status: Literal["pass", "fail", "warn"]
    score: int
    max_score: int
    details: str


class EvalReport(BaseModel):
    run_id: str
    score: int
    max_score: int
    grade: str
    checks: list[EvalCheck]
    notes: list[str] = Field(default_factory=list)


class PipelineState(TypedDict):
    request: str
    prd: Optional[PRD]
    tech_doc: Optional[TechDoc]
    dev_result: Optional[DevResult]
    eval_report: Optional[EvalReport]
    evaluator_feedback: Optional[str]
    evaluator_retry_count: int
    diff: Optional[str]
    artifacts_dir: Optional[str]
    run_id: str
    error: Optional[str]
    status: str
    worktree: Optional[dict]
    worktree_test: Optional[dict]


def _normalize_context_line(line: str) -> str:
    return re.sub(r"^\s*\d+:\s?", "", line).strip()
