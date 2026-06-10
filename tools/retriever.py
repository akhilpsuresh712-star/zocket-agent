import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from config import INDEX_PATH
from tools.file_reader import read_file


IGNORED_DIRS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "node_modules",
}

STOPWORDS = {
    "current",
    "have",
    "itself",
    "puts",
    "should",
    "that",
    "with",
}


@dataclass
class FileRecord:
    path: str
    preview: str


def _list_files_with_rg(repo_path: Path) -> list[str] | None:
    try:
        result = subprocess.run(
            ["rg", "--files"],
            cwd=repo_path,
            text=True,
            capture_output=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _list_files_with_walk(repo_path: Path) -> list[str]:
    files: list[str] = []
    for root, dirs, names in os.walk(repo_path):
        dirs[:] = [name for name in dirs if name not in IGNORED_DIRS]
        for name in names:
            path = Path(root) / name
            files.append(path.relative_to(repo_path).as_posix())
    return files


def build_index(repo_path: Path, index_path: Path = INDEX_PATH) -> list[FileRecord]:
    repo_path = repo_path.resolve()
    file_paths = _list_files_with_rg(repo_path) or _list_files_with_walk(repo_path)
    records: list[FileRecord] = []

    for file_path in file_paths:
        normalized = file_path.replace("\\", "/")
        try:
            preview = "\n".join(read_file(repo_path, normalized, max_lines=30).splitlines()[:30])
        except (UnicodeDecodeError, OSError, ValueError):
            preview = ""
        records.append(FileRecord(path=normalized, preview=preview))

    index_path.write_text(
        json.dumps([record.__dict__ for record in records], indent=2),
        encoding="utf-8",
    )
    return records


def load_index(index_path: Path = INDEX_PATH) -> list[FileRecord]:
    raw = json.loads(index_path.read_text(encoding="utf-8"))
    return [FileRecord(**item) for item in raw]


def retrieve(topic: str, repo_path: Path, top_k: int = 15, index_path: Path = INDEX_PATH) -> list[FileRecord]:
    if not index_path.exists():
        build_index(repo_path, index_path=index_path)

    records = load_index(index_path)
    terms = [
        term
        for term in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", topic.lower())
        if term not in STOPWORDS
    ]

    def score(record: FileRecord) -> int:
        haystack_path = record.path.lower()
        haystack_preview = record.preview.lower()
        path_score = sum(2 for term in terms if term and term in haystack_path)
        preview_score = sum(1 for term in terms if term and term in haystack_preview)
        return path_score + preview_score

    ranked = [record for record in sorted(records, key=score, reverse=True) if score(record) > 0][:top_k]
    return [
        FileRecord(path=record.path, preview=_matched_preview(repo_path, record, terms))
        for record in ranked
    ]


def _matched_preview(repo_path: Path, record: FileRecord, terms: list[str]) -> str:
    target = (repo_path / record.path).resolve()
    if not target.exists() or not str(target).startswith(str(repo_path.resolve())):
        return record.preview

    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return record.preview

    windows: list[tuple[int, int, int]] = []
    for index, line in enumerate(lines):
        lowered = line.lower()
        score = sum(1 for term in terms if term and term in lowered)
        if score:
            windows.append((score, max(0, index - 8), min(len(lines), index + 9)))

    if not windows:
        return record.preview

    selected: list[tuple[int, int]] = []
    for _, start, end in sorted(windows, reverse=True):
        if len(selected) >= 4:
            break
        if any(start <= selected_end and end >= selected_start for selected_start, selected_end in selected):
            continue
        selected.append((start, end))
    selected.sort()

    blocks: list[str] = []
    for start, end in selected:
        blocks.append(f"# {record.path}:{start + 1}-{end}")
        blocks.extend(f"{line_no}: {line}" for line_no, line in enumerate(lines[start:end], start=start + 1))
    return "\n".join(blocks)
