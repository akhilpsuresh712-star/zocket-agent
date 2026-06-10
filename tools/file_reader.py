from pathlib import Path


def read_file(repo_path: Path, file_path: str, max_lines: int = 300) -> str:
    target = (repo_path / file_path).resolve()
    repo_root = repo_path.resolve()
    if not str(target).startswith(str(repo_root)):
        raise ValueError(f"Refusing to read outside repo: {file_path}")
    if not target.exists():
        raise FileNotFoundError(file_path)

    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)

    head = max_lines // 2
    tail = max_lines - head
    omitted = len(lines) - max_lines
    return "\n".join(
        [
            *lines[:head],
            f"... [truncated {omitted} lines from the middle of {file_path}] ...",
            *lines[-tail:],
        ]
    )
