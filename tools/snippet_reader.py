from pathlib import Path


def _safe_target(repo_path: Path, file_path: str) -> Path:
    target = (repo_path / file_path).resolve()
    repo_root = repo_path.resolve()
    if not str(target).startswith(str(repo_root)):
        raise ValueError(f"Refusing to read outside repo: {file_path}")
    if not target.exists():
        raise FileNotFoundError(file_path)
    return target


def read_anchored_snippets(
    repo_path: Path,
    file_path: str,
    anchors: list[str],
    *,
    context_lines: int = 35,
) -> str:
    target = _safe_target(repo_path, file_path)
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    windows: list[tuple[int, int]] = []

    for anchor in anchors:
        for index, line in enumerate(lines):
            if anchor in line:
                start = max(0, index - context_lines)
                end = min(len(lines), index + context_lines + 1)
                windows.append((start, end))
                break

    if not windows:
        return _line_numbered(lines[: min(len(lines), context_lines * 2)])

    windows.sort()
    merged: list[tuple[int, int]] = []
    for start, end in windows:
        if merged and start <= merged[-1][1] + 3:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    blocks: list[str] = []
    for start, end in merged:
        blocks.append(f"# {file_path}:{start + 1}-{end}")
        blocks.append(_line_numbered(lines[start:end], start_line=start + 1))
    return "\n...\n".join(blocks)


def _line_numbered(lines: list[str], start_line: int = 1) -> str:
    width = len(str(start_line + len(lines)))
    return "\n".join(f"{line_no:>{width}}: {line}" for line_no, line in enumerate(lines, start=start_line))
