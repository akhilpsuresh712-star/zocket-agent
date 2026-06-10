import ast
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SymbolBlock:
    qualname: str
    kind: str
    start: int
    end: int
    score: int


STOPWORDS = {
    "according",
    "affected",
    "behavior",
    "body",
    "change",
    "compatible",
    "construction",
    "field",
    "fields",
    "file",
    "logic",
    "message",
    "modify",
    "payload",
    "remaining",
    "request",
    "scope",
    "separate",
    "tests",
    "update",
}


def read_symbol_context(
    repo_path: Path,
    file_path: str,
    query: str,
    *,
    max_symbols: int = 3,
) -> str:
    target = _safe_target(repo_path, file_path)
    if target.suffix != ".py":
        return ""

    text = target.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return ""

    terms = _terms(query)
    if not terms:
        return ""

    symbols = _collect_symbols(tree, lines, terms)
    selected = _select_symbols(symbols, terms=terms, max_symbols=max_symbols)
    if not selected:
        return ""

    blocks: list[str] = []
    for symbol in selected:
        snippet = lines[symbol.start - 1 : symbol.end]
        blocks.append(f"# {file_path}:{symbol.start}-{symbol.end} symbol={symbol.qualname}")
        blocks.append(_line_numbered(snippet, start_line=symbol.start))
    return "\n...\n".join(blocks)


def select_symbol_name(repo_path: Path, file_path: str, query: str) -> str | None:
    target = _safe_target(repo_path, file_path)
    if target.suffix != ".py":
        return None

    text = target.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None

    terms = _terms(query)
    if not terms:
        return None
    symbols = _collect_symbols(tree, lines, terms)
    selected = _select_symbols(symbols, terms=terms, max_symbols=1)
    return selected[0].qualname if selected else None


def replace_symbol(
    repo_path: Path,
    file_path: str,
    symbol: str,
    replacement_code: str,
) -> tuple[str, str]:
    target = _safe_target(repo_path, file_path)
    if target.suffix != ".py":
        raise ValueError(f"Symbol replacement only supports Python files: {file_path}")

    before = target.read_text(encoding="utf-8", errors="replace")
    line_ending = "\r\n" if "\r\n" in before else "\n"
    lines = before.splitlines()
    block = find_symbol_block(repo_path, file_path, symbol)
    original_lines = lines[block.start - 1 : block.end]
    replacement_lines = _normalize_replacement_indent(
        original_lines,
        _prepare_replacement_lines(replacement_code),
    )
    after_lines = lines[: block.start - 1] + replacement_lines + lines[block.end :]
    after = line_ending.join(after_lines) + (line_ending if before.endswith(("\n", "\r\n")) else "")
    ast.parse(after, filename=file_path)
    return before, after


def find_symbol_block(repo_path: Path, file_path: str, symbol: str) -> SymbolBlock:
    target = _safe_target(repo_path, file_path)
    text = target.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    tree = ast.parse(text)
    for block in _collect_all_symbols(tree, lines):
        if block.qualname == symbol:
            return block
    raise ValueError(f"Could not find symbol {symbol!r} in {file_path}")


def _safe_target(repo_path: Path, file_path: str) -> Path:
    repo_root = repo_path.resolve()
    target = (repo_root / file_path).resolve()
    try:
        target.relative_to(repo_root)
    except ValueError as exc:
        raise ValueError(f"Refusing to read outside repo: {file_path}") from exc
    if not target.exists():
        raise FileNotFoundError(file_path)
    return target


def _collect_all_symbols(tree: ast.AST, lines: list[str]) -> list[SymbolBlock]:
    symbols: list[SymbolBlock] = []

    def visit(node: ast.AST, parents: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                qualname = ".".join([*parents, child.name])
                symbols.append(_symbol_block(child, qualname, "class", lines, score=0))
                visit(child, [*parents, child.name])
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = ".".join([*parents, child.name])
                kind = "method" if parents else "function"
                symbols.append(_symbol_block(child, qualname, kind, lines, score=0))
                visit(child, [*parents, child.name])
            else:
                visit(child, parents)

    visit(tree, [])
    return symbols


def _collect_symbols(tree: ast.AST, lines: list[str], terms: list[str]) -> list[SymbolBlock]:
    symbols: list[SymbolBlock] = []

    def visit(node: ast.AST, parents: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                qualname = ".".join([*parents, child.name])
                symbols.append(_score_symbol(child, qualname, "class", lines, terms))
                visit(child, [*parents, child.name])
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = ".".join([*parents, child.name])
                kind = "method" if parents else "function"
                symbols.append(_score_symbol(child, qualname, kind, lines, terms))
                visit(child, [*parents, child.name])
            else:
                visit(child, parents)

    visit(tree, [])
    return [symbol for symbol in symbols if symbol.score > 0]


def _score_symbol(
    node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
    qualname: str,
    kind: str,
    lines: list[str],
    terms: list[str],
) -> SymbolBlock:
    start = _node_start(node)
    end = max(start, getattr(node, "end_lineno", start))
    snippet = "\n".join(lines[start - 1 : end]).lower()
    name_terms = _split_symbol(qualname)

    score = 0
    score += 8 * sum(1 for term in terms if term in name_terms)
    score += min(10, sum(1 for term in terms if term in snippet))
    normalized_query = " ".join(terms)
    normalized_name = " ".join(name_terms)
    if normalized_name and normalized_name in normalized_query:
        score += 20
    if kind in {"function", "method"}:
        score += 2
    return SymbolBlock(qualname=qualname, kind=kind, start=start, end=end, score=score)


def _symbol_block(
    node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
    qualname: str,
    kind: str,
    lines: list[str],
    *,
    score: int,
) -> SymbolBlock:
    start = _node_start(node)
    end = max(start, getattr(node, "end_lineno", start))
    return SymbolBlock(qualname=qualname, kind=kind, start=start, end=end, score=score)


def _node_start(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    decorator_lines = [decorator.lineno for decorator in getattr(node, "decorator_list", [])]
    return max(1, min([getattr(node, "lineno", 1), *decorator_lines]))


def _select_symbols(symbols: list[SymbolBlock], *, terms: list[str], max_symbols: int) -> list[SymbolBlock]:
    method_symbols = [symbol for symbol in symbols if symbol.kind in {"function", "method"}]
    filtered_symbols = [
        symbol
        for symbol in symbols
        if not (
            symbol.kind == "class"
            and any(
                child.start >= symbol.start and child.end <= symbol.end and child.score > 0
                for child in method_symbols
            )
        )
    ]
    name_matched_terms = {
        term
        for term in terms
        if any(term in _split_symbol(symbol.qualname) for symbol in filtered_symbols)
    }
    if name_matched_terms:
        name_filtered = [
            symbol
            for symbol in filtered_symbols
            if any(term in _split_symbol(symbol.qualname) for term in name_matched_terms)
        ]
        if name_filtered:
            filtered_symbols = name_filtered

    ranked = sorted(
        filtered_symbols,
        key=lambda symbol: (
            symbol.score,
            1 if symbol.kind in {"function", "method"} else 0,
            -(symbol.end - symbol.start),
        ),
        reverse=True,
    )
    selected: list[SymbolBlock] = []
    for symbol in ranked:
        if any(_overlaps(symbol, existing) for existing in selected):
            continue
        selected.append(symbol)
        if len(selected) >= max_symbols:
            break
    return sorted(selected, key=lambda symbol: symbol.start)


def _overlaps(left: SymbolBlock, right: SymbolBlock) -> bool:
    return left.start <= right.end and left.end >= right.start


def _terms(text: str) -> list[str]:
    seen: set[str] = set()
    terms: list[str] = []
    for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_]{2,}", text):
        for part in _split_symbol(token):
            if part in STOPWORDS or part in seen:
                continue
            seen.add(part)
            terms.append(part)
    return terms[:40]


def _split_symbol(text: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    raw_parts = re.split(r"[^a-zA-Z0-9]+", spaced)
    return [part.lower() for part in raw_parts if len(part) >= 3]


def _prepare_replacement_lines(replacement_code: str) -> list[str]:
    text = replacement_code.strip()
    match = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL)
    if match:
        text = match.group(1).strip()
    text = textwrap.dedent(text).strip("\n")
    lines = [re.sub(r"^\s*\d+:\s?", "", line.rstrip()) for line in text.splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        raise ValueError("replacement_code was empty after cleanup")
    return lines


def _indent_width(line: str) -> int:
    return len(line) - len(line.lstrip())


def _normalize_replacement_indent(original_lines: list[str], replacement_lines: list[str]) -> list[str]:
    """Re-base the model's replacement onto the original symbol's indentation.

    The model often returns the symbol header (decorators / def / class) re-based
    to column 0 while leaving the body at its original absolute indentation. A
    uniform shift would then over-indent the body (e.g. header at 4, body at 12).
    Instead, we anchor the header to the original header indent and re-derive the
    body indentation from the file's own indent unit, preserving the body's
    internal nesting structure.
    """
    original_nonblank = [line for line in original_lines if line.strip()]
    replacement_nonblank = [line for line in replacement_lines if line.strip()]
    if not original_nonblank or not replacement_nonblank:
        return replacement_lines

    target_header = original_nonblank[0][: _indent_width(original_nonblank[0])]
    target_header_width = len(target_header)

    # Indent unit (one nesting level) as used by the original symbol in the file.
    original_body_widths = [
        _indent_width(line) for line in original_nonblank[1:] if _indent_width(line) > target_header_width
    ]
    unit = (min(original_body_widths) - target_header_width) if original_body_widths else 4
    if unit <= 0:
        unit = 4
    target_body_base = target_header_width + unit

    # The header = leading decorators + the def/class signature line. The model may
    # return these at inconsistent indents; they must all land on target_header.
    signature_index: int | None = None
    for index, line in enumerate(replacement_lines):
        if line.lstrip().startswith(("def ", "async def ", "class ")):
            signature_index = index
            break

    if signature_index is not None:
        body_widths = [
            _indent_width(line) for line in replacement_lines[signature_index + 1 :] if line.strip()
        ]
    else:
        body_widths = [_indent_width(line) for line in replacement_nonblank[1:]]
    model_body_base = min(body_widths) if body_widths else None

    fixed_lines: list[str] = []
    for index, line in enumerate(replacement_lines):
        if not line.strip():
            fixed_lines.append("")
            continue
        content = line.lstrip()
        is_header = (
            (signature_index is not None and index <= signature_index)
            or (signature_index is None and content.startswith("@"))
            or model_body_base is None
        )
        if is_header:
            fixed_lines.append(target_header + content)
        else:
            relative = max(0, _indent_width(line) - model_body_base)
            fixed_lines.append(" " * (target_body_base + relative) + content)
    return fixed_lines


def _line_numbered(lines: list[str], start_line: int = 1) -> str:
    width = len(str(start_line + len(lines)))
    return "\n".join(f"{line_no:>{width}}: {line}" for line_no, line in enumerate(lines, start=start_line))
