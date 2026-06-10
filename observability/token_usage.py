import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from config import RUNS_DIR


@dataclass
class UsageRow:
    run_id: str
    agent: str
    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    duration_ms: int = 0
    validations: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    last_detail: str = ""

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def load_usage(runs_dir: Path = RUNS_DIR) -> list[UsageRow]:
    rows: dict[tuple[str, str, str], UsageRow] = {}
    if not runs_dir.exists():
        return []

    for path in sorted(runs_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            key = (
                str(event.get("run_id", path.stem)),
                str(event.get("agent", "unknown")),
                str(event.get("model", "unknown")),
            )
            row = rows.setdefault(
                key,
                UsageRow(run_id=key[0], agent=key[1], model=key[2]),
            )
            row.calls += 1
            row.input_tokens += int(event.get("input_tokens", 0))
            row.output_tokens += int(event.get("output_tokens", 0))
            row.duration_ms += int(event.get("duration_ms", 0))
            row.validations[str(event.get("validation", "unknown"))] += 1
            if event.get("detail"):
                row.last_detail = str(event["detail"])

    return sorted(rows.values(), key=lambda row: (row.run_id, row.agent, row.model))


def format_usage(rows: list[UsageRow]) -> str:
    if not rows:
        return "No run logs found yet. Run `python main.py` first."

    lines = [
        "Token usage from local run logs",
        "",
        f"{'Run ID':32}  {'Agent':12}  {'Model':28}  {'Calls':>5}  {'Input':>8}  {'Output':>8}  {'Total':>8}  {'Ms':>7}  {'Status':18}",
        "-" * 142,
    ]

    totals = defaultdict(int)
    for row in rows:
        status = ",".join(f"{name}:{count}" for name, count in sorted(row.validations.items()))
        lines.append(
            f"{row.run_id[:32]:32}  {row.agent[:12]:12}  {row.model[:28]:28}  "
            f"{row.calls:5d}  {row.input_tokens:8d}  {row.output_tokens:8d}  "
            f"{row.total_tokens:8d}  {row.duration_ms:7d}  {status[:18]:18}"
        )
        totals["calls"] += row.calls
        totals["input_tokens"] += row.input_tokens
        totals["output_tokens"] += row.output_tokens
        totals["duration_ms"] += row.duration_ms

    lines.extend(
        [
            "-" * 142,
            f"{'TOTAL':32}  {'':12}  {'':28}  "
            f"{totals['calls']:5d}  {totals['input_tokens']:8d}  {totals['output_tokens']:8d}  "
            f"{totals['input_tokens'] + totals['output_tokens']:8d}  {totals['duration_ms']:7d}  {'':18}",
        ]
    )

    details = [row for row in rows if row.last_detail]
    if details:
        lines.extend(["", "Latest details:"])
        for row in details[-8:]:
            detail = row.last_detail.replace("\n", " ")
            lines.append(f"- {row.run_id[:8]} {row.agent}/{row.model}: {detail[:180]}")
    return "\n".join(lines)


def print_usage() -> None:
    print(format_usage(load_usage()))


if __name__ == "__main__":
    print_usage()
