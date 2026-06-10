"""One-off A/B harness: compare Dev model qwen3-32b vs gpt-oss-120b on the default issue.

Runs each model N times as a drop-in swap (DEV_MODEL env override, fallbacks
disabled so we measure the primary model), then reports validated rate, whether
the required `command` payload field was emitted, and tokens per run.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
N = int(os.getenv("AB_N", "5"))
MODELS = {
    "qwen3-32b": "qwen/qwen3-32b",
    "gpt-oss-120b": "openai/gpt-oss-120b",
}

_KEY = re.compile(r'[(\{,]\s*["\']command["\']\s*[:,]')


def _command_field_emitted(diff: str) -> bool:
    added = []
    current = None
    for line in diff.splitlines():
        m = re.match(r"^\+\+\+ b/(.*)$", line)
        if m:
            current = m.group(1)
            continue
        if current and current.endswith(".py") and line.startswith("+") and not line.startswith("+++"):
            added.append(line[1:])
    return any(_KEY.search(l) for l in added)


def _run_once(model_id: str) -> dict:
    env = dict(os.environ)
    env["DEV_MODEL"] = model_id
    env["DEV_MODEL_FALLBACKS"] = ""  # isolate the primary model
    proc = subprocess.run(
        [PY, "main.py"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
    )
    art = None
    for line in proc.stdout.splitlines():
        if line.startswith("Artifacts written to "):
            art = Path(line.split("Artifacts written to ", 1)[1].strip())
            break
    if not art or not art.exists():
        return {"status": "ERROR", "score": 0, "max": 0, "cmd": False, "tokens": 0, "run_id": None, "err": proc.stderr[-300:]}

    state = json.loads((art / "state.json").read_text(encoding="utf-8"))
    er = state.get("eval_report") or {}
    diff = str(state.get("diff") or "")
    run_id = str(state.get("run_id", ""))
    tokens = 0
    log = ROOT / "runs" / f"{run_id}.jsonl"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            tokens += int(e.get("input_tokens", 0) or 0) + int(e.get("output_tokens", 0) or 0)
    return {
        "status": state.get("status"),
        "score": er.get("score", 0),
        "max": er.get("max_score", 0),
        "cmd": _command_field_emitted(diff),
        "tokens": tokens,
        "run_id": run_id[:8],
    }


def main() -> None:
    results: dict[str, list[dict]] = {}
    for label, model_id in MODELS.items():
        print(f"\n=== {label} ({model_id}) ===", flush=True)
        rows = []
        for i in range(N):
            r = _run_once(model_id)
            rows.append(r)
            print(
                f"  run {i+1}/{N} {r['run_id']}: status={r['status']} "
                f"score={r['score']}/{r['max']} cmd_field={r['cmd']} tokens={r['tokens']}",
                flush=True,
            )
        results[label] = rows

    print("\n\n================ SUMMARY ================")
    print(f"{'model':<14} {'validated':>10} {'cmd_field':>10} {'avg_score':>10} {'avg_tokens':>11}")
    for label, rows in results.items():
        ok = [r for r in rows if r["status"] != "ERROR"]
        validated = sum(1 for r in ok if r["status"] == "validated")
        cmd = sum(1 for r in ok if r["cmd"])
        avg_score = (sum(r["score"] for r in ok) / len(ok)) if ok else 0
        avg_tokens = (sum(r["tokens"] for r in ok) / len(ok)) if ok else 0
        print(f"{label:<14} {f'{validated}/{len(rows)}':>10} {f'{cmd}/{len(rows)}':>10} {avg_score:>10.0f} {avg_tokens:>11.0f}")


if __name__ == "__main__":
    main()
