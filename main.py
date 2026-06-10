import argparse
import json
from pathlib import Path

from artifacts import write_run_artifacts
from config import DEFAULT_REQUEST, INDEX_PATH, TARGET_REPO_PATH
from graph import run_pipeline
from guardrails.evaluator import evaluate_artifact_dir, format_eval_report
from observability.token_usage import print_usage
from tools.retriever import build_index, retrieve


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Zocket agentic PM pipeline.")
    parser.add_argument("--request", default=DEFAULT_REQUEST, help="Customer request or issue text.")
    parser.add_argument("--request-file", help="Read the customer request from a file.")
    parser.add_argument("--build-index", action="store_true", help="Build the repo file index before running.")
    parser.add_argument("--retrieve-only", help="Only run retrieval for the given topic.")
    parser.add_argument("--usage", action="store_true", help="Summarize token usage from local run logs.")
    parser.add_argument("--diff-only", action="store_true", help="Run the pipeline and print only the proposed diff.")
    parser.add_argument("--evaluate", help="Evaluate an existing artifact directory.")
    args = parser.parse_args()

    if args.usage:
        print_usage()
        return

    if args.evaluate:
        report = evaluate_artifact_dir(Path(args.evaluate))
        print(format_eval_report(report))
        return

    request = args.request
    if args.request_file:
        request = Path(args.request_file).read_text(encoding="utf-8")

    if args.build_index:
        records = build_index(TARGET_REPO_PATH)
        print(f"Indexed {len(records)} files from {TARGET_REPO_PATH}")
        print(f"Index written to {INDEX_PATH}")
        return

    if args.retrieve_only:
        matches = retrieve(args.retrieve_only, TARGET_REPO_PATH)
        print(json.dumps([match.__dict__ for match in matches], indent=2))
        return

    state = run_pipeline(request)
    if args.diff_only:
        print(state.get("diff") or "")
        return

    artifacts_dir = write_run_artifacts(state)
    print(f"Artifacts written to {artifacts_dir}")
    print(json.dumps(state, default=lambda value: value.model_dump(), indent=2))


if __name__ == "__main__":
    main()
