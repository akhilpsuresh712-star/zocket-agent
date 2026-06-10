from uuid import uuid4

from agents.dev_agent import DevAgent
from agents.em_agent import EMAgent
from agents.pm_agent import PMAgent
from config import MAX_EVALUATOR_RETRIES, TARGET_REPO_PATH
from guardrails import validate_paths
from guardrails.evaluator import evaluate_state, eval_report_passed
from observability import traced
from schemas import EvalReport, PipelineState


def _initial_state(request: str, run_id: str) -> PipelineState:
    return {
        "request": request,
        "prd": None,
        "tech_doc": None,
        "dev_result": None,
        "eval_report": None,
        "evaluator_feedback": None,
        "evaluator_retry_count": 0,
        "diff": None,
        "artifacts_dir": None,
        "run_id": run_id,
        "error": None,
        "status": "running",
        "worktree": None,
        "worktree_test": None,
    }


@traced(name="langgraph.pm_node", run_type="chain", tags=["zocket-agent", "langgraph"])
def _pm_node(state: PipelineState) -> dict[str, object]:
    return {"prd": PMAgent(run_id=state["run_id"]).run(state["request"])}


@traced(name="langgraph.em_node", run_type="chain", tags=["zocket-agent", "langgraph"])
def _em_node(state: PipelineState) -> dict[str, object]:
    if state["prd"] is None:
        raise ValueError("Cannot run EM agent before PRD is available.")
    return {"tech_doc": EMAgent(run_id=state["run_id"]).run(state["prd"])}


@traced(name="langgraph.validate_paths_node", run_type="tool", tags=["zocket-agent", "guardrail"])
def _validate_paths_node(state: PipelineState) -> dict[str, object]:
    if state["tech_doc"] is None:
        raise ValueError("Cannot validate paths before TechDoc is available.")
    missing_paths = validate_paths(state["tech_doc"], TARGET_REPO_PATH)
    if missing_paths:
        raise FileNotFoundError(f"EM agent returned missing paths: {missing_paths}")
    return {}


@traced(name="langgraph.dev_node", run_type="chain", tags=["zocket-agent", "langgraph"])
def _dev_node(state: PipelineState) -> dict[str, object]:
    if state["tech_doc"] is None:
        raise ValueError("Cannot run Dev agent before TechDoc is available.")
    dev_result = DevAgent(run_id=state["run_id"]).run(
        state["tech_doc"],
        evaluator_feedback=state.get("evaluator_feedback"),
    )
    previous_dev_result = state.get("dev_result")
    if (
        state.get("evaluator_feedback")
        and previous_dev_result is not None
        and _has_patch(previous_dev_result)
        and not _has_patch(dev_result)
    ):
        return {
            "dev_result": previous_dev_result,
            "diff": previous_dev_result.proposed_diff,
            "evaluator_feedback": None,
        }
    return {
        "dev_result": dev_result,
        "diff": dev_result.proposed_diff,
        "evaluator_feedback": None,
    }


def _has_patch(dev_result: object) -> bool:
    if isinstance(dev_result, dict):
        proposed_diff = dev_result.get("proposed_diff", "")
    else:
        proposed_diff = getattr(dev_result, "proposed_diff", "")
    return bool(str(proposed_diff).strip()) and str(proposed_diff).strip() != "NO_SAFE_PATCH_GENERATED"


@traced(name="langgraph.evaluator_node", run_type="chain", tags=["zocket-agent", "evaluator"])
def _evaluator_node(state: PipelineState) -> dict[str, object]:
    report = evaluate_state(state)
    if eval_report_passed(report):
        return {
            "eval_report": report,
            "evaluator_feedback": None,
            "status": "validated",
        }

    feedback = _build_evaluator_feedback(report)
    if state.get("evaluator_retry_count", 0) < MAX_EVALUATOR_RETRIES:
        return {
            "eval_report": report,
            "evaluator_feedback": feedback,
            "evaluator_retry_count": state.get("evaluator_retry_count", 0) + 1,
            "status": "running",
        }

    return {
        "eval_report": report,
        "evaluator_feedback": feedback,
        "status": "needs_review",
    }


def _build_evaluator_feedback(report: EvalReport) -> str:
    failed_checks = [check for check in report.checks if check.status == "fail"]
    if not failed_checks:
        failed_checks = [check for check in report.checks if check.status == "warn"]

    lines = [
        "The previous Dev attempt did not pass evaluator validation.",
        f"Score: {report.score}/{report.max_score}, grade: {report.grade}",
        "Failed checks:",
    ]
    for check in failed_checks[:3]:
        lines.append(f"- {check.name}: {check.details}")
    lines.append(
        "Return a repaired DevResult using structured edits only. Prefer a smaller patch that passes these checks. If safe repair is not possible from context, return no edits and explain why."
    )
    return "\n".join(lines)


def _route_after_evaluator(state: PipelineState) -> str:
    if state.get("status") == "running" and state.get("evaluator_feedback"):
        return "dev"
    return "end"


def _run_manual_graph(state: PipelineState) -> PipelineState:
    state.update(_pm_node(state))
    state.update(_em_node(state))
    state.update(_validate_paths_node(state))
    state.update(_dev_node(state))
    state.update(_evaluator_node(state))
    while state.get("status") == "running" and state.get("evaluator_feedback"):
        state.update(_dev_node(state))
        state.update(_evaluator_node(state))
    return state


def _run_langgraph(state: PipelineState) -> PipelineState:
    try:
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, StateGraph
    except Exception:
        return _run_manual_graph(state)

    builder = StateGraph(PipelineState)
    builder.add_node("pm", _pm_node)
    builder.add_node("em", _em_node)
    builder.add_node("validate_paths", _validate_paths_node)
    builder.add_node("dev", _dev_node)
    builder.add_node("evaluator", _evaluator_node)
    builder.add_edge(START, "pm")
    builder.add_edge("pm", "em")
    builder.add_edge("em", "validate_paths")
    builder.add_edge("validate_paths", "dev")
    builder.add_edge("dev", "evaluator")
    builder.add_conditional_edges(
        "evaluator",
        _route_after_evaluator,
        {
            "dev": "dev",
            "end": END,
        },
    )

    app = builder.compile(checkpointer=InMemorySaver())
    result = app.invoke(
        state,
        config={"configurable": {"thread_id": state["run_id"]}},
    )
    return result


@traced(
    name="zocket_pipeline",
    run_type="chain",
    tags=["zocket-agent", "pipeline"],
    metadata={"orchestrator": "langgraph"},
)
def run_pipeline(request: str) -> PipelineState:
    run_id = uuid4().hex
    state = _initial_state(request, run_id)

    try:
        state = _run_langgraph(state)
    except Exception as exc:
        state["error"] = str(exc)
        state["status"] = "failed"

    return state
