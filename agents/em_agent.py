import json
import time

from agents.base import BaseAgent
from config import EM_MODEL, EM_MODEL_FALLBACKS, MAX_AGENT_RETRIES, RETRIEVAL_TOP_K, TARGET_REPO_PATH
from guardrails import validate_output, validate_paths
from observability import traced
from schemas import PRD, Task, TechDoc
from tools.retriever import retrieve


EM_SYSTEM_PROMPT = """\
You are the EM agent in a PM -> EM -> Developer code pipeline.
Turn the PRD and retrieved repository context into a concise technical design.

Return only JSON with these keys:
- affected_files: list of real repository-relative file paths
- approach: string
- risks: list of strings
- task_breakdown: list of objects with description, file_path, change_type

Use only paths from the retrieved files or the required files listed in the prompt.
Do not invent files. Prefer the smallest focused change set.
Limit affected_files to the files needed for the implementation, usually 1-3 files.

You are responsible for deciding each candidate file's role from its path and preview:
implementation, test, documentation, fixture/data, asset, or unrelated.
For behavior changes, choose at least one implementation/source file unless the PRD is explicitly test-only or docs-only.
Choose test files when they verify the behavior. Choose docs/fixtures/data/assets only as secondary files when the PRD requires them.
Do not produce a docs-only or fixtures-only implementation plan for a runtime behavior bug when source/test candidates are present.
Before returning, internally verify that affected_files gives the Developer enough source context to change behavior and enough test context to prove it.
"""


def _unique_in_order(paths: list[str]) -> list[str]:
    seen: set[str] = set()
    unique_paths: list[str] = []
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        unique_paths.append(path)
    return unique_paths


def _unique_records(matches: list[object]) -> list[object]:
    seen: set[str] = set()
    unique_matches: list[object] = []
    for match in matches:
        path = getattr(match, "path", "")
        if path in seen:
            continue
        seen.add(path)
        unique_matches.append(match)
    return unique_matches


class EMAgent(BaseAgent):
    agent_name = "em_agent"
    model_name = EM_MODEL

    @traced(name="em_agent.run", run_type="chain", tags=["zocket-agent", "em"])
    def run(self, prd: PRD) -> TechDoc:
        base_query = " ".join(
            [
                prd.problem,
                prd.scope,
                " ".join(prd.acceptance_criteria),
                prd.affected_subsystem,
            ]
        )
        implementation_query = f"{base_query} implementation source handler payload construction"
        test_query = f"{base_query} test assertions expected behavior"
        matches = _unique_records(
            [
                *retrieve(implementation_query, TARGET_REPO_PATH, top_k=max(6, RETRIEVAL_TOP_K // 2)),
                *retrieve(test_query, TARGET_REPO_PATH, top_k=max(12, RETRIEVAL_TOP_K)),
            ]
        )
        retrieved_files = _unique_in_order([match.path for match in matches])
        fallback_tech_doc = self._deterministic_tech_doc(retrieved_files)
        prompt = self._build_prompt(
            prd,
            f"implementation: {implementation_query}\ntests: {test_query}",
            matches,
            retrieved_files,
            fallback_tech_doc,
        )
        return self._run_llm_or_fallback(prompt, fallback_tech_doc)

    def _deterministic_tech_doc(self, retrieved_files: list[str]) -> TechDoc:
        affected_files = _unique_in_order(retrieved_files)[:3]
        if not affected_files:
            affected_files = []
        return TechDoc(
            affected_files=affected_files,
            approach=(
                "Use the highest-ranked retrieved files as the initial implementation surface. "
                "Keep the change set small, validate paths before development, and add or update "
                "tests when a relevant test file is identified."
            ),
            risks=[
                "Retrieval may miss the best implementation file.",
                "A generic fallback technical plan may need human review before development.",
            ],
            task_breakdown=[
                Task(
                    description="Inspect and modify the highest-ranked implementation file.",
                    file_path=affected_files[0],
                    change_type="modify",
                )
            ],
        )

    def _build_prompt(
        self,
        prd: PRD,
        retrieval_query: str,
        matches: list[object],
        ranked_paths: list[str],
        fallback_tech_doc: TechDoc,
    ) -> str:
        retrieved_context = [
            {
                "rank": index + 1,
                "path": match.path,
                "preview": match.preview[:500],
            }
            for index, match in enumerate(matches[:14])
        ]
        return "\n\n".join(
            [
                EM_SYSTEM_PROMPT,
                "PRD JSON:",
                prd.model_dump_json(indent=2),
                "Retrieval query:",
                retrieval_query,
                "Candidate files from lexical retrieval. Decide their roles yourself; rank is only a retrieval hint:",
                json.dumps(ranked_paths[:14], indent=2),
                "Retrieved repository context JSON:",
                json.dumps(retrieved_context, indent=2),
                "Safe fallback TechDoc JSON:",
                fallback_tech_doc.model_dump_json(indent=2),
                "Return the best TechDoc JSON for the Developer agent.",
            ]
        )

    def _run_llm_or_fallback(self, prompt: str, fallback_tech_doc: TechDoc) -> TechDoc:
        corrective = ""
        model_candidates = [EM_MODEL, *EM_MODEL_FALLBACKS]
        model_attempt = 0
        for model_name in model_candidates:
            for retry_count in range(MAX_AGENT_RETRIES + 1):
                started_at = time.perf_counter()
                attempt_prompt = f"{prompt}\n\n{corrective}" if corrective else prompt
                try:
                    raw = self.groq_chat(attempt_prompt, model_name=model_name, json_mode=True)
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

                tech_doc, corrective = validate_output(raw, TechDoc)
                tech_doc_error = self._validate_tech_doc(tech_doc) if tech_doc else None
                if tech_doc_error:
                    corrective = (
                        "Your previous TechDoc failed validation. "
                        f"{tech_doc_error} Return the full TechDoc JSON again."
                    )
                self.log_call(
                    input_text=attempt_prompt,
                    output_text=raw,
                    started_at=started_at,
                    validation="pass" if tech_doc and not tech_doc_error else "fail",
                    retry_count=retry_count,
                    model_name=model_name,
                    detail=corrective if not tech_doc or tech_doc_error else None,
                )
                if tech_doc and not tech_doc_error:
                    return tech_doc
            model_attempt += 1

        started_at = time.perf_counter()
        self.log_call(
            input_text=prompt,
            output_text=json.dumps(
                {
                    "fallback_reason": "All EM model candidates failed or returned invalid output.",
                    "model_candidates": model_candidates,
                    "tech_doc": fallback_tech_doc.model_dump(),
                }
            ),
            started_at=started_at,
            validation="fallback",
            retry_count=0,
            model_name="deterministic",
            detail="All EM model candidates failed or returned invalid output.",
        )
        return fallback_tech_doc

    def _validate_tech_doc(self, tech_doc: TechDoc | None) -> str | None:
        if tech_doc is None:
            return None
        missing_paths = validate_paths(tech_doc, TARGET_REPO_PATH)
        if missing_paths:
            return f"Missing or unsafe file paths: {missing_paths}."

        affected_files = set(tech_doc.affected_files)
        task_files = {task.file_path for task in tech_doc.task_breakdown}
        task_files_not_affected = sorted(task_files - affected_files)
        if task_files_not_affected:
            return f"Task files must also be listed in affected_files: {task_files_not_affected}."
        return None
