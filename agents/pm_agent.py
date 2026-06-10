import json
import re
import time

from agents.base import BaseAgent
from config import MAX_AGENT_RETRIES, PM_MODEL
from guardrails import validate_output
from observability import traced
from schemas import PRD


PM_SYSTEM_PROMPT = """\
You are the PM agent in an agentic project management pipeline.
Turn the customer request into a concise PRD.

Return only JSON with these keys:
- problem: string
- scope: string
- acceptance_criteria: list of strings
- out_of_scope: list of strings
- affected_subsystem: short space-separated repository search keyword phrase, not a snake_case module name

The affected_subsystem should reuse concrete words from the request that are likely
to appear in file paths or code, such as framework, feature, object, protocol, and
behavior names.
"""


class PMAgent(BaseAgent):
    agent_name = "pm_agent"
    model_name = PM_MODEL

    _STOPWORDS = {
        "current",
        "behavior",
        "better",
        "compatibility",
        "including",
        "remaining",
        "separate",
        "should",
        "starts",
        "their",
        "there",
        "with",
    }

    @traced(name="pm_agent.run", run_type="chain", tags=["zocket-agent", "pm"])
    def run(self, request: str) -> PRD:
        prompt = f"{PM_SYSTEM_PROMPT}\n\nCustomer request:\n{request}"
        corrective = ""

        for retry_count in range(MAX_AGENT_RETRIES + 1):
            started_at = time.perf_counter()
            if retry_count == 0 and not corrective:
                raw, model_used = self._generate_raw(prompt, request)
            else:
                raw, model_used = self._generate_raw(f"{prompt}\n\n{corrective}", request)

            prd, corrective = validate_output(raw, PRD)
            self.log_call(
                input_text=prompt,
                output_text=raw if isinstance(raw, str) else json.dumps(raw),
                started_at=started_at,
                validation="pass" if prd else "fail",
                retry_count=retry_count,
                model_name=model_used,
            )
            if prd:
                prd.affected_subsystem = self._normalize_affected_subsystem(
                    prd.affected_subsystem,
                    request,
                )
                return prd

        raise ValueError(corrective or "PM agent failed to produce a valid PRD.")

    @staticmethod
    def _can_call_llm() -> bool:
        from config import GROQ_API_KEY

        return bool(GROQ_API_KEY)

    def _generate_raw(self, prompt: str, request: str) -> tuple[str, str]:
        if not self._can_call_llm():
            return self._offline_prd(request), "deterministic"
        try:
            return self.groq_chat(prompt, json_mode=True), self.model_name
        except Exception:
            return self._offline_prd(request), "deterministic"

    @staticmethod
    def _offline_prd(request: str) -> str:
        """Deterministic, request-derived PRD fallback.

        This is intentionally generic: it does not encode any issue-specific
        solution. It restates the request and extracts keywords so the pipeline
        can still proceed (in degraded form) when no LLM is available, without
        pretending to have reasoned about a specific fix.
        """
        text = " ".join(request.split())
        sentence_match = re.search(r"(.+?[.!?])(\s|$)", text)
        problem = sentence_match.group(1).strip() if sentence_match else text[:240].strip()
        if not problem:
            problem = "Address the behavior described in the customer request."
        keywords = PMAgent._request_keywords(request)
        return json.dumps(
            {
                "problem": problem,
                "scope": (
                    "Implement the change described in the customer request with a "
                    "focused, minimal edit to the affected code."
                ),
                "acceptance_criteria": [
                    "The change implements the behavior described in the customer request.",
                    "Existing unrelated behavior is preserved.",
                    "Tests cover the changed behavior.",
                ],
                "out_of_scope": [
                    "Unrelated refactors or features not described in the request.",
                    "Changes outside the affected subsystem.",
                ],
                "affected_subsystem": " ".join(keywords) if keywords else "general",
            },
            indent=2,
        )

    @staticmethod
    def _request_keywords(request: str, limit: int = 8) -> list[str]:
        terms: list[str] = []
        for term in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", request.lower()):
            if term in PMAgent._STOPWORDS or term in terms:
                continue
            terms.append(term)
            if len(terms) >= limit:
                break
        return terms

    @staticmethod
    def _normalize_affected_subsystem(value: str, request: str) -> str:
        if "_" not in value and len(value.split()) >= 3:
            return value
        terms = PMAgent._request_keywords(request)
        return " ".join(terms) or value.replace("_", " ")
