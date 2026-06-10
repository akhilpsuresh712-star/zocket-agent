import json
import time
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

from config import (
    GROQ_API_KEY,
    GROQ_MAX_TOKENS,
    GROQ_MIN_CALL_INTERVAL_SECONDS,
    GROQ_RATE_LIMIT_BACKOFF_SECONDS,
    GROQ_REASONING_FORMAT,
    RUNS_DIR,
)
from observability import add_trace_metadata


_GROQ_CALL_LOCK = Lock()
_LAST_GROQ_CALL_AT = 0.0


def approximate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _wait_for_groq_slot() -> None:
    global _LAST_GROQ_CALL_AT
    if GROQ_MIN_CALL_INTERVAL_SECONDS <= 0:
        return

    with _GROQ_CALL_LOCK:
        elapsed = time.perf_counter() - _LAST_GROQ_CALL_AT
        wait_seconds = GROQ_MIN_CALL_INTERVAL_SECONDS - elapsed
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        _LAST_GROQ_CALL_AT = time.perf_counter()


def _looks_like_rate_limit(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return "ratelimit" in text or "rate limit" in text or "429" in text


class BaseAgent:
    agent_name = "base_agent"
    model_name = ""

    def __init__(self, run_id: str | None = None) -> None:
        self.run_id = run_id or uuid4().hex
        RUNS_DIR.mkdir(exist_ok=True)

    def log_call(
        self,
        *,
        input_text: str,
        output_text: str,
        started_at: float,
        validation: str,
        retry_count: int,
        model_name: str | None = None,
        detail: str | None = None,
    ) -> None:
        event: dict[str, Any] = {
            "run_id": self.run_id,
            "agent": self.agent_name,
            "model": model_name or self.model_name or "deterministic",
            "input_tokens": approximate_tokens(input_text),
            "output_tokens": approximate_tokens(output_text),
            "duration_ms": round((time.perf_counter() - started_at) * 1000),
            "validation": validation,
            "retry_count": retry_count,
        }
        if detail:
            event["detail"] = detail[:1000]
        add_trace_metadata(
            {
                "run_id": self.run_id,
                "agent": self.agent_name,
                "model": event["model"],
                "validation": validation,
                "retry_count": retry_count,
                "input_tokens_est": event["input_tokens"],
                "output_tokens_est": event["output_tokens"],
                "detail": detail,
            }
        )
        log_path = RUNS_DIR / f"{self.run_id}.jsonl"
        with log_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(event) + "\n")

    def groq_chat(self, prompt: str, model_name: str | None = None, *, json_mode: bool = False) -> str:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set.")

        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:
            raise RuntimeError("langchain-groq is not installed.") from exc

        model_kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        selected_model = model_name or self.model_name
        reasoning_format = (
            GROQ_REASONING_FORMAT
            if GROQ_REASONING_FORMAT and any(name in selected_model.lower() for name in ("qwen", "gpt-oss"))
            else None
        )
        llm = ChatGroq(
            model=selected_model,
            temperature=0,
            api_key=GROQ_API_KEY,
            max_tokens=GROQ_MAX_TOKENS,
            reasoning_format=reasoning_format,
            model_kwargs=model_kwargs,
        )
        _wait_for_groq_slot()
        try:
            response = llm.invoke(prompt)
        except Exception as exc:
            if _looks_like_rate_limit(exc) and GROQ_RATE_LIMIT_BACKOFF_SECONDS > 0:
                time.sleep(GROQ_RATE_LIMIT_BACKOFF_SECONDS)
                _wait_for_groq_slot()
                response = llm.invoke(prompt)
            else:
                raise
        return str(response.content)
