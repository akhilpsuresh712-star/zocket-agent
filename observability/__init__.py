"""Tracing and token-usage observability.

LangSmith tracing helpers and local token-usage accounting live here, kept
separate from orchestration and validation so cost/trace concerns are isolated.
"""
from observability.tracing import add_trace_metadata, traced

__all__ = ["add_trace_metadata", "traced"]
