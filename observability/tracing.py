from collections.abc import Callable
from typing import Any, TypeVar, cast


FuncT = TypeVar("FuncT", bound=Callable[..., Any])


def traced(
    *,
    name: str,
    run_type: str = "chain",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Callable[[FuncT], FuncT]:
    try:
        from langsmith import traceable
    except Exception:
        return lambda func: func

    return cast(
        Callable[[FuncT], FuncT],
        traceable(name=name, run_type=run_type, tags=tags, metadata=metadata),
    )


def add_trace_metadata(metadata: dict[str, Any]) -> None:
    try:
        from langsmith.run_helpers import set_run_metadata
    except Exception:
        return

    try:
        set_run_metadata(metadata)
    except Exception:
        return
