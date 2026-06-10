import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError


SchemaT = TypeVar("SchemaT", bound=BaseModel)


def extract_json(raw: str) -> str:
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in agent output.")
    return text[start : end + 1]


def validate_output(raw: str | dict[str, Any], schema: type[SchemaT]) -> tuple[SchemaT | None, str | None]:
    try:
        if isinstance(raw, dict):
            return schema.model_validate(raw), None

        json_text = extract_json(raw)
        return schema.model_validate(json.loads(json_text)), None
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        return None, (
            "Your previous output failed validation. Return only a JSON object that "
            f"matches {schema.__name__}. Validation error: {exc}"
        )
