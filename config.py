import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dependency is optional at import time
    load_dotenv = None


ROOT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = ROOT_DIR.parent

if load_dotenv:
    load_dotenv(ROOT_DIR / ".env")


def _csv_env(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


def _bool_env(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY", "")
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "false")

PM_MODEL = os.getenv("PM_MODEL", "llama-3.1-8b-instant")
EM_MODEL = os.getenv("EM_MODEL", "llama-3.3-70b-versatile")
DEV_MODEL = os.getenv("DEV_MODEL", "llama-3.3-70b-versatile")
EM_MODEL_FALLBACKS = _csv_env("EM_MODEL_FALLBACKS", "")
DEV_MODEL_FALLBACKS = _csv_env(
    "DEV_MODEL_FALLBACKS",
    "llama-3.1-8b-instant",
)
DEV_JSON_MODE = _bool_env("DEV_JSON_MODE", "false")

SENTRY_REPO_PATH = os.getenv("SENTRY_REPO_PATH", "")
TARGET_REPO_PATH = Path(os.getenv("TARGET_REPO_PATH", WORKSPACE_DIR / "zulip")).resolve()
APPLY_TO_WORKTREE = _bool_env("APPLY_TO_WORKTREE", "true")
WORKTREE_PATH = Path(
    os.getenv("WORKTREE_PATH", TARGET_REPO_PATH.parent / f"{TARGET_REPO_PATH.name}-agent-worktree")
).resolve()
# Optional, OFF by default: run the Dev-provided targeted test command inside the
# worktree and gate `validated` on its exit code. Only enable where the target
# repo's test environment is actually provisioned.
RUN_WORKTREE_TESTS = _bool_env("RUN_WORKTREE_TESTS", "false")
WORKTREE_TEST_TIMEOUT_SECONDS = int(os.getenv("WORKTREE_TEST_TIMEOUT_SECONDS", "300"))

RUNS_DIR = ROOT_DIR / "runs"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
INDEX_PATH = ROOT_DIR / "file_index.json"
MAX_AGENT_RETRIES = int(os.getenv("MAX_AGENT_RETRIES", "0"))
MAX_DEV_RETRIES = int(os.getenv("MAX_DEV_RETRIES", "1"))
MAX_EVALUATOR_RETRIES = int(os.getenv("MAX_EVALUATOR_RETRIES", "1"))
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "12"))
FILE_READ_MAX_LINES = int(os.getenv("FILE_READ_MAX_LINES", "300"))
GROQ_MIN_CALL_INTERVAL_SECONDS = float(os.getenv("GROQ_MIN_CALL_INTERVAL_SECONDS", "2"))
GROQ_RATE_LIMIT_BACKOFF_SECONDS = float(os.getenv("GROQ_RATE_LIMIT_BACKOFF_SECONDS", "10"))
GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "1200"))
GROQ_REASONING_FORMAT = os.getenv("GROQ_REASONING_FORMAT", "hidden").strip() or None

DEFAULT_ISSUE_URL = "https://github.com/zulip/zulip/issues/19589"
DEFAULT_REQUEST = """\
Zulip outgoing webhook issue #19589:
Separate `command` and `text` field for slack-compatible outgoing webhook.

Current behavior puts the entire message, including the bot mention, in the
`text` field of the outgoing POST. Slack itself puts the slash command in a
separate `command` field and only the remaining message body in `text`.

For better compatibility, if a message starts with a bot mention, separate that
mention into a `command` field and put the rest of the message in `text`.
"""
