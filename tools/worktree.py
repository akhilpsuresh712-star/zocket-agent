"""Isolated git worktree support.

Applies a generated patch to a throwaway `git worktree` of the target repo, so the
candidate change becomes real, inspectable files in a safe checkout while the main
working tree stays untouched. The worktree is left in place after a run so it can be
inspected (`git -C <worktree> diff`); it is recreated idempotently on the next run.
"""
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class WorktreeResult:
    path: str
    applied: bool
    detail: str
    diff: str = ""
    diffstat: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class TestRunResult:
    command: str
    exit_code: int
    passed: bool
    output: str = ""
    detail: str = ""

    def summary_dict(self) -> dict:
        """Compact record for `test_result.json` (full output goes to a separate file)."""
        return {
            "command": self.command,
            "exit_code": self.exit_code,
            "passed": self.passed,
            "detail": self.detail,
        }


def _git(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, text=True, capture_output=True, check=False)


def _is_git_repo(repo_path: Path) -> bool:
    result = _git(["rev-parse", "--is-inside-work-tree"], repo_path)
    return result.returncode == 0 and result.stdout.strip() == "true"


def _enable_long_paths(repo_path: Path) -> None:
    """Allow git to write paths over the Windows 260-char MAX_PATH limit.

    Large repos (e.g. Zulip's nested Mattermost test fixtures) otherwise fail
    `git worktree add` with "Filename too long" on Windows. This only sets a
    benign git config flag; the working tree content is untouched.
    """
    _git(["config", "core.longpaths", "true"], repo_path)


def remove_worktree(repo_path: Path, worktree_path: Path) -> None:
    """Remove a previous worktree (idempotent) so each run starts clean."""
    _git(["worktree", "remove", "--force", str(worktree_path)], repo_path)
    _git(["worktree", "prune"], repo_path)


def apply_patch_in_worktree(
    repo_path: Path,
    worktree_path: Path,
    patch: str,
) -> WorktreeResult:
    """Create an isolated worktree of repo_path and apply patch into it.

    The main working tree at repo_path is never modified.
    """
    repo_path = Path(repo_path)
    worktree_path = Path(worktree_path)
    result = WorktreeResult(path=str(worktree_path), applied=False, detail="")

    if not patch.strip() or patch.strip() == "NO_SAFE_PATCH_GENERATED":
        result.detail = "no patch to apply"
        return result

    if not _is_git_repo(repo_path):
        result.detail = "target repo is not a git repository; skipped worktree apply"
        return result

    _enable_long_paths(repo_path)
    remove_worktree(repo_path, worktree_path)

    add = _git(["worktree", "add", "--detach", "--force", str(worktree_path)], repo_path)
    if add.returncode != 0:
        result.detail = f"git worktree add failed: {add.stderr.strip()}"
        return result

    applied = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        cwd=worktree_path,
        input=patch.encode("utf-8"),
        capture_output=True,
        check=False,
    )
    if applied.returncode != 0:
        result.detail = (
            "git apply failed in worktree: "
            + (applied.stderr.decode("utf-8", errors="replace").strip() or "unknown error")
        )
        return result

    result.applied = True
    result.detail = "patch applied to isolated worktree; main working tree untouched"
    result.diff = _git(["diff"], worktree_path).stdout
    result.diffstat = _git(["diff", "--stat"], worktree_path).stdout
    return result


def run_test_in_worktree(
    worktree_path: Path,
    command: str,
    timeout_seconds: int = 300,
) -> TestRunResult:
    """Run a single targeted test command inside the worktree and capture the result.

    The command runs only in the isolated worktree; the main checkout is untouched.
    A non-zero exit (or timeout) is reported as `passed=False` so the caller can gate
    on it. Environment/setup failures (missing deps, no database) surface here too —
    which is exactly why gating on this is opt-in.
    """
    worktree_path = Path(worktree_path)
    if not command or not command.strip():
        return TestRunResult(command="", exit_code=-1, passed=False, detail="no test command provided")
    if not worktree_path.exists():
        return TestRunResult(
            command=command, exit_code=-1, passed=False, detail="worktree path does not exist"
        )

    try:
        proc = subprocess.run(
            command,
            cwd=worktree_path,
            shell=True,
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") + (exc.stderr or "")
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        return TestRunResult(
            command=command,
            exit_code=-1,
            passed=False,
            output=output,
            detail=f"test timed out after {timeout_seconds}s",
        )

    output = (proc.stdout or "") + (proc.stderr or "")
    passed = proc.returncode == 0
    return TestRunResult(
        command=command,
        exit_code=proc.returncode,
        passed=passed,
        output=output,
        detail="targeted test passed" if passed else "targeted test failed (non-zero exit)",
    )
