# Zocket Agentic PM Pipeline

A focused take-home implementation for the Zocket AI/ML engineer assessment: a
PM → EM → Developer agent pipeline that takes a raw customer request to a safe,
validated candidate code change on a real open-source codebase, with no manual
intervention during a pipeline run.

The goal is a **constrained, production-minded agentic coding pipeline for one
focused issue** — not a universal autonomous coding agent. The architecture is
generic; the demo happens to use one Zulip issue.

---

## Why Zulip instead of Sentry

The assignment suggests Sentry but allows any genuinely complex repo. This project
uses **Zulip** because:

- It is a large, mature, real-world Python/TypeScript codebase (multiple modules,
  real domain logic) — it satisfies the "not a toy repo" requirement.
- It has an open, well-scoped Python backend issue that is small enough to drive
  end-to-end honestly:
  [zulip/zulip#19589](https://github.com/zulip/zulip/issues/19589) — Zulip's
  Slack-compatible outgoing webhook puts the whole bot mention plus message body
  in `text`; Slack separates the command from the remaining body.

This gives a small, explainable backend change that still forces the agents to
navigate unfamiliar code. The orchestration, retrieval, handoff contracts, patch
generation, and evaluator design are repo-agnostic; the demo issue is Zulip-specific
(see *Repo-agnostic architecture, Zulip demo*).

---

## Architecture

A **LangGraph-backed orchestrator** drives four stages:

```
PM → EM → validate_paths → Dev → Evaluator
                                    │
                                    └── retry Dev (bounded) if validation fails
```

- **PM agent** — turns the raw request into a structured `PRD`
  (problem, scope, acceptance criteria, out-of-scope, affected subsystem).
- **EM agent** — turns the PRD into a `TechDoc` (real affected files, approach,
  risks, task breakdown), grounded in retrieval over the actual checkout.
- **Developer agent** — reads the selected files and returns a **structured edit**,
  which local code turns into a `git apply`-checkable patch (`DevResult`).
- **Evaluator** — scores the artifact and gates the final status.

If LangGraph is unavailable, the same flow runs through a plain Python orchestrator
(`graph.py:_run_manual_graph`). LangSmith tracing (optional) records the pipeline
span, LangGraph nodes, agent calls, model calls, and validation metadata.

### Why an orchestrator (not agent-to-agent)

The assessment is mostly about **robust handoffs**. A central orchestrator keeps
schema validation, path-hallucination checks, retry control, and status decisions
in one place, instead of scattering them across peer agents. It also makes the run
deterministic and traceable — each stage validates before passing work forward.

### Handoff contracts

Every handoff is a Pydantic model carried in shared graph state (`schemas.py`):
`PRD → TechDoc → DevResult → EvalReport`. Each agent **validates its input
contract** and its own output (`guardrails.validate_output`) before the run
proceeds, so a malformed PRD or a hallucinated file path fails fast and visibly
rather than silently corrupting a downstream stage. `validate_paths` rejects any
EM-proposed file that does not exist in the target repo.

### Structured edit design

The Developer agent does **not** hand-write raw unified diffs (LLMs are unreliable
at byte-exact diffs). It returns either:

- a **symbol rewrite** for Python source — `{file_path, symbol, replacement_code}`,
  re-indented to the file's own convention and spliced via AST (`tools/symbol_reader.py`), or
- **line edits** — `{file_path, old_lines, new_lines}` matched against real context.

Local code then builds the `git diff`, runs non-mutating `git apply --check`, and
only then returns a `DevResult`. The target repo is never mutated.

### Evaluator and retry loop

The evaluator (`guardrails/evaluator.py`) is repository-agnostic and scores **175 points**
across checks including: pipeline status, PRD actionable, TechDoc paths exist,
patch present + git-diff format, `files_changed` match the diff, **patch touches
the selected source symbol**, **required payload fields are actually emitted**,
request terms reflected, test plan present, executable code changed, `git apply
--check` passes, added Python names are defined, no tuple-call/log-format/markdown
mistakes, target repo clean, and a clean model usage log.

If any check fails, the orchestrator builds structured feedback and routes back to
the Developer for a **bounded repair** (`MAX_DEV_RETRIES=1`, `MAX_EVALUATOR_RETRIES=1`
— never an infinite loop). Final status is one of:

- `validated` — patch generated and every check passed.
- `needs_review` — no safe/complete patch could be produced or validated.
- `failed` — runtime/system error.

There is **no fake success**: an empty diff, an invalid patch, or
`NO_SAFE_PATCH_GENERATED` can never be reported as `validated`.

---

## Repo-agnostic architecture, Zulip demo

There is no issue-specific solution logic in the code. The deterministic fallbacks
do not encode a Zulip answer:

- the PM offline fallback (`pm_agent._offline_prd`) is **request-derived and generic**;
- the Developer fallback returns an honest `NO_SAFE_PATCH_GENERATED`, not a baked-in patch;
- the evaluator includes PRD-derived static checks, such as confirming that
  requested payload fields are emitted as keys (derived from the PRD's own acceptance
  criteria, not hardcoded to `command`/`text`). These checks are generic in
  implementation but naturally depend on the request domain.

---

## Token / cost strategy

Tokens are treated as a first-class constraint:

1. **Model tiering.** PM uses the cheap `llama-3.1-8b-instant`; EM and Dev use
   `llama-3.3-70b-versatile` only where reasoning/coding quality earns the cost.
2. **Retrieval, not whole-repo context.** EM sees top-matching files and small
   previews; Dev reads only capped, symbol-scoped context from the files EM selected.
3. **Bounded retries.** One Dev repair, one evaluator retry — no retry storms.
4. **Local pacing.** `GROQ_MIN_CALL_INTERVAL_SECONDS` paces calls; rate limits back
   off (`GROQ_RATE_LIMIT_BACKOFF_SECONDS`) instead of hammering the next model.

### Model selection was measured, not assumed

The assessment notes a prior internal build ran on Claude Haiku, as a cue to reason
about tiering. I benchmarked the Dev model on Groq (5 runs each, same issue,
fallbacks disabled):

| Dev model | tier | validated | correct `command` field | avg tokens |
|---|---|---:|---:|---:|
| `qwen/qwen3-32b` | Preview ⚠️ | 5/5 | 5/5 | 6,627 |
| **`llama-3.3-70b-versatile`** | **Production** | 4/5* | **5/5** | **6,217** |
| `openai/gpt-oss-120b` (drop-in) | Production | 0/5 | 0/5 | 9,646 |
| `openai/gpt-oss-120b` (token cap + JSON mode) | Production | 0/3 | 2/3 | 10,214 |

\* The one non-validated run was a correct fix that tripped a soft keyword-ratio
heuristic, not a wrong patch.

Conclusion: `llama-3.3-70b-versatile` matches the preview Qwen model on quality,
is slightly cheaper, and is **production-tier** (no deprecation risk). `gpt-oss-120b`
("bigger") was *worse* — it failed JSON parsing on a drop-in swap and, even after
integration tuning, never validated and cost more tokens. The pipeline runs entirely
on Groq-production, open-weight models.

---

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Set `GROQ_API_KEY` in `.env` for live LLM calls. The default `TARGET_REPO_PATH`
points to `../zulip` for the demo. To run against another repository, set
`TARGET_REPO_PATH` to that checkout and provide a new request.

## Run

```bash
python main.py --build-index                 # index the target checkout (once)
python main.py                               # run the full pipeline
python main.py --diff-only                   # print only the candidate patch
python main.py --evaluate artifacts/<run_id> # re-score an existing run
python main.py --usage                       # summarize token usage from local logs
```

Each run writes reviewable artifacts under `artifacts/<run_id>/`: `request.txt`,
`prd.json`, `tech_doc.json`, `dev_result.json`, `proposed.patch`, `model_report.md`,
`eval_report.md`, `eval_report.json`, `summary.md`, `state.json`.

## Demo flow

```bash
python main.py --build-index
git -C ../zulip status --short    # target repo is clean before
python main.py
git -C ../zulip status --short    # ...and still clean after (non-mutating)
python main.py --usage
```

Then open `artifacts/<run_id>/summary.md`, `eval_report.md`, and `proposed.patch`.

---

## Example Zulip run (current config)

`artifacts/b563bb83bf2a49adb2092b29c4e9a3d3/`

| Agent | Model | ~Tokens |
|---|---|---:|
| PM | `llama-3.1-8b-instant` | 389 |
| EM | `llama-3.3-70b-versatile` | 3,310 |
| Developer | `llama-3.3-70b-versatile` | 1,606 |

- Status: **validated**, evaluator **175/175**.
- The patch adds a `command` payload field and routes the message body to `text`,
  matching the issue's acceptance criteria.
- The target Zulip checkout remained clean.

---

## What broke (and what I did about it)

- **Silent false success.** An earlier evaluator scored a patch 165/165 that
  *looked* done but never added the `command` field — it only renamed a local
  variable. Fix: a PRD-derived static check that verifies required payload fields are
  emitted; the bad patch now fails and triggers a repair.
- **Indentation corruption.** The symbol-rewrite path over-indented method bodies
  (and in one case produced an `IndentationError`) when the model returned the
  decorator/`def`/body at inconsistent indents. Fix: re-base the header and re-derive
  body indentation from the file's own indent unit.
- **"Bigger model" intuition was wrong.** Swapping Dev to `gpt-oss-120b` broke the
  pipeline (JSON parse failures); measured, not assumed — see the model table.

## Limitations

- **Limited behavioral proof.** By default `validated` means the patch applies
  cleanly, touches the selected source symbol, emits the PRD-required payload fields,
  passes the static evaluator checks, and keeps the target repo clean. It does **not**
  prove full runtime behavior, because the target test suite is not executed. The
  pipeline can optionally (`RUN_WORKTREE_TESTS=true`) apply the candidate patch to an
  isolated worktree and run the Dev-provided targeted test command, gating `validated`
  on its exit code — but that runner is off by default because it needs the target
  repo's test environment to be provisioned (Zulip's backend tests require Django
  settings + a database, which a bare checkout lacks).
- **Non-deterministic.** ~80% of runs reach `validated`; the rest land in
  `needs_review` (an honest failure, not a fake pass).
- **Static semantic checks are limited.** The evaluator includes PRD-derived static
  checks, such as confirming requested payload fields are emitted as keys. These catch
  obvious false positives, but they do not replace executing the target repository's
  tests — they confirm a required field *exists*, not that its value is perfect.
- **Symbol path scope.** When a Python source symbol is targeted, the run focuses on
  that symbol; it does not also write the test/doc edits the TechDoc may list.

## What I would improve with more time

1. **Execution-backed validation.** The current pipeline validates candidate patches
   through static evaluator checks, `git apply --check`, symbol-level validation, and
   non-mutating worktree materialization. The next upgrade would be to provision the
   target repository's test environment and gate `validated` on the generated targeted
   test command passing inside the isolated worktree. This would move the system from
   "structurally validated candidate patch" to "execution-validated candidate patch."

2. **Multi-step Developer expansion.** The current Developer path intentionally focuses
   on a bounded source-symbol rewrite to avoid brittle raw-diff generation. With more
   time, I would extend this into staged Dev passes: first source implementation, then
   targeted test update, then optional docs. Each pass would be separately validated
   before continuing, keeping the system safe while expanding it toward fuller PR-ready
   output.
