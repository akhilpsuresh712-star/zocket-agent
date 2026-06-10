# Evaluation Report b563bb83bf2a49adb2092b29c4e9a3d3

- Score: 175/175
- Grade: excellent

| Check | Status | Score | Details |
|---|---|---:|---|
| pipeline status is valid | pass | 5/5 | status=validated, error=None |
| prd is actionable | pass | 10/10 | problem=True, scope=True, acceptance_criteria=3 |
| tech doc paths exist | pass | 10/10 | all affected files exist |
| dev result has patch and tests | pass | 10/10 | patch=True, test_commands=1 |
| patch has git diff format | pass | 10/10 | patch starts with diff --git headers |
| files_changed match diff | pass | 10/10 | every files_changed entry appears in the diff |
| patch touches selected source symbols | pass | 15/15 | patch modifies the selected source symbol target |
| required payload fields present | pass | 10/10 | required payload fields emitted as keys: ['command', 'text'] |
| request terms reflected | pass | 10/10 | matched 7/24 extracted terms: ['outgoing', 'webhook', 'command', 'text', 'post', 'slack', 'format'] |
| test plan present | pass | 10/10 | test_commands=1, changed_test_file=False |
| source python files have code changes | pass | 10/10 | changed source Python files include executable code changes |
| patch applies cleanly | pass | 15/15 | git apply --check passed |
| python added names are defined | pass | 10/10 | no undefined added Python names detected |
| python tuple literals are not called | pass | 10/10 | no tuple literal call expressions detected |
| python logging format args match | pass | 10/10 | changed Python logging calls have matching placeholder counts |
| markdown headings are not duplicated | pass | 10/10 | no duplicate markdown headings introduced |
| target repo not mutated | pass | 5/5 | target checkout is clean |
| model usage log recovered | pass | 5/5 | local usage log exists with no model errors/fallbacks |

## Notes

- This evaluator is repository-agnostic and checks artifact quality, patch applicability, tests, model visibility, and non-mutation.
- It does not replace the target repository's own test suite; run the generated test command for runtime proof.
