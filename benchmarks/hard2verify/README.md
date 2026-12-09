# Hard2Verify

Step-level verification of frontier-model solutions to hard math problems, from Salesforce's
Hard2Verify (arXiv 2510.13744). 200 responses, each split into steps with human per-step labels.

- **Source:** Hugging Face dataset `Salesforce/Hard2Verify`, `test.jsonl` at revision `8f1226246127de3775e92006435ec84781183079`; prompts and scorer from [SalesforceAIResearch/Hard2Verify](https://github.com/SalesforceAIResearch/Hard2Verify) at commit `9cd1eca6fa662c3dcd4576ee5ae8668515add186`
- **License:** CC-BY-NC-4.0. The dataset ships encrypted; `prepare.py` decrypts it locally. The authors ask that the decrypted data not be re-uploaded, so `data/` is git-ignored.
- **Rows:** 400 = 2 tasks x 200; run with 4 repeats (1,600 rollouts) to reduce noise

| Task | Question | Gold | Parse |
|---|---|---|---|
| `hard2verify/step_level` | Yes/no verdict for every step | comma-separated 1/0 | `verdict_list` |
| `hard2verify/error_id` | 0-indexed first wrong step, or -1 | integer | `verdict_int` |

## Prompts, re-ask and scoring: as in the authors' harness

- **Prompts:** the system, user and retry prompts from `utils.py`, character for character, with steps formatted
  as in `model.py` (`<step>[i] ...</step>`, one per line).
- **Re-ask:** when a step-level answer's number of yes/no verdicts differs from the number of steps, the authors
  ask again with their retry prompt, which states the step count, as a fresh conversation, up to 5 calls in all.
  Here the verifier flags such an answer (`reask`), and the
  [`legacy_agent_reask`](../../environment_servers/legacy_agent_reask/README.md) environment server re-sends the
  row's `reask_input` (the retry prompt). The last answer is graded; `reask_attempts` records the calls made.
  Error ID answers are not re-asked, as in the harness.
- **Reading and grading:** `parse_judgment_output` and `grade_step_level_responses` from `utils.py`. The
  verdict is split on commas; an unreadable part or a missing step becomes the wrong label; the solution
  verdict uses only the verdicts given. Error ID needs exactly `-1` or a plain number. Checked against the
  authors' functions on 4,800 real answers: identical.

## Metrics to compare

`step_level`: per-step `balanced_accuracy` and `balanced_f1` (positive = correct step), and `step_level/response`
(a response is correct when every step is). `error_id`: `balanced_f1` with `-1` (no error) as positive; the
negative side needs the exact first wrong step. `error_id_from_step_level`: the same ErrorID metrics with the first
error read off the graded `step_level` verdicts (the paper's Table 3 "Step-Level prompt" row), computed by the
verifier from the stored step pairs.

## Prepare and run

```bash
gym eval prepare --benchmark hard2verify          # downloads the source at the pinned revision
gym eval run --benchmark hard2verify --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served model> --model-api-key dummy \
    --output results/hard2verify/rollouts.jsonl --num-repeats 4
```

Scoring, the grading path, failure handling and the time contract are those of the shared
[`tutor_label_match`](../../resources_servers/tutor_label_match/README.md) verifier: a programmatic label match,
no judge, no per-task deadline beyond the model call's token limits.
