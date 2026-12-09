# StepVerify

Stepwise verification of student math solutions, from Daheim et al., "Stepwise Verification and
Remediation of Student Reasoning Errors with LLM Tutors" (EMNLP 2024). Each of the 1,002 dialogues holds a flawed
student solution; its rephrased correct solution gives the matching correct case.

- **Source:** [eth-lre/verify-then-generate](https://github.com/eth-lre/verify-then-generate), `dataset/dataset.json` at commit `161019e6cc29968bb9a9ae7f261daf63f00e6fc7`
- **License:** CC-BY-4.0
- **Rows:** 8,016 = 4 settings x 2,004 (1,002 flawed + 1,002 correct)

| Task | Question | Gold | Parse |
|---|---|---|---|
| `stepverify/stepwise` | Step number of the first error, or 0 | 1-indexed step / `0` | `first_line_step` |
| `stepverify/stepwise_with_solution` | Same, with the reference solution shown | same | `first_line_step` |
| `stepverify/overall` | Is the solution incorrect? | `Yes` / `No` | `last_label` |
| `stepverify/overall_with_solution` | Same, with the reference solution shown | same | `last_label` |

## Prompts

The paper's two-shot prompts from `verification/prompts.py`, verbatim: all four are identical to that commit,
checked character for character. This includes two formatting slips in the original `overall` prompt, kept so
scores stay comparable with the paper: its second example has no `Q: ` and `A: Yes` runs onto the question line,
and its final question has no `Q: `.

## Differences from the paper's released code

- Overall verification shows the student's solution; the released code shows the tutor's first turn.
- The final-answer element is dropped, as in the paper, except for the 16 items whose error is in it.

## Scoring differs from the authors' `evaluate.py`

The authors read only the first line of a short completion (their runs cap output at 10-20 tokens). Chat and
reasoning models answer differently, so this benchmark reads the answer as follows:

- `overall*`: the last `Yes`/`No` in the answer. Chat models echo the prompt's trailing `A: `, so their first
  line is `A: No`; the authors' `^YES`/`^NO` test cannot read that and falls back to "No" (correct solution),
  which on Gemma-4-26B mis-scores about 700 of 4,008 answers.
- `stepwise*`: the first line, as the authors do, but a line with no step number is unreadable (scored wrong)
  instead of read as "no error", and `10` is step 10 (the authors' test `"0" in line` reads it as "no error").

- `stepwise*/last_line_fallback` (a variant, not the headline): the same, but when the first line has no step
  number the last non-empty line is read instead. Reasoning models often put the number last ("... the first
  error occurs in Step 2.\n\nA: 2"); on Gemma-4 that is 4-7% of stepwise answers.

On the full runs the stepwise scores match the authors' rule within 0.02; the overall scores are 0.02-0.10
higher with this reader.

## Metrics to compare

Per task: `accuracy` and `macro_f1`; for `overall*`, also the balanced metrics with `Yes` (incorrect) as positive.

## Prepare and run

```bash
gym eval prepare --benchmark stepverify          # downloads the source at the pinned revision
gym eval run --benchmark stepverify --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served model> --model-api-key dummy \
    --output results/stepverify/rollouts.jsonl
```

Scoring, the grading path, failure handling and the time contract are those of the shared
[`tutor_label_match`](../../resources_servers/tutor_label_match/README.md) verifier: a programmatic label match,
no judge, no per-task deadline beyond the model call's token limits.
