# MathDebugger

Detecting and classifying errors in math questions and answers, from MathDebugger (arXiv 2502.19058).
Each task has a GSM8K-based (simple) and a MATH-based (challenging) split.

- **Source:** [haolpku/MathDebugger](https://github.com/haolpku/MathDebugger) at commit `b923823b53f6efa52fb686bce981e6e20a24e981`
- **License:** unknown (the repository has no license file)
- **Rows:** 8,610, every row of the repository's data files

| Task (x `gsm8k`, `math`) | Question | Labels | Rows |
|---|---|---|---|
| `question_detect` | Is the question correct? | `Correct` / `Incorrect` | 1,600 + 2,400 |
| `question_type` | Which error type does the question have? | 4 types | 800 + 1,200 |
| `answer_detect` | Is the answer correct? | `Correct` / `Incorrect` | 800 + 1,200 |
| `answer_type` | Which error type does the answer have? | 3 types | 163 + 447 |

## Prompts

The system and user prompts of the repository's four `cot_GPT.py` scripts, character for character
(including their trailing spaces, and the newlines around the two error-type system prompts). The label read is the one that occurs last, as in `cot_GPT.py`; an answer with no label scores as wrong.

## Metrics to compare

`accuracy` for the detection tasks (plus balanced metrics with `Correct` as positive), `macro_f1` for the
error-type tasks, per split.

## Prepare and run

```bash
gym eval prepare --benchmark mathdebugger          # downloads the source at the pinned revision
gym eval run --benchmark mathdebugger --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served model> --model-api-key dummy \
    --output results/mathdebugger/rollouts.jsonl
```

Scoring, the grading path, failure handling and the time contract are those of the shared
[`tutor_label_match`](../../resources_servers/tutor_label_match/README.md) verifier: a programmatic label match,
no judge, no per-task deadline beyond the model call's token limits.
