# math-misconceptions

Diagnosing middle-school math misconceptions, from Otero et al., MaE (arXiv 2412.03765): given one
labelled example per misconception, name the misconception behind a student's wrong answer.

- **Source:** [nancyotero-projects/math-misconceptions](https://github.com/nancyotero-projects/math-misconceptions), `data/data.json` at commit `12bee142d49dfb3c874149035cfbad28547a818b`
- **License:** MIT
- **Rows:** 440 = 2 settings x 220 examples (55 misconceptions x 4); run with 4 repeats (1,760 rollouts)

| Task | Misconceptions listed in the prompt |
|---|---|
| `math_misconceptions/all_topics` | all 55 (the paper's experiment 1) |
| `math_misconceptions/within_topic` | only those of the test item's topic (experiment 2) |

## Prompts

The repository's in-context template and system prompt from `exp_lib.py`. Checked by running its template
function on sample data: the output is identical to this benchmark's prompt, character for character.

## Differences from the paper

The paper samples 100 random train/test splits and puts all 55 test items in one prompt. Here each prompt asks
about one test item, over four fixed folds: a test item with example number k sees, for every misconception,
example number (k mod 4) + 1, so it never sees itself and every example is tested once. 60 of the 220 items refer
to an image that, as in the paper, the prompt does not show.

## Metrics to compare

`accuracy` (exact match of the misconception ID) per setting.

## Prepare and run

```bash
gym eval prepare --benchmark math_misconceptions          # downloads the source at the pinned revision
gym eval run --benchmark math_misconceptions --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served model> --model-api-key dummy \
    --output results/math_misconceptions/rollouts.jsonl --num-repeats 4
```

Scoring, the grading path, failure handling and the time contract are those of the shared
[`tutor_label_match`](../../resources_servers/tutor_label_match/README.md) verifier: a programmatic label match,
no judge, no per-task deadline beyond the model call's token limits.
