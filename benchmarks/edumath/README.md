# EDUMATH

The model writes a math word problem and its solution for a grade 3-5 Virginia Standards of Learning (SOL)
substandard, with up to 8 example problems in the prompt. There is no reference answer: an LLM grader judges whether
the problem meets all four of the paper's criteria (solvability, accuracy, educational appropriateness, standards
alignment). From *EDUMATH: Generating Standards-aligned Educational Math Word Problems* (Christ et al.,
[arXiv:2510.06965](https://arxiv.org/abs/2510.06965)). Scored by the [`edumath`](../../resources_servers/edumath)
resources server. The student-interest version is [`edumath_interests`](../edumath_interests).

## Provenance

- **Source data.** Hugging Face dataset `bryanchrist/STEM` (`stem.csv`, 2,577 problems), pinned to revision
  `b414eca2363d8a5c38aac07fb41d8ad38a225891`, license GPL-3.0. It has 38 substandards: 8 in grade 3, 14 in grade 4
  and 16 in grade 5.
- **Method.**
  [bryanchrist/EDUMATH@640ba01](https://github.com/bryanchrist/EDUMATH/tree/640ba01e31b210063f7ac838befb7a77fb5906fa)
  (GPL-3.0): `generate.py` for the prompt and example selection, `annotate.py` for the grader.
- **No test set.** The paper samples prompts on the fly. Here the prompts are fixed: 30 seeded draws (seed
  20261124) for each of the 38 substandards, 1,140 rows in all. Task ids are `standard/<substandard_id>/<draw>`, for
  example `standard/5.CE.1bc/0`. `substandard_id` is the standard code plus the item letters, because several
  substandards share a code.
- **Example selection.** Each draw follows `generate.py`'s rule:
  - up to 8 examples are picked with replacement from the substandard's STEM problems;
  - a substandard with fewer than 8 problems is first topped up from other substandards of the same grade;
  - an example equal to one already picked is skipped.
  
  So a prompt can show fewer than 8 examples. Across the 1,140 rows: 638 show 8, 366 show 7, 107 show 6, 27 show 5
  and 2 show 4. Every prompt was checked to be identical to one built by the authors' own f-strings with the same
  random draws.

## Task contract

- **Prompt.** `benchmarks/prompts/eval/edumath/standard.yaml`, verbatim from `generate.py`'s Qwen branch. It is one
  user message with no system message, and it ends with `Grade: <g>`, `Math Topic(s): <topics>`, `Question: `.
  Rows are prepared (`prompt_source: prepared`). Prompts are 4.3k-13.1k characters.
- **Sampling.** None is pinned in the rows; the run config decides. The paper used temperature 1.0 and 1,000 new
  tokens (10,000 for Qwen3-235B).
- **Harness.** `simple_agent`, one model call (`max_steps: 1`), no tools.

## Scoring

Reward = 1 when all three hold (see the resources server README):
- the output passes the paper's strict format filter (`Question: ` ... `Solution:` ... `The final answer is`);
- the question is not a copy of a prompt example (difflib ratio below 0.95);
- the grader says the problem meets all criteria (MaC).

Reported metrics:
- **Headline:** `pass@1[avg-of-k]/edumath`.
- **Also reported:**
  - the lenient score (any reasonable question/solution layout) and the MaC rate;
  - format and copy rates;
  - the paper's failure-reason breakdown;
  - readability.

Notes:
- **Grader.** Not chosen yet. Set `EDUMATH_JUDGE_BASE_URL` and `EDUMATH_JUDGE_MODEL`. Scores depend strongly on the
  grader: the paper's Gemma 3 27B IT passed 55.5% of teacher-annotated problems where teachers passed 85.9%.
- **Comparability.** Scores are not directly comparable to the paper's Table 2, for three reasons:
  - the paper resampled format failures instead of scoring them;
  - its EDUMATH 12B/30B numbers cover only classifier-kept rows;
  - no check against Table 2 has been run (`verified: false`).
- **Grader failures** are masked and can be re-graded from the saved answer.

## Usage

```bash
gym eval prepare --benchmark edumath

export EDUMATH_JUDGE_BASE_URL=http://<grader-host>:<port>/v1
export EDUMATH_JUDGE_MODEL=<served-grader-model>
gym eval run --benchmark edumath --model-type vllm_model \
    --split benchmark --limit 5 --num-repeats 1 --output results/edumath_smoke.jsonl
```
