# EDUMATH-Interests

The [`edumath`](../edumath) task with a student-interest topic: the model writes a grade 3-5 math word problem and
solution for a Virginia SOL substandard, about a given topic (for example "Teenage Mutant Ninja Turtles"). An LLM grader
judges both the problem's quality and whether it includes the topic. From *EDUMATH: Generating Standards-aligned
Educational Math Word Problems* (Christ et al., [arXiv:2510.06965](https://arxiv.org/abs/2510.06965), Appendices F,
J.4 and J.7). Scored by the [`edumath`](../../resources_servers/edumath) resources server.

## Provenance

- **Source data.** The same pinned STEM revision as `edumath` (`bryanchrist/STEM` @
  `b414eca2363d8a5c38aac07fb41d8ad38a225891`, GPL-3.0).
- **Method.**
  [bryanchrist/EDUMATH@640ba01](https://github.com/bryanchrist/EDUMATH/tree/640ba01e31b210063f7ac838befb7a77fb5906fa):
  `generate_with_interests.py` for the prompt and topics, `annotate_topics.py` for the topic grader.
- **Rows.** The same 1,140 rows and example draws as `edumath`, each with one topic drawn from a separate seeded
  stream. Task ids are `interests/<substandard_id>/<draw>`.
- **Topics.** The list in `generate_with_interests.py` has 202 entries. Its code removes exact duplicates in order,
  leaving 188; pairs that differ only in case are kept. The 1,140 rows use 187 of them, at most 14 times each.

## Task contract

- **Prompt.** `benchmarks/prompts/eval/edumath/interests.yaml`, verbatim from `generate_with_interests.py`'s Qwen
  branch. It equals the `edumath` prompt with "Write a new question based on" changed to "Write a new question about
  <topic> based on". One user message, no system message.
- **Sampling.** None is pinned in the rows.
- **Harness.** `simple_agent`, one model call, no tools.

## Scoring

Reward = 1 when all four hold:
- strict format;
- not a copy of a prompt example;
- the grader's meets-all-criteria verdict is yes;
- the topic grader's verdict is yes. It sees only the topic and the question (paper Fig. 16).

Both graders are asked on every parsed row, so the parts are reported separately:
- **Headline:** `pass@1[avg-of-k]/edumath`.
- `.../mac` (quality only) and `.../topic` (topic only).
- `.../lenient`, plus the format and copy rates, failure reasons and readability shared with `edumath`.

The paper's Appendix F reports only the topic rate, for 1,000 problems from each EDUMATH model (95.5% for 12B, 97.7%
for 30B). It reports no quality rate and no combined rate for these problems, so the reward here has no paper
counterpart.

The grader setup, masking and caveats are the same as for [`edumath`](../edumath).

## Usage

```bash
gym eval prepare --benchmark edumath_interests

export EDUMATH_JUDGE_BASE_URL=http://<grader-host>:<port>/v1
export EDUMATH_JUDGE_MODEL=<served-grader-model>
gym eval run --benchmark edumath_interests --model-type vllm_model \
    --split benchmark --limit 5 --num-repeats 1 --output results/edumath_interests_smoke.jsonl
```
