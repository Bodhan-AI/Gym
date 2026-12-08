# NCERT-Bench resources server

LLM-judge scorer shared by [`benchmarks/ncert_bench`](../../benchmarks/ncert_bench) (text) and
[`benchmarks/ncert_bench_vision`](../../benchmarks/ncert_bench_vision) (question images). It grades free-form
answers to NCERT (CBSE classes 6-12) textbook questions in English and 14 Indian languages.

## Scoring

- The judge (`prompts/judge.yaml`, version `ncert_bench_judge_v1`) sees the question as shown to the policy, the
  textbook reference, and the policy's final answer (`<think>` blocks removed), and returns
  `{"feedback": str, "score": 1-5}`. The rubric is correctness-first and tells the judge that a short reference
  (one word, a letter, `True`/`False`, one sentence) is the key fact to check, not a target length, and that the
  reference may be in another language or script, with translated option letters (`c` / `ग` / `இ`).
- Reward is `1.0` when `score >= pass_threshold` (default `4`), else `0.0`. The raw score is kept on every rollout
  (`judge_score`, `judge_feedback`, `judge_output`).
- Images: every `input_image` part of the policy's user message is sent to the judge as an `image_url` part after
  the rubric text, so the judge sees what the policy saw. The vision benchmark therefore needs a vision judge.
- An empty answer scores `1` / reward `0.0` without a judge call (`empty_response: true`).

## Grading path and failures

Path A (the resources server observes it): grading runs inside `observe_llm_judge_grading`, judge calls go through
`call_judge` on `/v1/chat/completions`, and `record_parsed_judge_verdict()` is called only after a valid 1-5 verdict
was parsed (rejected replies are recorded with `record_rejected_judge_reply()`). The empty-answer branch is
recorded with `observe_programmatic_grading`.

| Failure | Handling |
| --- | --- |
| Judge unreachable, timeout, 408/429/5xx | `call_judge` retries, then a typed `judge_failed`; the base class's `judge_failsafe` masks the row |
| Judge reply without a valid verdict | Re-asked up to `judge_parse_attempts` (default 2), then a masked `judge_unparseable` row |
| Wrong answer | An unmasked `0.0` |

`REVERIFY_MODE` is `STATELESS`: a re-judge needs only the saved request (question images included). There is no
episode deadline: the agent makes one model call (`max_steps: 1`); judge calls are bounded by `call_judge`'s retries.

## Configuration

| Key | Default | Meaning |
| --- | --- | --- |
| `judge_model_server` | `ncert_bench_judge_model` | Defined in `configs/ncert_bench_judge_model.yaml` (vLLM, `NCERT_JUDGE_*` env vars) |
| `judge_chat_create_params` | `temperature: 0.0`, `max_tokens: 16384` | Judge sampling, as in the original pipeline |
| `judge_prompt_fpath` | `prompts/judge.yaml` | Rubric, relative to this directory or absolute |
| `pass_threshold` | `4` | Minimum judge score for reward 1.0 |
| `judge_structured_output` | `true` | Send a JSON-schema `response_format` (score constrained to 1-5) |
| `judge_parse_attempts` | `2` | Judge calls per rollout before an unparseable reply masks the row |
| `judge_endpoint_max_concurrency` | `64` | Concurrent judge requests per server worker |

## Metrics

`compute_metrics` reports pooled `pass@k` / `pass@1[avg-of-k]` accuracy and the same broken down as
`by_language/`, `by_grade/`, `by_subject/` and `by_question_type/`; `mean_judge_score` (1-5, overall and per
language) for comparison with the original ncert-bench numbers; `judge_score/<n>_total`; and
`empty_response_total`. Masked rollouts are left out.

## Data

`conversion.py` turns the pinned Hugging Face datasets into Gym rows; see the benchmark READMEs for provenance and
row selection. `data/example.jsonl` holds 5 rows (4 text, 1 vision) for smoke tests.

## Tests

```bash
gym env test --resources-server ncert_bench   # unit tests (judge mocked)
gym env test ncert_bench                      # verifier fixture: tests/verifier_cases.jsonl
```
