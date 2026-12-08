# TutorEval resources server

LLM-judge scorer shared by [`benchmarks/tutoreval`](../../benchmarks/tutoreval) (open-book) and
[`benchmarks/tutoreval_closedbook`](../../benchmarks/tutoreval_closedbook). It grades free-form answers to student
questions about science textbook chapters against expert-written key points, following *Language Models as Science
Tutors* (Chevalier et al., 2024, [arXiv:2402.11111](https://arxiv.org/abs/2402.11111)).

## Scoring

- The judge (`prompts/judge.yaml`, version `tutoreval_judge_v1`) gets the paper's rubric with the student's question,
  the key points, the policy's final answer (`<think>` blocks removed) and, for `open_book` rows, the textbook
  chapter. `closed_book` rows use the paper's closed-book rubric without the chapter.
- The rubric text is copied verbatim from
  [princeton-nlp/LM-Science-Tutor@82c63dc](https://github.com/princeton-nlp/LM-Science-Tutor/tree/82c63dc719d13857468508adbd856c7be33840e1/tutoreval/templates)
  (`grading_template.txt`, `closedbook_grading_template.txt`), typos included. The repository has no LICENSE file.
  The only change: the closing "present your scores as `GRADE: x/3`" lines ask for a JSON object
  `{"presentation_explanation", "presentation", "correctness_explanation", "correctness"}` instead, with both grades
  0-3 in steps of 0.5. With `judge_structured_output` the grades are constrained by a JSON-schema `response_format`.
- Reward = `correctness / 3`, which is continuous in `{0, 1/6, ..., 1}`. The mean reward x 100 is the paper's TutorEval
  score. The presentation grade is kept on every rollout and reported as a secondary metric.
- An answer that is empty after removing `<think>` blocks (for example, truncated mid-thought) is graded
  presentation 0 / correctness 0 without a judge call (`empty_response: true`). It is a model failure, not masked.

Differences from the reference implementation (`tutoreval/grade.py`): the judge runs at temperature 0, not 0.7. The
judge returns JSON, not text parsed with the regex `:\s?(\d.*)/3`. A judge error masks the row instead of grading it
0 / 0. The judge model is configurable (the paper used GPT-4-Turbo-1106).

## Grading path and failures

Path A (the resources server observes it): grading runs inside `observe_llm_judge_grading`, judge calls go through
`call_judge` on `/v1/chat/completions`, and `record_parsed_judge_verdict()` is called only after valid grades were
parsed (rejected replies are recorded with `record_rejected_judge_reply()`). The empty-answer branch is recorded with
`observe_programmatic_grading`.

| Failure | Handling |
| --- | --- |
| Judge unreachable, timeout, 408/429/5xx | `call_judge` retries, then raises a typed `judge_failed`; the base class's `judge_failsafe` masks the row |
| Judge reply without valid grades | Re-asked up to `judge_parse_attempts` (default 2), then a masked `judge_unparseable` row |
| Wrong answer | Unmasked, reward `correctness / 3` (0 when the judge gives correctness 0) |

`REVERIFY_MODE` is `STATELESS`: a re-judge needs only the saved request, because `verifier_metadata` carries the
chapter, question and key points. There is no episode deadline: the agent makes one model call (`max_steps: 1`), the
policy's output is bounded by `max_output_tokens`, and judge calls are bounded by `call_judge`'s retries.

## Configuration

| Key | Default | Meaning |
| --- | --- | --- |
| `judge_model_server` | `tutoreval_judge_model` | Defined in `configs/tutoreval_judge_model.yaml` (OpenAI-compatible, `TUTOREVAL_JUDGE_*` env vars) |
| `judge_chat_create_params` | `temperature: 0.0`, `max_tokens: 16384` | Judge sampling |
| `judge_prompt_fpath` | `prompts/judge.yaml` | Rubrics (`open_book`, `closed_book`), relative to this directory or absolute |
| `judge_structured_output` | `true` | Send a JSON-schema `response_format` (grades constrained to 0-3 in half points) |
| `judge_parse_attempts` | `2` | Judge calls per rollout before an unparseable reply masks the row |
| `judge_endpoint_max_concurrency` | `64` | Concurrent judge requests per server worker |

The judge model is not chosen yet. Set `TUTOREVAL_JUDGE_BASE_URL` and `TUTOREVAL_JUDGE_MODEL` (and
`TUTOREVAL_JUDGE_API_KEY` if needed), or replace `configs/tutoreval_judge_model.yaml` in `config_paths`.

## Metrics

`compute_metrics` reports `pass@1[avg-of-k]/correctness` (the headline: mean correctness / 3 x 100) and
`.../presentation`, plus `pass@k` (max of k for continuous scores). Breakdowns follow the paper's Table 5:
`by_domain/`, `by_difficulty/`, `by_misleading/{yes,no}`, `by_answer_in_chapter/{yes,no}` and
`by_closed_book/{yes,no}`. It also reports `correctness_grade/<g>_total` and `empty_response_total`. Masked rollouts
are left out.

## Data

`conversion.py` turns the pinned Hugging Face dataset into Gym rows; see the benchmark READMEs for provenance.
`data/example.jsonl` holds 5 rows (3 open-book, 2 closed-book) for smoke tests.

## Tests

`gym env test --resources-server tutoreval` runs the verifier fixture (`tests/verifier_cases.jsonl`, judge replies
scripted), parser, prompt, masking, metrics and conversion tests.
