# EDUMATH resources server

Reference-free scorer shared by [`benchmarks/edumath`](../../benchmarks/edumath) (problem writing) and
[`benchmarks/edumath_interests`](../../benchmarks/edumath_interests) (the same task about a student-interest topic).
The policy writes a math word problem and solution for a grade 3-5 Virginia SOL substandard. An LLM grader judges it
with the paper's rubric, following *EDUMATH: Generating Standards-aligned Educational Math Word Problems* (Christ et
al., [arXiv:2510.06965](https://arxiv.org/abs/2510.06965)) and its code,
[bryanchrist/EDUMATH@640ba01](https://github.com/bryanchrist/EDUMATH/tree/640ba01e31b210063f7ac838befb7a77fb5906fa)
(GPL-3.0).

## Scoring

1. **Parse.** `<think>`/`<thinking>` blocks are removed.
   - The **strict** check is the paper's acceptance filter from `generate.py`. It needs:
     - a non-empty question after the first `Question: `, up to `Solution:`;
     - a solution after `Solution:\n` (or `Solution:`) that contains `The final answer is`.
   - The **lenient** parse uses the paper's extraction when it finds both parts. Otherwise it accepts:
     - bold or heading labels, in any capitalisation;
     - `Problem:`/`Word problem:` for the question and `Answer:` for the solution;
     - a missing question label, in which case the question is the text before the solution label;
     - a missing final-answer sentence.
   - If even the lenient parse finds no question and solution, the row scores 0 and no grader is called (not masked).
2. **Copy check.** The question is compared with each example question shown in the row's prompt. Both are
   lowercased, non-alphanumerics become spaces and whitespace is collapsed, then `difflib.SequenceMatcher` ratio is
   computed. A ratio of `copy_threshold` (0.95) or more makes the row a copy, which scores 0.
3. **MaC grader** (prompt key `mac`). The paper's 25-shot "meets all criteria" rubric judges the lenient parse:
   solvability, accuracy, educational appropriateness and standards alignment. It returns
   `{"reasoning", "verdict": "yes"|"no"}`. The grader is still asked when the strict check fails or the row is a copy,
   so the lenient score and the MaC rate cover every parsed row.
4. **Topic grader** (`edumath_interests` rows only, prompt key `topic`). It uses the paper's Fig. 16 prompt, sees
   only the topic and the question, and returns the same JSON. It is asked on every parsed interest row.
5. **Reward.**
   - `edumath` rows: strict format AND not a copy AND MaC yes.
   - `edumath_interests` rows: the same AND topic yes.
   - `lenient_reward` is the same without the strict-format requirement.
6. **Reporting only.**
   - Failure reason (`error_analysis: true`): for a MaC "no", the paper's 8-shot failure-reason rubric (Fig. 15,
     prompt key `error_type`) reads the problem and the MaC grader's reasoning. It returns
     `{"error_type", "specific_error"}`, mapped onto the rubric's four criteria and their twelve errors (`other` when
     the error matches none). If this call fails or never parses, only the analysis is missing; the score stays.
   - Readability: per-row textstat scores for the question and the solution (ARI, Flesch-Kincaid grade, Flesch
     reading ease, New Dale-Chall, SMOG) and word counts, with no composite. SMOG is left empty for texts under 3
     sentences, where textstat 0.7.4 returns 0. `output_tokens` comes from the policy response's usage (it includes
     reasoning tokens).

### Grader prompts

[`prompts/judge.yaml`](prompts/judge.yaml) (version `edumath_judge_v1`) is extracted from the authors' code by
`edumath/tools/extract_prompts.py` in the onboarding workspace:
- `mac` comes from `annotate.py`, with the 4 few-shot examples it reads from `data/annotations_copy.csv` filled in.
- `topic` comes from `annotate_topics.py`.
- `error_type` comes from `annotate_error_types.py`.

The rubric text is verbatim, including its whitespace and typos. The changes are:
- The Gemma chat-template tokens are removed.
- The final "answer `Yes.` or `No.`" instruction (or, for `error_type`, the `Error Type:`/`Specific Error:`
  instruction) is replaced with a JSON instruction.
- `error_type` drops the trailing `Error Type: ` completion cue.

With `judge_structured_output`, the reply is also constrained by a JSON-schema `response_format`. The `mac` prompt is
about 40k characters (about 10k tokens), so the grader needs a context window of about 12k tokens or more.

### Differences from the paper

- **The paper's grader settings vs this server.**
  - Grader model: the paper used Gemma 3 27B IT; here it is configurable.
  - Grader decoding: the paper used greedy decoding with 500 new tokens; here it is temperature 0 with 1,024.
  - Grader output: the paper read the first `Yes.`/`No.` in free text; here the grader returns JSON.
- **Format failures.** `generate.py` silently discarded outputs that failed its filter and sampled again. Here they
  are scored: 0 for the strict reward, with the lenient reward reported beside it.
- **Copies.** `generate.py`'s copy check (`question not in df['question']`) tests the DataFrame index, so it never
  fires. Here near-copies of a prompt example score 0.
- **Classifier filter.** The paper's "EDUMATH 12B/30B" numbers are means over rows its ModernBERT classifier kept.
  This server has no classifier filter.

## Grading path and failures

Path A (the resources server observes it):
- MaC, topic and failure-reason grading run inside `observe_llm_judge_grading`.
- Every grader call goes through `call_judge` on `/v1/chat/completions`.
- `record_parsed_judge_verdict()` is called only after a valid verdict was parsed; rejected replies are recorded with
  `record_rejected_judge_reply()`.
- The no-problem branch is recorded with `observe_programmatic_grading`.

| Failure | Handling |
| --- | --- |
| MaC or topic grader unreachable, timeout, 408/429/5xx | `call_judge` retries, then raises a typed `judge_failed`; the base class's `judge_failsafe` masks the row |
| MaC or topic reply without a valid verdict | Asked again up to `judge_parse_attempts` (default 2), then a masked `judge_unparseable` row |
| Failure-reason call fails or never parses | `error_analysis_status` is `judge_failed` or `unparseable`; the score is unchanged |
| No question and solution, wrong format, copy, or a grader "no" | Unmasked 0 (a model failure) |

`REVERIFY_MODE` is `STATELESS`: a re-grade needs only the saved request, because `verifier_metadata` carries the
grade, the math topic, the prompt's example questions and the topic. There is no episode deadline:
- the agent makes one model call (`max_steps: 1`);
- the policy's output is bounded by `max_output_tokens`;
- grader calls are bounded by `call_judge`'s retries and `judge_parse_attempts`.

## Configuration

| Key | Default | Meaning |
| --- | --- | --- |
| `judge_model_server` | `edumath_judge_model` | Defined in `configs/edumath_judge_model.yaml` (OpenAI-compatible, `EDUMATH_JUDGE_*` env vars), pulled in by `configs/edumath.yaml` |
| `judge_chat_create_params` | `temperature: 0.0`, `max_tokens: 1024` | Grader sampling |
| `judge_prompt_fpath` | `prompts/judge.yaml` | Grader prompts (`mac`, `topic`, `error_type`), relative to this directory or absolute |
| `judge_structured_output` | `true` | Send a JSON-schema `response_format` |
| `judge_parse_attempts` | `2` | Grader calls per rubric before an unparseable reply masks the row |
| `judge_endpoint_max_concurrency` | `64` | Concurrent grader requests per server worker |
| `copy_threshold` | `0.95` | difflib ratio at or above which a question copies a prompt example |
| `error_analysis` | `true` | Ask the failure-reason rubric about every MaC "no" (one more grader call per such row) |

The grader model is not chosen yet. Set `EDUMATH_JUDGE_BASE_URL` and `EDUMATH_JUDGE_MODEL` (and
`EDUMATH_JUDGE_API_KEY` if needed), or replace `configs/edumath_judge_model.yaml` in `config_paths`.

## Metrics

`compute_metrics` leaves out masked rollouts and counts them in `masked_total`. It reports:

- **Scores** (percentages):
  - `pass@1[avg-of-k]/edumath` is the headline (strict reward).
  - `.../lenient` is the lenient reward.
  - `.../mac` is the MaC pass rate.
  - `.../topic` is the topic pass rate (interest rows only).
  - `pass@k` is also reported for each.
- **Rates**: `strict_format_rate`, `lenient_format_rate` and `copy_of_example_rate`.
- **Failure reasons**:
  - `mac_fail_total` and `error_analysis_missing_total`.
  - `error_type/<criterion>`: the share of analysed failures.
  - `specific_error/<criterion>/<error>`: the share within that criterion (the paper's Tables 6-9).
- **Readability and length**: `readability/{question,solution}/<metric>_mean` and `output_tokens_mean`.

## Data

`conversion.py` builds the rows from the pinned STEM dataset (see the benchmark READMEs). `interest_topics.py` holds
the topic list from `generate_with_interests.py`. `data/example.jsonl` has 5 rows for smoke tests: 3 `standard`
(grades 5, 4, 3) and 2 `interests`.

## Tests

`gym env test --resources-server edumath` runs:
- the verifier fixture (`tests/verifier_cases.jsonl`, grader replies scripted);
- tests for the parsers, copy check, prompts, scoring, masking, failure-reason analysis, readability, metrics,
  configs and conversion.

## Dependencies

`textstat==0.7.4` counts syllables with pyphen and needs no download. Later versions download the NLTK `cmudict`
corpus on first use, and 0.7.8 depends on the GPL-3.0 `cmudict` package. 0.7.4 imports `pkg_resources`, so the
server's environment is constrained to `setuptools<81`.
