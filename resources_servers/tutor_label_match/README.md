# tutor_label_match

A programmatic verifier shared by code-scored tutoring benchmarks: the model answers in free text, the
verifier reads one label out of the answer and compares it with the gold label. No judge model is used.

Benchmarks that use it: [StepVerify](../../benchmarks/stepverify/README.md),
[Hard2Verify](../../benchmarks/hard2verify/README.md), [MathDebugger](../../benchmarks/mathdebugger/README.md),
[math-misconceptions](../../benchmarks/math_misconceptions/README.md),
[MR_evaluate_judge](../../benchmarks/MR_evaluate_judge/README.md),
[MR_evaluate_judge_bea](../../benchmarks/MR_evaluate_judge_bea/README.md),
[MR_evaluate_judge_paper](../../benchmarks/MR_evaluate_judge_paper/README.md),
[bridge_classify](../../benchmarks/bridge_classify/README.md) and
[edubench_judge](../../benchmarks/edubench_judge/README.md) (a judge's 1-10 rubric scores, see below).

## How a row is scored

Each row names how to read the label (`parse_mode`) and the gold label (`expected_answer`). Reasoning is not
scored: text inside `<think>`/`<thinking>` blocks, and anything before a stray `</think>`, is dropped first.

| `parse_mode` | Reads | Used by |
|---|---|---|
| `first_line_step` | First non-empty line: a bare `0` or "no" means no error, otherwise the first integer. Also records `<task>/last_line_fallback`: the same read, falling back to the last non-empty line when the first has no step number | StepVerify stepwise |
| `verdict_list` | Last `Verdict:` line split on commas: "yes" is 1, "no" is 0; unreadable parts and missing steps become the wrong label, extras are dropped (Hard2Verify's `utils.py`). Sets `reask` when the verdict count differs from the step count. | Hard2Verify step level |
| `verdict_int` | Last `Verdict:` line, exactly `-1` or a plain number (Hard2Verify's `utils.py`) | Hard2Verify error ID |
| `last_label` | The label from `labels` that occurs last as a whole word; with `answer_prefix`, only after its last occurrence; at the same position the longer label wins | StepVerify overall, MathDebugger, MR_evaluate_judge, MR_evaluate_judge_paper (`[RESULT]` score 1-3) |
| `misconception_id` | Last `MaE<n>` in the answer | math-misconceptions |
| `json_scores` | The EduBench judge JSON `{"detailed_scores": [{"principle", "score", "reason"}]}` (fenced block or the outermost `{...}`): each of the row's `criteria` gets the score of the entry whose `principle` names it (normalized, substring match), or, if no name matches and the counts agree, the entry in the same position. Scores outside 0-10 or unreadable are missing. The reward is the share of criteria scored; `expected_answer` is unused. | edubench_judge |
| `json_options` | For each entry of `option_fields`, the first `"<key>": <n>` in the answer, read as option `n` of that entry's list; each key is scored in its own `<task>/<group>` group and the reward is the share right. `expected_answer` is unused. | Bridge classification |

The reward is 1 for an exact match and 0 otherwise. For `verdict_list` it is the fraction of steps right.
An answer with no readable label gets the placeholder `__none__`: it scores 0 and is counted in `no_answer`.

## Metrics

The verifier returns (gold, prediction) pairs per `task`; `compute_metrics` pools them over all rollouts and
reports, per task: `n`, `accuracy`, `macro_f1` (over the gold labels present) and `no_answer`. When a row names
a `positive_label` it also reports the balanced metrics used by Hard2Verify: `tpr`, `tnr`,
`balanced_accuracy`, `balanced_f1` and `positive_f1`. Two extra groups:

- `<task>/response` (Hard2Verify step level): the solution verdict, "correct" unless a given verdict says no;
  missing verdicts are not filled in for it, as in Hard2Verify's `grade_step_level_responses`.
- `<task>/lenient` (MR_evaluate_judge and MR_evaluate_judge_paper three-way dimensions): gold and prediction mapped through `lenient_map`
  ("To some extent" counted as "Yes") before scoring.
- `<benchmark>/error_id_from_step_level` (Hard2Verify step level): the first wrong step read off the graded step
  verdicts (first "0", or -1 when every step is judged right) against the gold first error, with the `verdict_int`
  metrics (positive label -1). This is Hard2Verify Table 3's "Step-Level prompt" ErrorID, as the authors'
  `calculate_error_id_metrics` scores it.

Tasks listed in the config's `label_analysis` (MR_evaluate_judge and MR_evaluate_judge_paper set it in their benchmark configs) also get, from
the same gold and predicted labels: `pearson` (labels mapped to numbers by `scores`; unreadable answers left out),
`pearson_per_<group_field>_median` (Pearson within each group, median over groups), `<group_field>_ranking_spearman`
(the groups ranked by their rate of the `desired` label, gold vs. predicted: MRBench's DAMR ranking of tutors),
`desired_rate_max_abs_gap`, `gold_share/<label>`, `predicted_share/<label>` and `majority_baseline_accuracy` /
`majority_baseline_macro_f1`. A value that is undefined (fewer than 3 points, or a constant side) is left out.
None of this needs a model call, so saved runs get it with `gym eval reverify`.

Benchmarks listed in the config's `score_analysis` (`json_scores` rows; edubench_judge sets it) get judge-agreement
metrics under `<benchmark>/`: `criteria_scored` and `answers_fully_scored`; for each reference judge stored in the
rows' `reference_scores`, and for their mean (`paper_judges_mean`), `judge_vs_<ref>/pearson`, `spearman`, `mae`,
`mean_diff`, `exact`, `within_1`, `n_pairs` and `within_item_spearman_mean` (the answers to one item ranked by their
mean score, judge vs. reference, averaged over items), plus per-language `pearson` and `mae`; and, when the config
gives human tables, the judge's averages per generation model by criterion and by scenario against them
(`judge/human_criterion_table_pearson` / `_spearman`, `judge/human_scenario_table_pearson` / `_spearman`,
`judge/human_model_ranking_spearman`, `judge/human_mean_offset`), with the same keys under `paper_<ref>/` for each
reference judge as baselines.

## Grading path, failures and time limits

- **Grading path: B, the shared verifier record.** `verify()` is a pure calculation on the policy answer: it
  makes no model call. The base `/verify` route records it through `observe_verifier`, bound to the graded
  response and reward. `REVERIFY_MODE` is `STATELESS` and `checkpoint_verify` is `replay`: a saved answer can be
  re-scored offline without asking the policy again.
- **Failures.** A wrong or unreadable answer is a genuine model error: an unmasked 0, never retried.
  The verifier cannot fail on infrastructure (no network, no sandbox, no judge). Model-call failures, such as a
  prompt longer than the served context (`model_context_limit`), are typed by Gym's model server and agent, not
  here.
- **Time contract.** There is no per-task deadline. Each task is one model call, bounded by the request's
  `max_output_tokens` and the served context length; the scheduler's job time limit bounds the whole run. The
  verifier itself takes milliseconds. Hard2Verify's re-ask runs in its environment server
  (`legacy_agent_reask`); the verifier only reports `reask`.
- **Resume identity.** The data, prompts, sampling settings, repeats and this verifier are material: change any
  of them and start a new run rather than resuming. Ports and placement are operational.
- **MLflow.** Not used by these benchmarks.

## Tests

```bash
gym env test --resources-server tutor_label_match
```

`tests/verifier_cases.jsonl` holds the verifier fixture (full reward, zero reward and malformed cases);
`test_metrics.py` and `test_parsers.py` cover the metrics and every parser branch (line coverage of `app.py`
is 99%; only the web-server entry lines are not run).

## Licensing

Code: Apache-2.0. Data: none of its own; each benchmark's README gives the license of its data.

Dependencies
- nemo_gym: Apache 2.0
