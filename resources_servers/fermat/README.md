# FERMAT resources server

Scorer shared by [`benchmarks/fermat_ed`](../../benchmarks/fermat_ed) (error detection),
[`benchmarks/fermat_el`](../../benchmarks/fermat_el) (error localization) and
[`benchmarks/fermat_ec`](../../benchmarks/fermat_ec) (error correction). The policy sees one photo of a handwritten
grade 7-12 math solution into which an error (or a superficial, harmless change) was injected. From *Can
Vision-Language Models Evaluate Handwritten Math?* (Nath et al., 2025, [arXiv:2501.07244](https://arxiv.org/abs/2501.07244)).
The policy must be vision-capable. Only the paper's direct strategies are implemented (not the "+OCR" two-call
variants or the cascaded ED → EL → EC setup).

## Scoring

- **ED** (`task: ed`): the answer's 0/1 `Error` verdict is compared with `has_error` (False only for the superficial
  perturbations 5.1-5.3). Reward 1 for a match. Grading is programmatic; there is no grader model.
- **EL / EC** (`task: el` / `ec`): a grader model (not the model under test) applies the paper's rubric
  (`prompts/judge.yaml`, version `fermat_judge_v1`) and returns 0 or 1, which is the reward. The rubric is picked by
  `has_error`: Fig. 29 / 30 (EL) and Fig. 31 / 32 (EC). The grader receives:
  - EL: the question, the perturbed answer (`pert_a`, with its `\textcolor{red}{...}` markup), the GT error location
    (`pert_reasoning`, or "There is no error in the solution."), and the policy's localization and reasoning.
  - EC: the question, the gold answer (`orig_a`), the perturbed answer, and the policy's corrected answer and
    reasoning.
  - The handwritten image (`judge_sends_image`), so the grader must be vision-capable.
- **Deviation: "NA" on an erroneous solution is 0.** When `has_error` is true and the EL/EC prediction is the
  prompt's no-error answer (`NA` or `N/A`, optionally bold, in code/math or `\text{}`, with a final period), the
  reward is 0 and the grader is not called, whatever the reasoning says. The paper's rubrics (Fig. 30, 32) let the
  grader award 1 when an `NA` comes with reasoning that covers the error. In practice graders used that clause to
  overrule the dataset's error label ("the formula is only moved, so there is no mathematical error"): on three
  evaluated models they scored 57-65% of EC `NA` answers on erroneous solutions as 1, against 8-9% for EL. This
  makes EL/EC scores stricter than the paper's protocol. `NA` on a solution without an error still goes to the grader.
- The rubric text is transcribed verbatim from the paper's figures (the FERMAT repository ships no grader code or
  prompts). Two changes: the "Response Format" lines ask for a JSON object (`{"reasoning", "is_error_location_correct"}`
  or `{"reasoning", "is_error_correction_accurate"}`) instead of `**Is Error ...:** <0 or 1>`; and an "Inputs" block,
  which the paper does not show, fills the fields listed under "Provided Information" in order, with their labels.
  With `judge_structured_output` the verdict is constrained by a JSON-schema `response_format`.

### Parsing the policy's answer (lenient)

`<think>` / `<thinking>` blocks are removed first. An answer that is then empty scores 0 with no grader call
(`empty_response: true`); it is a model failure, not masked.

- ED: the last `Error: 0|1` label (with or without bold, `:` or `=`, value optionally in `<>`/`**`); failing that the
  last `\boxed{0|1}`; failing that a last non-empty line that is only 0 or 1. No verdict = reward 0
  (`predicted_error: null`), counted as a wrong prediction in every ED metric.
- EL / EC: the prediction is the text after the last `Error Localization:` / `Corrected Answer LaTeX:` label (with or
  without bold; `Corrected Answer:` and `Corrected Answer (LaTeX):` also match), the reasoning is the text before it
  without its `Reasoning:` label. Without the label the whole answer is graded as the prediction
  (`format_followed: false`).

The authors' parser (`steps/Step_*.py`) is strict: it requires `**Reasoning:** ... **Error:** <digit>` (or the
EL/EC field) and puts anything else in a `not_parsed` list, whose scoring the paper does not describe.

## Grading path and failures

Path A (the resources server observes it): EL/EC grading runs inside `observe_llm_judge_grading`, grader calls go
through `call_judge` on `/v1/chat/completions`, and `record_parsed_judge_verdict()` is called only after a valid
verdict was parsed (rejected replies: `record_rejected_judge_reply()`). ED grading and the empty-answer branch are
recorded with `observe_programmatic_grading`, as is an EL/EC `NA` on an erroneous solution.

| Failure | Handling |
| --- | --- |
| Grader unreachable, timeout, 408/429/5xx | `call_judge` retries, then raises a typed `judge_failed`; the base class's `judge_failsafe` masks the row |
| Grader reply without a valid 0/1 verdict | Re-asked up to `judge_parse_attempts` (default 2), then a masked `judge_unparseable` row |
| EL/EC row on a server without a grader | `ValueError` (configuration error); use the `fermat_el` / `fermat_ec` configs |
| Wrong answer, no verdict, empty answer, `NA` on an erroneous solution | Unmasked reward 0 |

`REVERIFY_MODE` is `STATELESS`: a re-grade needs only the saved request (`verifier_metadata` carries the question,
answers and perturbation explanation; the image is in the saved prompt). There is no episode deadline: the agent
makes one model call (`max_steps: 1`), the policy output is bounded by the run's `max_output_tokens`, and grader calls
are bounded by `call_judge`'s retries.

## Configuration

| Key | Default | Meaning |
| --- | --- | --- |
| `judge_model_server` | none (`fermat_judge_model` in the EL/EC configs) | Defined in `configs/fermat_judge_model.yaml` (OpenAI-compatible, `FERMAT_JUDGE_*` env vars) |
| `judge_chat_create_params` | none (`temperature: 0.0`, `max_tokens: 16384` in the EL/EC configs) | Grader sampling; the paper used temperature 0 |
| `judge_prompt_fpath` | `prompts/judge.yaml` | Rubrics `el_error`, `el_no_error`, `ec_error`, `ec_no_error` |
| `judge_sends_image` | `true` | Attach the handwritten image to the grader prompt |
| `judge_structured_output` | `true` | Send a JSON-schema `response_format` |
| `judge_parse_attempts` | `2` | Grader calls per rollout before an unparseable reply masks the row |
| `judge_endpoint_max_concurrency` | `64` | Concurrent grader requests per server worker |

The grader model is not chosen yet (the paper used GPT-4o, 94% agreement with humans on EL). Set
`FERMAT_JUDGE_BASE_URL` and `FERMAT_JUDGE_MODEL` (and `FERMAT_JUDGE_API_KEY` if needed) to a vision-capable,
OpenAI-compatible endpoint, or replace `configs/fermat_judge_model.yaml` in `config_paths`.

## Metrics

All metrics are under `<task>/` (`ed/`, `el/`, `ec/`) and are percentages. Masked rollouts are left out.

- Every task: `pass@1[avg-of-k]/accuracy` (mean reward; for EL and EC this is the paper's accuracy) and `pass@k`.
- ED adds `balanced_accuracy` (the paper's headline: mean of recall on erroneous solutions and specificity on
  superficially changed ones), `accuracy`, `precision`, `recall`, `specificity` and `f1` (paper Appendix D), pooled
  over all rollouts, with "error" as the positive class. `no_verdict_total` counts answers without a 0/1.
- Breakdowns `by_<key>/<value>/...`: `error_axis` (CO, CP, NO, PR, SU), `perturbation` (the 22 types, e.g.
  `1.5_copy_error`), `domain`, `grade`, `legible`, `good_image_quality`, `rotation`, `mcq` and `has_error`. For ED,
  `by_<key>/<value>/balanced_accuracy` is added where both classes occur (domain, grade, legibility, image quality,
  rotation, MCQ); error axes and perturbation types hold one class only, so their accuracy is the recall or
  specificity.
- `empty_response_total`; EL/EC also `format_not_followed_total` and `predicted_no_error_total` (`NA` predictions,
  on any row).

## Data

`conversion.py` turns the pinned Hugging Face dataset into Gym rows; see the benchmark READMEs for provenance.
`data/example.jsonl` holds 5 rows with the smallest images (ED error + superficial, EL error, EC error +
superficial) for smoke tests.

## Tests

`gym env test --resources-server fermat` runs the verifier fixture (`tests/verifier_cases.jsonl`, grader replies
scripted, placeholder image), parser, prompt, masking, metrics and conversion tests.
