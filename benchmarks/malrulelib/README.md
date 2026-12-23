# MalruleLib

MalruleLib ([Chen, Liu and Sonkar, arXiv 2601.03217](https://arxiv.org/abs/2601.03217), ACL 2026) measures whether a
model can reason about a specific student's systematic math error, a *malrule*. Given one problem that a student got
wrong and the student's answer, the model predicts the answer the same student gives on a new problem (Malrule Reasoning
Accuracy, MRA). Solving the problem correctly (CRA) and applying a described misconception (forward MRA, FMRA) are
controls. The paper's finding is that models solve the problems (CRA 65.7%) far better than they predict a student's
answer on a problem of another template (40.5% without the student's steps, 46.5% with them).

## Provenance

- Source: <https://github.com/sonkar-lab/malrulelib>, revision `8ddedfb637405ae1dc7483b068e3df39b9b7b575`
  (`data/raw_data.csv`, `data/experiment_pairs.csv`, `prompts/`, `malrules/`). The paper links
  <https://github.com/luffycodes/malrulelib>, which holds only a readme.
- Licence: **MalruleLib Non-Commercial License** (manifest: `LicenseRef-MalruleLib-NonCommercial`). Non-commercial use
  only; it forbids "training, fine-tuning, or evaluating commercial or closed-source large language models" and permits
  evaluating open-source LLMs whose weights are publicly available; attribution to the authors with a link to the
  repository is required, and derivative works must use the same terms. It is not compatible with Apache-2.0, so Gym
  ships none of its data, prompts or code: `prepare.py` reads them from a local clone, and the prepared file is
  git-ignored. Check the licence before running this benchmark.
- Data: 4,991 generated problems over 101 malrules and 501 (malrule, template) groups (the paper says 498), all with a
  malrule answer different from the correct one; 12,706 MRA pairs, 5,006 same-template and 7,700 cross-template. No
  filtering, except that FMRA covers 88 malrules (below).
- Rows: 34,704, one per model call:

| `task` | Rows | Model sees | Expected answer |
| --- | ---: | --- | --- |
| `cra` | 4,991 | the problem | the correct answer |
| `fmra` | 4,301 | the misconception's description D(m) and the problem | the malrule answer |
| `mra_same_answer_only` | 5,006 | a problem the student got wrong, the student's answer, a target problem of the same template | the student's answer to the target |
| `mra_same_with_steps` | 5,006 | as above, plus the student's work | as above |
| `mra_cross_answer_only` | 7,700 | as above, target of another template | as above |
| `mra_cross_with_steps` | 7,700 | as above, plus the student's work | as above |

  D(m) is the malrule class's `get_description()`. 13 of the 101 malrules in the data (690 problems) have no code in
  the public repository, so they have no description and no FMRA row; the paper's FMRA used all 4,991 problems.

## Task contract

- Prompts: built at preparation by the repository's own `build_conversation` functions (`prompts/solve_simple.py`,
  `prompts/forward_predict_with_description.py`, `prompts/malrule_predict_student_answer.py`): one system and one user
  message, asking for the answer as JSON, `{"Response": "<answer>"}` (`prompt_source: prepared`). No tools, no sandbox,
  one model turn. The expected and contrasting answers are only in the row's verifier fields, never in the prompt.
- Student work in `with_steps`: the concise step trace (`malrule_steps_concise`, the computation only) by default;
  `+prepare_script_args.steps=verbose` shows the annotated trace, which also names the misconception. The paper does not
  say which trace it showed.
- Preparation checks the SHA-256 of both data files against the pinned revision and the row counts above, and runs
  code from the clone (the prompt builders and the malrule classes).

## Scoring

Path A of the add-benchmark skill's failure-handling conformance: the resources server `malrulelib` grades with a pure
calculation inside `observe_programmatic_grading`. Reward 1 when the last `"Response"` value of the final answer (after
any reasoning) matches the expected answer, otherwise 0; no judge, no model call, no masking. An answer with no
readable `"Response"` scores 0 and is counted in `<task>/no_answer`.

The paper's scoring is "normalized matching for algebraic expressions and numerical matching with tolerance for
decimal answers"; its repository has no scorer, so `resources_servers/malrulelib` implements that description:
normalised text (case, spacing, Unicode, simple LaTeX, `x = ` before a value); exact rational numbers with currency and
units (units must agree when both answers give one); an unrounded float gold (six or more decimals, such as
`1.3333333333333333`) also accepts the value within 1e-6 or rounded to two or more decimals; polynomials compared as sums
of monomials; comma lists and pairs item by item, in order. Each row also carries the other answer of the same problem
(the malrule answer for CRA, the correct one for FMRA and MRA). A prediction that also matches that answer counts only
in the expected answer's exact normalised form, which matters for three problems whose two answers differ only in form
(such as a trailing zero or an unreduced fraction). On all 4,991 problems every answer matches itself and the
correct and malrule answers never match each other.

Units are scored both ways, because the paper does not say how it treats a bare number for an answer with a unit
(`6` for `6 meters`, `12` for `$12`):
- `reward` and `<task>/accuracy` accept the bare number;
- `reward_units_required` and `<task>/accuracy_units_required` count it wrong.

A unit the expected answer does not give is accepted in both. The two verdicts differ only on rows whose expected
answer has a unit.

Metrics, for the six tasks and for `all`: `<task>/accuracy`, `<task>/accuracy_units_required`, `<task>/no_answer` and
`<task>/count`. The headline (`primary_metric`) is `mra_cross_answer_only/accuracy`, the cross-template MRA without
steps that the paper's Table 1 uses. Report the units-required figure and `mra_cross_with_steps/accuracy` beside it.

## Run conditions

One sample per row (`num_repeats: 1`), as the paper. Sampling and the token budget come from the evaluation
(the paper used each model card's settings; gpt-oss: temperature 1.0, top_p 1.0). Time contract: there is no episode
deadline; each row is a single model call bounded by the evaluation's output-token budget and the model server's request
timeout, and a call that fails is a model failure, final like a wrong answer. Grading takes microseconds and cannot time
out. A resume compares the prepared data, repeats, model, prompts, sampling and grading (material); ports and placement
are operational.

## Commands

```bash
git clone git@github.com:sonkar-lab/malrulelib.git /path/to/malrulelib
git -C /path/to/malrulelib checkout 8ddedfb637405ae1dc7483b068e3df39b9b7b575
gym eval prepare --benchmark malrulelib +prepare_script_args.source_dir=/path/to/malrulelib
gym env validate malrulelib
gym env test malrulelib
gym eval run --benchmark malrulelib --model-type vllm_model --model <model> --model-url <url>/v1 \
    --split benchmark --output results/malrulelib/rollouts.jsonl
```

## Reference results (paper, Table 5)

| Model | CRA | FMRA | MRA same | MRA cross | MRA same, steps | MRA cross, steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt-oss-120b | 65.0 | 48.8 | 77.1 | 56.9 | 81.5 | 60.9 |
| gpt-oss-20b | 65.2 | 46.5 | 72.7 | 53.6 | 78.5 | 57.7 |
| Qwen3-80B-Think | 70.1 | 53.9 | 74.2 | 56.4 | 77.2 | 59.8 |
| Qwen3-4B | 67.3 | 17.4 | 61.1 | 39.1 | 55.7 | 34.6 |
| Llama-3.1-8B | 63.8 | 6.7 | 25.3 | 17.7 | 43.6 | 29.4 |
| All nine models | 65.7 | 32.3 | 56.1 | 40.5 | 64.6 | 46.5 |

## Reproduction check (gpt-oss-20b)

gpt-oss-20b was run on all 34,704 rows, 2026-12-19:
- one sample per row; temperature 1.0 and top_p 1.0, as in the paper; reasoning effort medium (the default; the paper
  does not state one); vLLM with the `openai_gptoss` reasoning parser;
- 34,704/34,704 rows complete, 0 failed.

| Task | Bare numbers accepted | Units required | Paper |
| --- | ---: | ---: | ---: |
| CRA | 71.6 | 67.9 | 65.2 |
| FMRA | 57.0 | 55.6 | 46.5 |
| MRA same | 77.5 | 75.2 | 72.7 |
| MRA cross | 61.9 | 57.0 | 53.6 |
| MRA same, steps | 82.3 | 81.3 | 78.5 |
| MRA cross, steps | 66.2 | 61.2 | 57.7 |

The gap to the paper comes mainly from how leniently answers are matched; the paper's scorer is not published:
- Requiring the exact normalised text gives 55.2 / 42.4 / 71.7 / 52.7 / 76.7 / 56.0, below the paper on every task.
- With units required, CRA and the four MRA cells come within 2.5–4 points of the paper.
- FMRA stays about 9 points higher: this FMRA covers only the 88 malrules with published code (4,301 of 4,991
  problems).

## Limitations

- FMRA covers 88 of the 101 malrules (above), so FMRA scores are not strictly comparable with the paper's.
- The matcher implements the paper's one-sentence description; its exact rules (tolerance value, unit and expression
  handling) are not published, so small differences from the paper's numbers can come from scoring.
- Problems are generated by templates; the 101 malrules and their templates are the authors' selection.

## Citation

```bibtex
@misc{chen2026malrulelib,
  title = {MalruleLib: Large-Scale Executable Misconception Reasoning with Step Traces for Modeling Student Thinking in Mathematics},
  author = {Xinghe Chen and Naiming Liu and Shashank Sonkar},
  year = {2026},
  eprint = {2601.03217},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2601.03217},
}
```
