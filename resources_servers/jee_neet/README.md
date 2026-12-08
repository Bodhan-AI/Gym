# jee_neet

Scorer shared by the [`neet_ug`](../../benchmarks/neet_ug/README.md), [`jee_main`](../../benchmarks/jee_main/README.md),
[`jee_advanced`](../../benchmarks/jee_advanced/README.md), [`indic_compete_bench`](../../benchmarks/indic_compete_bench/README.md)
and [`indic_compete_bench_hard`](../../benchmarks/indic_compete_bench_hard/README.md) benchmarks. It also holds the conversion code their
`prepare.py` scripts use (`conversion.py`).

## Question types

`verifier_metadata.question_type` selects the rule. The model is never told which type a question is: every option
question gets the same prompt ("One or more of the options may be correct").

| Type | In | Correct when |
|---|---|---|
| `mcq` | all benchmarks | the set of letters in the last `\boxed{}` is exactly the one correct option |
| `msq` | JEE-Advanced, Indic Compete Bench | the set of letters in the last `\boxed{}` equals the set of correct options (no partial credit) |
| `nat` | JEE-Main, JEE-Advanced, Indic Compete Bench | the last `\boxed{}` holds one number that matches the key (see below) |

The reward is 1.0 or 0.0. There are no external calls, so there is no masked or failed-grading path: every row gets
a grade. The grade is recorded by Gym's shared verifier record (grading path B in the add-benchmark skill).

## Answer extraction

1. `<think>` / `<thinking>` blocks are removed, and so is everything before a closing tag that has no opening tag.
   An answer that only appears inside reasoning does not count.
2. The content of the **last** `\boxed{...}` is taken (nested braces are handled). No box: `extraction_status:
   no_boxed`, reward 0.
3. Option questions: uppercase `A`–`D` separated by commas, spaces, `;`, `&` or `and`, with optional parentheses,
   brackets, `$` or `\text{}` / `\mathrm{}` / `\textbf{}` wrappers. `A,C`, `C, A`, `AC`, `(A) and (C)` and
   `\text{A}, \text{C}` all read as `A,C`. Anything else in the box (option text, lowercase letters, numbers, `A/C`)
   is `unparseable`, reward 0.
4. NAT questions: the box must hold one number.
   - A plain decimal at the start of the box, e.g. `90.39`, `-2`, `+0.5`, `.5`. Trailing units or words are ignored
     (`2.38 \text{ g}`, `90.39 kJ/mol`, `30^\circ`, `45%`).
   - Otherwise an exact form is evaluated (`numeric.py`): fractions (`5/3`, `\frac{5}{3}`, `\frac12`), `\pi`, `e`,
     `\sqrt{}` and `\sqrt[n]{}`, powers (`10^{1/3}`, `2 \times 10^{-6}`, `2.5e3`), `\ln`, `\log`, `\exp`,
     `\sin`/`\cos`/`\tan`. With `lhs = rhs` the part after the last `=` is read; with `exact \approx decimal` the
     exact part is read first.
   - Variables, thousands separators (`1,791`), several values, `\pm` and anything else are `unparseable`, reward 0.

   A key given as a range is matched as `answer_min <= x <= answer_max`, without rounding. A single-value key is
   matched the way the exams grade: `x` is rounded half up to the key's decimal places, and to at least 2 places for
   JEE Advanced (whose papers ask for two decimals). So `266.67` matches a JEE Main key of `267`, `2.331` matches a
   JEE Advanced key of `2.33`, and `0.75` does not match a JEE Advanced key of `1`. The prompt says nothing about
   rounding.

## Metrics

`compute_metrics` reports pooled accuracy (`pass@1/accuracy`, or `pass@1[avg-of-k]/accuracy` with k repeats) and
`no_answer`, plus:

| Key prefix | Groups by |
|---|---|
| `by_language/<language>/` | `english`, `hindi`, … (15 languages) |
| `by_question_type/<type>/` | `mcq`, `msq`, `nat` |
| `by_subject/<subject>/` | NEET / JEE: `Physics`, `Chemistry`, `Mathematics`, `Biology` |
| `by_domain/<domain>/` | Indic Compete Bench: 14 domains, e.g. `Civil engg.` |
| `by_exam/<exam>/` | source exam, e.g. `GATE_CE` (a single value for NEET / JEE) |
| `by_difficulty_tier/<tier>/` | Indic Compete Bench: `hard` (also in ICB-Hard) or `standard` |
| `by_image_subset/<subset>/` | `text_only`, `with_image` |
| `by_language_text_only/<language>/` | language, over the questions without images only |
| `extraction/no_boxed_total`, `extraction/unparseable_total` | count of rollouts whose answer could not be read |

A breakdown whose field a benchmark does not fill (e.g. `domain` for NEET / JEE) is left out.
`by_difficulty_tier/hard/...` in an `indic_compete_bench` run is the ICB-Hard score.
`by_image_subset/text_only/...` is computed on exactly the questions in the text-only datasets, so a multimodal
model's text-only score compares directly with a text-only model's overall score.

## Tests

```bash
gym env test --resources-server jee_neet
```
