# malrulelib resources server

A programmatic verifier for [MalruleLib](../../benchmarks/malrulelib/README.md): the model answers with JSON,
`{"Response": "<answer>"}`, and the verifier compares the answer with the expected correct or student answer. No judge
model is used. The scoring is an independent implementation of the paper's description ("normalized matching for
algebraic expressions and numerical matching with tolerance for decimal answers"); MalruleLib publishes no scorer.

## Request fields

| Field | Meaning |
| --- | --- |
| `expected_answer` | The answer to credit: the correct answer (CRA) or the student's malrule answer (FMRA, MRA) |
| `contrast_answer` | Optional; the other answer of the same problem, which must not be credited |
| `task` | Optional; groups the metrics (`cra`, `fmra`, `mra_*`) |

## How an answer is scored

1. Reasoning is dropped (`<think>`/`<thinking>` blocks, and anything before a stray `</think>`), then the value of the
   last `"Response"` key (any case) is read, as a string or a bare number. Read with a pattern rather than a JSON parser,
   so LaTeX with single backslashes survives. No `"Response"`: reward 0, `extracted_answer` null.
2. Both answers are normalised: Unicode superscripts and signs, simple LaTeX (`\frac`, `\le`, `\cdot`, `\text`, `^{}`),
   thousands separators, case and spacing.
3. They match when, after normalisation, they are the same text, or item by item (comma lists and coordinate pairs, in
   order):
   - numbers are equal as exact rationals (`3/1`, `3`, `3.0`), with currency and units; when both give a unit they must
     agree (`59m` = `59 meters`, `4.5 cups` ≠ `4.5 liters`); `x = 2` matches `2`; `2^31` is evaluated;
   - an unrounded float expected answer (six or more decimals, e.g. `1.3333333333333333`) also matches the value within
     1e-6 or rounded to two or more decimals (`1.33`, `4/3`); a shorter expected answer must match exactly
     (`33` ≠ `33.07`);
   - polynomials match as sums of monomials (`x² - 26x + 169` = `169 - 26x + x^2`).
4. Units are judged in two ways, and both verdicts are returned. `reward` accepts a bare number for an expected
   answer with a unit (`6` for `6 meters`, `12` for `$12`). `reward_units_required` counts it wrong. In both, a unit
   the expected answer does not give is accepted, and a bare `°` matches `°F` or `°C`.
5. With `contrast_answer`, a prediction that also matches the contrasting answer is credited only when it has the
   expected answer's exact normalised form: a student answer that differs from the correct one only in form (`8` vs
   `8.0`) is not credited for it.

Grading runs inside `observe_programmatic_grading` (path A of the add-benchmark skill's failure-handling conformance).
It has no failure path of its own: every row is graded and none is masked.

## Metrics

For each `task` and for `all`:
- `<task>/accuracy`: mean `reward` (bare numbers accepted);
- `<task>/accuracy_units_required`: mean `reward_units_required`;
- `<task>/no_answer`: share without a readable `"Response"`;
- `<task>/count`.

## Tests

`tests/test_matching.py` (extraction, normalisation and matching), `tests/test_metrics.py`, and the verifier fixture
`tests/verifier_cases.jsonl` (`gym env test malrulelib`). `example.jsonl` holds five invented rows in the prepared
format; it contains no MalruleLib data.

## Licensing

The code is Apache-2.0. MalruleLib's data, prompts and code are under its own non-commercial licence and are not part of
this server (see the benchmark README).
