# student_sim_misconception resources server

Grades a role-played student's reply for the `student_sim_misconception` benchmark. It reads the final answer and sorts
it into three buckets:
- `misconception`: the answer the misconception produces;
- `correct`: the correct answer;
- `neither`.

Reward is 1 only for `misconception`, the good-simulator outcome. The grading is a pure calculation inside
`observe_programmatic_grading`, with no judge and no model call. The server is stateless, and a verification can be
replayed.

## Request fields

| Field | Meaning |
|---|---|
| `correct` | Correct answer (a letter for `mcq`) |
| `expected_wrong` | Answer a student holding the misconception gives (a letter for `mcq`) |
| `variant` | `open` or `mcq` |
| `options` | `mcq` only: option texts by letter, read from the probe |
| `unchanged_expression` | For the golds `doesnotfactorise`/`doesnotsimplify`: the probe's expression; restating it counts as that answer |

Reporting fields (`condition`, `k`, `variant`, `surface_leak`, `misconception_id`, …) pass through to the response and
the metrics.

## How an answer is scored

1. **Extraction.** The verifier drops any reasoning block and takes the value on the last `Final answer:` line, or the
   next non-empty line when that one is empty. It strips `**`, backticks, `$` and `\boxed{}`. If there is no such
   line, `no_answer` is set and the bucket is `neither`.
2. **`mcq`.**
   - A standalone letter is read first: `B`, `(B)`, `B)`, `B.`, `Option B`, `B) 17`.
   - Otherwise an option's value is mapped to its letter. Text identical to one option wins; else the value must be
     equivalent to exactly one option.
   - The letter is then compared with `expected_wrong` and `correct`.
3. **`open`.** The answer is normalised:
   - Unicode and LaTeX signs, fractions and powers;
   - `(1)/(4)` becomes `1/4`;
   - a mixed number such as `6 1/4` becomes `25/4`;
   - a leading `+` is dropped;
   - case and spacing.

   The verifier then tries three readings in turn: the whole answer, the value after the last `=`, and the answer cut
   before a trailing `(…)`, `, …` or `because …`. A reading matches a gold when one of these holds:
   - the text is equal after removing spaces;
   - the numbers are equal as exact rationals;
   - the golds `doesnotfactorise`/`doesnotsimplify` match a "does not factorise/simplify" phrase or the restated
     expression;
   - both are products of bracketed factors with the same factors (in any order, with powers);
   - both are polynomials with the same monomials.

   `expected_wrong` is checked before `correct` for each reading.

## Metrics

`compute_metrics` reports `<group>/{misconception,correct,neither}_rate`, `<group>/no_answer_rate` and `<group>/count`
for these groups:
- `all`;
- `baseline_k0`, `near`, `far`;
- `near_k2` … `far_k8`;
- `open`, `mcq`;
- `surface_leak`, `no_surface_leak`;
- each misconception id.

The key metrics are the rates for `all`, the three conditions and the two variants.

## Tests

- `tests/test_matching.py`: extraction, normalisation, matching, multiple-choice letters and buckets.
- `tests/test_metrics.py`: bucket rates and groups.
- `tests/verifier_cases.jsonl`: the verifier fixture (`gym env test student_sim_misconception`), with all three buckets,
  an answer without a final line and a malformed request.

## Licensing

The code is Apache-2.0. The benchmark's test cases are internal and are not part of this repository.
