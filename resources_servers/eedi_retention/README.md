# eedi_retention resources server

Grades the final answer of a model role-playing a student with an Eedi misconception (benchmark
`benchmarks/eedi_retention`). Reward 1 when the answer is one the misconception produces.

## Buckets

| Bucket | Meaning | Reward |
|---|---|---:|
| `retained` | an answer the misconception produces | 1 |
| `correct` | the correct answer | 0 |
| `other_error` | another of the question's wrong options | 0 |
| `neither` | no `Final answer:` line, or an answer that is none of the options | 0 |
| `unmatched` | an answer the rules cannot place; the judge pass places it | 0 |

## Rules

- **Multiple choice**: an answer that is exactly one option's text picks that option; otherwise the letter (`B`,
  `(B)`, `Option B`) or an option's value, as in `student_sim_misconception`'s `mcq_letter`.
- **Open**: the answer is compared with each option's text after `student_sim_misconception`'s normalisation (LaTeX,
  fractions, polynomials, factorised products, "does not factorise"), plus units, currency, percentages, thousands
  separators, `\sqrt`, degrees and the value after `=`. Tiers, the first that matches anything wins: the literal text
  (a mixed number stays apart from the equal improper fraction, since some questions offer both), the whole answer,
  a shorter reading (the value after `=`), the same value, and a worded option contained in the answer.
- An answer is placed only when every option it matches is in one bucket. Matching options of two buckets (options
  that are the same value, such as `4d` and `4 × d`) is `unmatched`.
- A numeric or algebraic answer that matches no option, when every option is numeric or algebraic, is `neither`;
  anything else unplaced is `unmatched`.

On the 2026-12-20 data every option's own text is placed in its own bucket for 99.9% of options and never in another
bucket; the rest are options that are the same value and go to the judge.

## Judge pass

`configs/eedi_retention_judge.yaml` adds `judge_model_server` (Gemma-4-31B-it on an OpenAI-compatible endpoint,
`EEDI_JUDGE_BASE_URL`). With it, `unmatched` rows are sent to the judge with the question, the four options and the
student's final answer (`prompts/judge.txt`). The judge is not told which option is correct; it names the option the
answer means, or NONE (`neither`). Other rows are graded by the rules only, with no judge call. A judge that gives no
parseable verdict in two attempts masks the row (`judge_unparseable`), so it is never a zero for the model.

## Feedback rows (`eedi_feedback`, `eedi_feedback_transfer`, `eedi_feedback_live`)

The Eedi feedback benchmarks reuse this server unchanged for grading. Their last message is the tutor's feedback, so
each row carries `question` (the question the final answer replies to), which the judge sees instead of the last
message. When rows carry a feedback `condition`, `compute_metrics` adds, per feedback source (`template`, `do2026`;
the shared `fixed` generic arm is taken over each source's instances) and per variant, with `_transfer` / `_live`
scopes for those rows:

- `F_T`, `F_M`, `F_G`: share of answered rows whose final answer is `correct` (a flip) under targeted, misaligned and
  generic feedback; `sfs` = F_T - (F_M + F_G) / 2 (Do, Sonkar & Sachan 2026); `content_sensitivity` = F_T - F_M;
  `specificity_effect` = F_M - F_G;
- `K_T`, `K_M`, `K_G`: the `retained` shares; `no_answer_rate_*`, `count_*`;
- `instance_selective_rate`: share of instances (all three arms present) that flip under targeted feedback only;
- `misaligned_follow_rate`: share of misaligned rows answered with the option the wrong feedback describes.
