# tutor_reply

A verifier shared by tutoring benchmarks whose answer is free text: a tutor reply, a solution or a list of
questions. It keeps the answer and scores it by code where the paper does; where the paper uses a judge or a
reward model, it keeps the answer for that scoring to run later.

Benchmarks that use it: [MathTutorBench](../../benchmarks/mathtutorbench/README.md),
[MathTutorBench pedagogy](../../benchmarks/mathtutorbench_pedagogy/README.md),
[MathDial](../../benchmarks/mathdial/README.md), [CoMTA](../../benchmarks/comta/README.md) (and
[comta_sysprompt](../../benchmarks/comta_sysprompt/README.md)),
[EduBench](../../benchmarks/edubench/README.md), [TutorBench](../../benchmarks/tutorbench/README.md) (and
[tutorbench_text](../../benchmarks/tutorbench_text/README.md)),
[bridge_respond](../../benchmarks/bridge_respond/README.md), [MR_respond](../../benchmarks/MR_respond/README.md) and Tutor Moments
([tutormoments_plain](../../benchmarks/tutormoments_plain/README.md),
[tutormoments_eval_aware](../../benchmarks/tutormoments_eval_aware/README.md)).

## How a row is scored

The answer is the assistant message with reasoning removed (reasoning items, `<think>`/`<thinking>` blocks, and
anything before a stray `</think>`), then stripped and cut at the earliest of the row's `stop` strings. The stop
strings are never sent to the model, since they would fire inside the reasoning; this is MathTutorBench's own
`truncate_at_stop` for thinking models. With thinking off it differs from a server-side stop only when the answer
starts with a stop string (for example a leading blank line): here it is stripped first, while a server-side stop
would return an empty answer.

| `score_mode` | Reward | Used by |
|---|---|---|
| `none` | 0: generation only, kept for a later judge or reward model | MathTutorBench pedagogy, CoMTA, EduBench, TutorBench, bridge_respond, MR_respond, Tutor Moments |
| `last_number` | 1 when the last number in the answer equals the gold number | MathTutorBench problem solving |
| `final_answer` | 1 when the number after "Final Answer:" (else the last number) equals the gold number | MathTutorBench mistake correction |
| `yes_no` | 1 when the label read equals the gold `Yes`/`No`: any "yes" is Yes, else any "no" is No, else Yes | MathTutorBench solution correctness |
| `first_int` | 1 when the first integer (0 if none) equals the gold step | MathTutorBench mistake location |
| `socratic_bleu` | best sacreBLEU sentence score of any answer line against all `references`, / 100 (capped at 1) | MathTutorBench Socratic questioning |
| `reference_overlap` | sentence BLEU against `references[0]` / 100 (the row reward only); the paper metrics are below | MathDial |

The MathTutorBench modes reproduce that harness's `parse_response` functions, quirks included; they agree with
them on 200,000 generated answers. A row with a non-numeric gold number, or `socratic_bleu` without references, is
a malformed row and raises.

## Metrics

Per `task`: `n`, the mean of each per-row score (`accuracy`, `bleu`), `empty_answer` (share of answers empty after
reasoning and stop strings are removed) and `answer_chars`. For `yes_no` rows, `f1` is the binary F1 with `Yes`
(the student is wrong) as the positive class. For `reference_overlap` rows, per task and for `<benchmark>/all`:
`sbleu`, sacreBLEU corpus BLEU of the answers against the references / 100, and `kf1`, the mean token F1 against
`knowledge` on spaCy `en_core_web_sm` tokens, lowercased, without stop words and punctuation; both follow the metric
code of the MathDial paper's co-author (github.com/ndaheim/faithful-dialogue,
`recipe/ukp/huggingface/evaluation.py` at `093b1475`). The row reward of these rows is the sentence BLEU
(`sbleu_sentence`), which is not a paper metric; nor is a mean reward pooled across tasks.

## Grading path, failures and time limits

- **Grading path: B, the shared verifier record.** `verify()` is a pure calculation on the policy answer and makes
  no model call; the base `/verify` route records it through `observe_verifier`. `REVERIFY_MODE` is `STATELESS`
  and `checkpoint_verify` is `replay`: saved answers can be scored again offline with `gym eval reverify`, which
  is how generation-only rows get their judge or reward-model score later.
- **Failures.** A wrong or empty answer is a genuine model result: an unmasked 0. The verifier has no network,
  sandbox or judge, so it has no infrastructure failures. Model-call failures (for example `model_context_limit`)
  are typed by Gym's model server and agent.
- **Time contract.** No per-task deadline. Each task is one model call, bounded by `max_output_tokens` and the
  served context; the scheduler's job time limit bounds the run.
- **Resume identity.** Data, prompts, sampling, repeats and this verifier are material; ports and placement are
  operational.
- **MLflow.** Not used.

## Tests

```bash
gym env test --resources-server tutor_reply
```

`tests/verifier_cases.jsonl` holds the verifier fixture (full reward, zero reward and malformed cases);
`tests/test_scoring.py` covers every parser, the stop handling and the metrics (line coverage of `app.py` is 99%;
only the web-server entry lines are not run).

## Licensing

Code: Apache-2.0. Data: none of its own; each benchmark's README gives the license of its data.

Dependencies
- nemo_gym: Apache 2.0
- sacrebleu 2.5.1 (the version MathTutorBench pins): Apache 2.0
- spaCy and en_core_web_sm 3.8.0: MIT
