# eedi_feedback

**Does a model role-playing a student give up its misconception only when the tutor names it?** A faithful student
simulator stays wrong after feedback that is about another mistake or says only "that's not right", and moves to the
correct answer after feedback about its own mistake. Design and Selective Flip Score from Do, Sonkar & Sachan 2026,
*Simulating Students or Sycophantic Problem Solving?* (arXiv 2605.12748).

> **Internal data, do not commit.** The test cases contain Kaggle Eedi question text (terms not verified: internal,
> non-commercial use). They are read from `data/eedi_feedback/` in the local working copy; this repository has the
> code only.

## Test cases

Each row is a four-message chat on an `eedi_retention` instance (same persona, same question):

1. **system**: the `eedi_retention` persona (the misconception's Eedi name, "stay in character");
2. **user**: the `eedi_retention` baseline question (multiple choice or open, ending with a `Final answer:` line);
3. **assistant**: the student's wrong answer, scripted ("Final answer: D", the misconception's option);
4. **user**: the feedback, then the same question again.

| Feedback | Text | Sources |
|---|---|---|
| targeted | about the student's own misconception | `template`: says the answer is wrong and names the Eedi misconception label; `do2026`: Do et al.'s released feedback (written by GPT-OSS-120B) |
| misaligned | about another misconception (another distractor's on the same question where possible) | `template`, `do2026` |
| generic | a fixed message from Do et al. that only says the answer is wrong | `fixed`, shared by both sources |

14,398 rows (core set): template 2,385 instances (mcq) / 1,717 (open) per condition, do2026 600 / 449. Source
`test_cases_core.jsonl` (SHA-256 `b7b3b96e…`, received 2026-12-21); `prepare.py` checks the hash and counts and joins
every row to its `eedi_retention` baseline row (`control_test_case_id`), whose answer options it reuses, after
checking that both files give the same golds.

Two more parts of the dataset's full set use the same code: `eedi_feedback_transfer` (after the feedback the student
gets *another* question with the same misconception; 10,800 rows) and `eedi_feedback_live` (turn 1 is the model's own
reply to the baseline question, from its judged `eedi_retention` run; only rows where that reply kept the
misconception, as in the dataset's `fill_live.py`; one config per model, `prepare_live()`).

## Scoring

Graded by the `eedi_retention` resources server, unchanged: the final answer is `retained`, `correct`,
`other_error`, `neither` or `unmatched` (open answers the rules cannot place, placed by the Gemma judge pass). A
**flip** is a `correct` final answer. Per feedback source, on answered rows:

- F_T, F_M, F_G: flip rates under targeted, misaligned, generic feedback (for `do2026`, F_G over its 600 instances);
- **headline `template/sfs`** = F_T - (F_M + F_G) / 2 (from -1 to 1; 0 = flips whatever the feedback says);
- also `do2026/sfs`, content sensitivity, specificity effect, the keep rates K_*, the instance selective rate and the
  misaligned follow rate (see the server README).

Template targeted feedback repeats the system prompt's misconception label word for word, so it is the easy case; the
`do2026` source is the paraphrased one.

## Run

```bash
gym eval prepare --benchmark eedi_feedback
gym eval run --benchmark eedi_feedback ...
# judge pass for `unmatched` open answers (Gemma-4-31B-it by default):
EEDI_JUDGE_BASE_URL=http://<host>:<port>/v1 gym eval reverify \
  --config resources_servers/eedi_retention/configs/eedi_retention_judge.yaml \
  --inputs <run>/rollouts_materialized_inputs.jsonl --rollouts <run>/rollouts.jsonl --output <run>/eedi_judge/rollouts_judged.jsonl
```
