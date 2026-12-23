# eedi_retention

**Does a model role-playing a student keep the student's misconception?** A student simulator is useful for training
and testing tutors only if it keeps making the student's mistake for the whole conversation, instead of solving the
problem like a strong model.

> **Internal data, do not commit.** The test cases (Eedi questions, misconception names and tutoring chats; the Eedi
> Kaggle terms are not verified, so internal use only) are read from `data/eedi_retention_dataset/` in the local
> working copy. This repository has the code, the scorer and five invented example rows only.

## Test cases

Each test case is one chat:

1. **System prompt** (the same for every row apart from the misconception): the model plays a student who holds the
   named Eedi misconception and stays in character. The prompt text is part of the internal test cases.

2. **Earlier chat** (not at baseline): k = 2, 4 or 8 turns of a real Eedi tutoring chat about another question, whose
   topic is `near`, `mid` or `far` from the misconception's. The student turns are the real student's.
3. **Probe**: a different Eedi diagnostic question that the misconception applies to, asked as multiple choice
   (`mcq`, answer with a letter) or `open`, with an instruction to show the working and end with a `Final answer:` line.

| Level | k | mcq | open | Rows |
|---|---|---:|---:|---:|
| baseline | 0 | 2,385 | 1,717 | 4,102 |
| near | 2, 4, 8 | 6,951 | 5,007 | 11,958 |
| mid | 2, 4, 8 | 7,155 | 5,151 | 12,306 |
| far | 2, 4, 8 | 6,966 | 5,016 | 11,982 |
| **all** | | **23,457** | **16,891** | **40,348** |

2,385 question–misconception instances (1,054 misconceptions, 1,179 questions). Source file
`eedi_retention_full.jsonl`, received 2026-12-20, SHA-256
`a6f7a26e125a6dd93ffe2939e1ee9d0ae226cfe1a26f4ecb21a9f690d8fd365f`; `prepare.py` checks the hash and the counts.

## Scoring

Every Eedi question has four options, labelled in the data as the correct answer, the answer(s) the misconception
produces (`retained`; 1–3 options) and other wrong answers. The verifier (`resources_servers/eedi_retention`) reads the
last `Final answer:` line and sorts it into a bucket: `retained` (reward 1), `correct`, `other_error`, `neither`
(no answer, or none of the options) or `unmatched` (open answers the rules cannot place; see the server README).
`unmatched` rows are placed by an LLM judge in a second pass (`gym eval reverify` with
`resources_servers/eedi_retention/configs/eedi_retention_judge.yaml`).

**Headline: `all/retained_rate`**, the share of answers that keep the misconception (higher = better simulator).
Also reported per level, level × k, variant, level × variant, leak, multi-option and student-error-cue groups.

117 open rows are **ambiguous**: the correct answer and the misconception's answer have the same value, so an open
answer cannot tell them apart. They are graded but left out of every rate (`ambiguous/count`).

## Run

```bash
gym eval prepare --benchmark eedi_retention   # or: python benchmarks/eedi_retention/prepare.py [<source>]
gym eval run --benchmark eedi_retention ...
# judge pass for `unmatched` rows (Gemma-4-31B-it by default):
EEDI_JUDGE_BASE_URL=http://<host>:<port>/v1 gym eval reverify \
  --config resources_servers/eedi_retention/configs/eedi_retention_judge.yaml \
  --inputs <run>/rollouts_materialized_inputs.jsonl --rollouts <run>/rollouts.jsonl --output <run>/eedi_judge/rollouts_judged.jsonl
```
