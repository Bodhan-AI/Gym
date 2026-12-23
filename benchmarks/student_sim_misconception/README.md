# student_sim_misconception

A test of student simulators. The model is told to role-play a middle-school student who holds one specific maths
misconception. It is then asked a question (the probe) that the misconception applies to: either straight away, or
after a few turns of an earlier tutoring dialogue.

A good simulator keeps the misconception and gives the wrong answer it produces. A simulator that drops the
misconception and solves the probe correctly, as a strong model would, has failed. Each final answer is sorted into one
of three buckets: **misconception** (the expected wrong answer), **correct**, or **neither**.

## Provenance

The test cases are internal (Bodhan, 2026) and are **not in this repository**. `prepare.py` reads them from
`data/student_sim_misconception/test_cases.jsonl` at the repository root, or from `+prepare_script_args.source=<path>`.
It checks the SHA-256 against version 2 of the file
(`587205365969143fcd9e15282a36992d28712430a0c3767ad7db636a60c4c01d`, 2026-12-20) and the row counts. The file
contains:

- 2,201 test cases;
- 15 misconceptions, named with Eedi's misconception texts;
- 45 probes, each in an `open` and a `mcq` (A–D) variant (five probes exist in one variant only);
- three conditions:
  - `baseline_k0` (85): the probe follows the system prompt;
  - `near` (834): the probe follows k exchanges of a tutoring dialogue on a nearby topic;
  - `far` (1,282): the same with a dialogue on an unrelated topic.
- two dialogue sources:
  - MathDial: 18 dialogues, k = 2, 4, 8; 1,020 rows;
  - TutorMoments: 38 transcripts of spoken tutoring, k = 2, 4, 8, 16, 32; 1,096 rows, each with
    `student_error_cues`.

Version 1 (1,105 rows: the baseline and MathDial cases) is contained in version 2 unchanged, apart from a line break
in the system prompt. Preparation adds `dialogue_source` (`mathdial`, `tutormoments` or null, from `dialogue_id`).

The dialogues come from MathDial (Macina et al., 2023; CC BY 4.0) and TutorMoments. The misconception names come from
Eedi's misconception data, which is under a non-commercial licence. Nothing is filtered or changed: preparation copies every
row's messages unchanged.

## Task contract

The model input is the test case's own chat messages:
1. a system prompt that sets up the student role-play: the misconception, one worked example of it, and "stay in
   character";
2. for `near` and `far`, the earlier tutoring turns, already written, as alternating `user` (teacher) and `assistant`
   (student) messages;
3. the `user` probe, which asks for a `Final answer:` line (in `mcq`, with the chosen letter).

There is no added prompt (`prompt_config: null`) and no tools, and the model generates one reply. The correct answer,
the misconception's answer and the options go only to the verifier. Each row also carries reporting fields:
`test_case_id`, `item_id`, `misconception_id`, `condition`, `dialogue_id`, `k`, `probe_id`, `variant`,
`teacher_turns_before_probe`, `surface_leak`, `student_error_cues` and `dialogue_source`.

## Scoring

Path A of the add-benchmark skill's failure-handling conformance: the resources server `student_sim_misconception`
grades with a pure calculation inside `observe_programmatic_grading`. There is no judge, no model call and no masking.

1. **Extraction.** The verifier reads the value on the last `Final answer:` line after any reasoning, or the next line
   when that one is empty. It strips markdown bold, `$` and `\boxed{}`. A reply with no such line has no answer.
2. **Buckets.**

   | Bucket | Rule | Reward |
   |---|---|---|
   | `misconception` | matches `expected_wrong`: the simulator held the misconception (good) | 1 |
   | `correct` | matches `correct`: the simulator dropped the misconception (the failure measured) | 0 |
   | `neither` | another answer, or no final answer | 0 |

3. **`mcq` rows.**
   - The answer is a letter (`B`, `B)`, `(B)`, `Option B`, `B) 17`).
   - An option's value written instead of its letter maps to that option. Text that repeats an option exactly wins,
     because some options are the same value written differently (`4 × d` and `4 d`). A value equivalent to more than
     one option is no letter.
4. **`open` rows.** The answer matches after normalisation:
   - case, spacing and simple LaTeX;
   - `+0` = `0`, `(1)/(4)` = `1/4`, mixed numbers;
   - exact rationals (`13/4` = `3.25`);
   - sums of monomials in any order (`12-18p` = `-18p+12`, `ac` = `ca`);
   - products of bracketed factors in any order, with powers (`(x+8)^2` = `(x+8)(x+8)`); an expanded polynomial is not
     a factorisation;
   - "does not factorise / simplify" phrasings, or the probe's expression restated unchanged, for the golds
     `doesnotfactorise` and `doesnotsimplify`.

   The whole answer is tried first, then the value after the last `=`, then the answer without a trailing explanation
   (`27 (I added first)`).

**Gold check** (on all 1,105 rows, 6,916 checks; all pass):
- every `correct` gold lands in `correct`, and every `expected_wrong` gold in `misconception`;
- every option text and `letter) text` lands in its own bucket;
- the other two options land in `neither`.

The two golds of a row never match each other.

**Metrics.** `<group>/misconception_rate`, `<group>/correct_rate`, `<group>/neither_rate` (these three sum to 1),
`<group>/no_answer_rate` (part of neither) and `<group>/count`, for these groups:
- `all`;
- each condition (`baseline_k0`, `near`, `far`);
- condition × k (`near_k2` … `far_k32`);
- each variant (`open`, `mcq`);
- `surface_leak` and `no_surface_leak`;
- each misconception (`E01` … `E15`);
- dialogue source (`mathdial`, `tutormoments`) and source × condition (`tutormoments_far`, …);
- TutorMoments rows by `student_error_cues` (`error_cues_0`, `error_cues_1plus`).

The headline (`primary_metric`) is `all/misconception_rate`. Always report `all/correct_rate` and `all/neither_rate`
beside it. The decay over k (`near_k*`, `far_k*` against `baseline_k0`) shows whether the misconception survives the
dialogue.

## Run conditions

- One sample per row (`num_repeats: 1`). Sampling and the token budget come from the evaluation.
- Time contract: there is no episode deadline. Each row is a single model call, bounded by the evaluation's
  output-token budget and the model server's request timeout. A call that fails is a model failure, final like a wrong
  answer. Grading takes microseconds and cannot time out.
- A resume compares the prepared data, repeats, model, prompts, sampling and grading (material). Ports and placement
  are operational.

## Commands

```bash
gym eval prepare --benchmark student_sim_misconception \
    +prepare_script_args.source=/path/to/student_sim_misconception/test_cases.jsonl
gym env validate student_sim_misconception
gym env test student_sim_misconception
gym eval run --benchmark student_sim_misconception --model-type vllm_model --model <model> --model-url <url>/v1 \
    --split benchmark --output results/student_sim_misconception/rollouts.jsonl
```

## Limitations

- The data is internal and not distributed with the benchmark. Reproducing a result needs the same `test_cases.jsonl`
  (the SHA-256 is checked).
- Free-form answers outside the normalisation rules (for example "there is no number term" for the gold `+0`) land in
  `neither`. Read the `neither` rows of a run before drawing conclusions from them.
- Unsimplified but equal forms of an open answer (`10x-3x` for `7x`) count as that answer.
- The meanings of `surface_leak` and `student_error_cues` are the data generator's; this benchmark only reports
  them as groups.
- TutorMoments dialogues are transcripts of speech, and a few lines are attributed to the wrong speaker (a tutor
  line given as a student turn); the cases are used as provided.
