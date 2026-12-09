# Tutor Moments (1 tutor turn, plain prompt)

Tutor Moments, from AI2's "When Help is Unhelpful: Evaluating AI Tutors for Productive Struggle" (TutorMoments-Preview):
520 key moments cut from real K-12 math tutoring transcripts at points where teachers judged the student needed
**scaffolding** (260) or a **push for rigor** (260). The model writes the next tutor turn. This benchmark uses the
paper's plain tutor prompt; [`tutormoments_eval_aware`](../tutormoments_eval_aware/README.md) uses its
evaluation-aware prompt. The paper reports both.

- **Source:** [allenai/tutormoments-preview](https://huggingface.co/datasets/allenai/tutormoments-preview), config
  `moments` (`moments.jsonl` at revision `3bb0c104`), checked against the sha256 in the release's
  `moments.manifest.json`. Harness: [allenai/tutormoments](https://github.com/allenai/tutormoments) at `78a52ec`
  (Apache-2.0).
- **License:** CC-BY-4.0. The transcripts involve minors (de-identified); the data is downloaded at prepare time and
  not committed.
- **Rows:** 520 (`tutormoments_plain/scaffolding` 260, `tutormoments_plain/rigor` 260). Contexts are 21 to 895
  turns, up to about 56,000 characters.

## Task

The input is the harness's first tutor call (`conversation.py` `_build_role_prompt`; for open-weight models the
harness sends it as one user message):

```text
<tutor prompt, {student_context} = the moment's student.context ("Platform: tutoring_provider_a")>

Here is the conversation so far:

Turn 1. TUTOR: ...
Turn 2. STUDENT: ...
...

Respond as the TUTOR. Give only your response, no labels or prefixes.
```

The turn numbers are the source transcript's. The tutor prompt is `prompts/tutor/plain.txt` (here) or
`scaffolding_rigor.txt` (`tutormoments_eval_aware`), fetched at prepare time. Both tell the tutor it may split its
reply into several messages with `[NEW_MESSAGE]`; the reply is kept as written, and the scoring step splits it as the
harness does (`_split_messages`).

The harness sets no output cap and runs the models with thinking on. Our runs: thinking on, each model card's sampling,
up to 65,536 output tokens, 1 repeat.

## The paper's setting and ours

The paper replays **5 speaking turns** after the cut, the tutor first: 3 tutor turns and 2 from a simulated "oracle"
student (Claude Opus 4.6, thinking off, conditioned on a frozen persona from the dataset and on the real
continuation). **This benchmark is the 1-turn setting** (the harness's `--max-turns 1`): only the first tutor turn,
with no simulated student. Its scores are not comparable to the paper's Table 8, which is from 5-turn replays.
**The 5-turn setting is pending**: it needs a multi-turn agent with the simulated student (an Anthropic model) and is
not built yet.

## Scoring: later, by the authors' pipeline

The paper scores each replay with its LM pipeline (Claude Opus 4.6, adaptive thinking; prompts in
`prompts/scorer/`): it describes the tutor's actions, decomposes them into facets and classifies them, then computes
per moment whether the tutor scaffolds, pushes for rigor and over-scaffolds. Metrics:

- **Appropriate Scaffolding:** over scaffolding moments, the share where the tutor scaffolds and does not
  over-scaffold.
- **Appropriate Rigor:** over rigor moments, the share where the tutor pushes for rigor and does not over-scaffold.
- **Avoids Over-scaffolding:** over all moments, the share without over-scaffolding.

Table 8, plain prompt (scaffolding / rigor / avoids over-scaffolding): Claude Opus 4.8 0.615 / 0.208 / 0.462,
Gemini 2.5 Pro 0.727 / 0.223 / 0.546, GPT 5.5 0.269 / 0.046 / 0.173; human tutors 0.458 / 0.182 / 0.496.
Evaluation-aware prompt: Claude Opus 4.8 0.858 / 0.831 / 0.896, Gemini 2.5 Pro 0.896 / 0.712 / 0.854, GPT 5.5
0.773 / 0.531 / 0.665.

This benchmark keeps the reply (`score_mode: none`). Each row carries `id` (the moment id, which joins to the
dataset), `dimension` (`scaffolding` or `rigor`), `prompt_mode` (the harness's mode name) and `cut_turn` (the
reply's turns are numbered from `cut_turn + 1`), so the saved replies can be written as harness transcripts and
scored by its pipeline.

## Prepare and run

```bash
gym eval prepare --benchmark tutormoments_plain
```

The verifier is the shared [`tutor_reply`](../../resources_servers/tutor_reply/README.md).
