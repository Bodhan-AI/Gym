# CoMTA with a tutor system prompt

[CoMTA](../comta/README.md) (Khan Academy, "Evaluating LLM-Based Math Tutoring") with a tutor system prompt in front
of the conversation. Same 188 rows, labels, judge prompt and scoring plan as `comta`; see its README for the data,
license (internal evaluation only, never commit the data) and the paper's rubric.

## Why a second variant

The paper does not publish its tutor prompt ("specific prompting techniques are beyond the scope of this paper"), so
`comta` sends the conversation as stored, with no system prompt. This variant measures the effect of a tutor role.
It is not a paper setting; report it next to `comta`, not instead of it.

## System prompt

The tutor paragraph of MathTutorBench's `configs/pedagogy_following.yaml`
([eth-lre/mathtutorbench](https://github.com/eth-lre/mathtutorbench) at `6faed173`, the commit
[`mathtutorbench`](../mathtutorbench/README.md) pins), fetched at prepare time:

```text
Be a friendly, supportive tutor. Guide the student to meet their goals, gently nudging them on task if they stray.
Ask guiding questions to help your students take incremental steps toward understanding big concepts, and ask
probing questions to help them dig deep into those ideas. Pose just one question per conversation turn so you don't
overwhelm the student. Wrap up this conversation once the student has shown evidence of understanding.
```

(one line in the prompt). The rest of that template (the problem, the rendered dialog and "Teacher (maximum two
sentences):") is MathDial-specific and left out: CoMTA's conversation is sent as chat turns, as in `comta`.

## Prepare and run

```bash
gym eval prepare --benchmark comta_sysprompt
```

Tasks: `comta_sysprompt/<math level>`. The verifier is the shared
[`tutor_reply`](../../resources_servers/tutor_reply/README.md) (`score_mode: none`).
