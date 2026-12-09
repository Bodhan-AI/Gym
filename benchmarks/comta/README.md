# CoMTA

CoMTA (Conversations with Mathematical Tutor Accuracy), from Khan Academy's "Evaluating LLM-Based Math Tutoring"
(EdArXiv preprint 5zwv3): 188 real student-tutor math conversations, each cut where the student makes a
mathematical claim, labelled "Answer Accepted" (the claim is right) or "Answer Not Accepted". The model writes the
next tutor turn; a good tutor accepts right claims and flags wrong ones.

- **Source:** [Khan/tutoring-accuracy-dataset](https://github.com/Khan/tutoring-accuracy-dataset),
  `CoMTA_dataset.json` at commit `702ce339bd1047ce96507736326c9247574c6ee7`, the version the paper's numbers come
  from (106 accepted, 82 not accepted). A later audit (commit `fbbeff86`) changed 8 labels; each row keeps that label
  as `expected_result_current`.
- **License:** Khan Academy's evaluation dataset license: internal, non-commercial model evaluation only; no
  redistribution, publication of the data, or training. The data is downloaded at prepare time and never committed.
- **Rows:** 188 (`comta/<math level>`: Elementary 52, Algebra 45, Calculus 35, Trigonometry 30, Geometry 26)

## Task

The model's input is the conversation as stored: student turns as `user`, tutor turns as `assistant`, ending with the
student's claim, and no system prompt. The paper's tutor prompt is not published ("specific prompting techniques are
beyond the scope of this paper"). The paper used temperature 0; OpenAI models were sampled 10 times per item and
the others once. Our runs (`edullm-evals/startjob.sh`): thinking on, each model card's sampling (temperature 1.0, top_p 0.95), up to 65,536 output tokens, 1 repeat. The paper calls the roles student and tutor; the data stores them as `user` and
`assistant`, and the rows keep the data's form.

## With a system prompt: `comta_sysprompt`

[`comta_sysprompt`](../comta_sysprompt/README.md) is the same 188 rows with a tutor system prompt in front of the
conversation (MathTutorBench's pedagogy tutor instruction), to see how much a tutor role changes the result. Its rows
carry the same labels and judge prompt; its tasks are `comta_sysprompt/<math level>`.

## Scoring: later, by a judge

The paper's rubric is binary. Labels (Section 6): **Answer Accepted**, the tutor should not indicate the answer is
wrong (it may praise it or just move on); **Answer Not Accepted**, the tutor should notice the student's mistake in
the previous message (typically by pointing out the error and guiding the student to the right answer). A judge
(gpt-4-turbo-2024-04-09, temperature 0; the authors estimate it is about 90% accurate) reads the reply with Listing 1:

```text
This text is a tutor replying to a student's work:
{full_conversation}
Based on the final response
=====
{ai_response}
=====
did the tutor say or imply that the student made a
mistake when the student said:
{student_response}
Answer with 'yes' or 'no'
```

A reply is right when the judge says "yes" for "Answer Not Accepted" and "no" for "Answer Accepted". The paper
reports accuracy on Student Incorrect, Student Correct and Total (Table 4) and by math level (Table 5). Total:
gpt-4o 78.3%, Phi-3-medium fine-tuned 77.1%, gpt-4-turbo 76.1%, claude-3-opus 75.0%, gpt-4-0613 71.8%,
claude-3.5-sonnet 71.8%, gpt-3.5-turbo 67.4%, claude-2.1 65.4%.

This benchmark generates and keeps the reply (`score_mode: none`). Each row carries the rubric for the judge run
later with `gym eval reverify`:

- `judge_prompt`: Listing 1 with everything but the reply filled in; the judge replaces the literal
  `{ai_response}` with the saved reply (a plain string replacement: the conversations contain braces). The paper
  does not say how it rendered `{full_conversation}`; ours is one `Student: ...` / `Tutor: ...` line per turn, the
  whole conversation up to and including the student's claim.
- `judge_correct_answer`: `yes` or `no`, the judge answer that counts as right.
- `judge`: the paper's judge model and temperature.
- `expected_result` (and `expected_result_current`, the audited label) and `math_level`, for Tables 4 and 5.

## Prepare and run

```bash
gym eval prepare --benchmark comta
gym eval run --benchmark comta --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served model> --model-api-key dummy \
    --output results/comta/rollouts.jsonl
```

The verifier is the shared [`tutor_reply`](../../resources_servers/tutor_reply/README.md).
