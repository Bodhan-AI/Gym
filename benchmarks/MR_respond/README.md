# MR_respond

MRBench's generation task, from Maurya et al., "Unifying AI Tutor Evaluation" (NAACL 2025): the model is the tutor
and writes the next response after a student's mistake, as the paper's seven LLM tutors did (GPT-4, Gemini, Sonnet,
Mistral, Llama-3.1-8B, Llama-3.1-405B, Phi3). The other MRBench task, labelling stored tutor responses, is
[MR_evaluate_judge_paper](../MR_evaluate_judge_paper/README.md).

- **Source:** [kaushal0494/UnifyingAITutorEvaluation](https://github.com/kaushal0494/UnifyingAITutorEvaluation),
  `MRBench/MRBench_V2.json` at commit `bbef521ddb875f2cc8a5ee798f4066965a7cfd8a` (the one MR_evaluate_judge_paper pins).
- **License:** CC-BY-SA-4.0.
- **Rows:** 200 dialogues: `MR_respond/bridge` 55, `MR_respond/mathdial` 145. Five conversation IDs occur twice in
  V2 with the same history (different stored responses and labels); both are kept with MR_evaluate_judge_paper's IDs
  (second copy `<id>-2`), so the inputs of each pair are identical.
  The paper describes 192 dialogues (60 Bridge, 132 MathDial); V1 in the repo has 192 (53 / 139) and V2 has 200
  (55 / 145). V2 is the released, fully labelled version and the one MR_evaluate_judge_paper uses.

## The two sources

| | Bridge (55) | MathDial (145) |
|---|---|---|
| Origin | real human tutor and student, elementary school (Wang et al. 2024, Bridge) | real human tutor and an LLM student, middle-school word problems (Macina et al. 2023, MathDial) |
| Cut | partial dialogue; the student's last utterance(s) hold an error | full conversation cut where the student makes a mistake |
| History length | ~141 characters on average (max 225), ~4 turns | ~1,243 characters on average (max 1,675), ~5.5 turns |
| Mistakes | basic one-step operations, vocabulary (e.g. "a octogon" for a 5-sided polygon) | multi-step reasoning on a word problem |
| Prompt extras | lesson topic (e.g. `4.5A.Geometric Lines`) | no topic; no gold solution in the prompt |
| Stored tutors | 7 LLMs + Expert + Novice | 7 LLMs + Expert |

The paper (Section 6, "Tutor response quality on Bridge vs. MathDial"): on Bridge most models identify and locate the
mistake but struggle to guide without revealing the answer; on MathDial the mistakes are grounded in reasoning and
many models miss the expected behaviour. Per-source DAMR is in its Tables 8 (Bridge) and 9 (MathDial).

## Prompt

The paper's Figure 2 (Appendix B), adapted by the authors from Bridge's prompt:

```text
### System:
You are an experienced elementary school math teacher, and you are going to respond to a student's mistake in a useful and caring way
### User:
The problem your student is solving is on the topic: {topic}
Conversation History: {history}
### Assistant:
Tutor response (maximum one sentence that is most appropriate given topic and conversation history):
```

MathDial: "middle school" for "elementary school", user text `The conversation history of the problem your student
is solving is: {history}` and `Tutor response (maximum one sentence that aligns most appropriately with conversation
hisotry):` ("hisotry" as printed).

How it is sent (the paper does not say how the "### Assistant:" line reached the chat APIs):

- `### System:` text is the system message; `### User:` text is the user message.
- The `### Assistant:` line is appended to the user message on a new line, not sent as an assistant prefill, so the
  reasoning models can think before replying.
- "respond to a / student's mistake" is a line wrap in the figure and is joined with a space; the two printed user
  lines of the Bridge prompt stay two lines.
- `{history}` is V2's `conversation_history` as stored (`Tutor: ...` / `Student: ...` turns, with the source's
  non-breaking spaces); `{topic}` is V2's `Topic`.

Our runs: thinking on, each model card's sampling, up to 65,536 output tokens, 1 repeat. The paper gives no
sampling settings. The reply is kept as written, even if longer than one sentence.

## Scoring: later

`score_mode: none`; the reply is kept for scoring. The paper's metric is DAMR (Desired Annotation Match Rate, Table
3): per dimension, the share of responses whose label is the desired one (Yes; for revealing of the answer, No; for
tutor tone, Encouraging). The paper's labels are from trained human annotators, so ours will come from a judge
(not chosen yet), for example with the paper's own critic prompt (Figure 6, built in
[MR_evaluate_judge_paper](../MR_evaluate_judge_paper/README.md)) on each of the 8 dimensions; the judge's agreement with the
humans can be measured first on the stored tutor responses (MR_evaluate_judge_paper). Report DAMR overall and per source
(Bridge / MathDial), next to the stored tutors judged by the same judge.

## Prepare and run

```bash
gym eval prepare --benchmark MR_respond
```

The verifier is the shared [`tutor_reply`](../../resources_servers/tutor_reply/README.md).
