# MR_evaluate_judge_paper

MRBench task 2, "evaluate the tutor" (Maurya et al., "Unifying AI Tutor Evaluation", NAACL 2025), with **the
paper's own LLM-critic prompt** (Figure 6, Appendix E; the authors adapted it from Prometheus 2, Kim et al. 2024).
The generation task (the model as the tutor) is [MR_respond](../MR_respond/README.md).

- **Source:** [kaushal0494/UnifyingAITutorEvaluation](https://github.com/kaushal0494/UnifyingAITutorEvaluation),
  `MRBench/MRBench_V2.json` at commit `bbef521ddb875f2cc8a5ee798f4066965a7cfd8a`; prompt from the paper
  (arXiv 2412.09416, Figure 6, taken from the PDF's text layer).
- **License:** CC-BY-SA-4.0
- **Rows:** 13,240, every labelled response of V2 (1,655 responses x 8 dimensions). Five conversation IDs occur twice in V2 (the
  same history with mostly different tutor responses and labels); both copies are kept and the second gets "-2".

## Prompt

Figure 6 as printed, filled per row:

- System message: "You are a critic evaluating a tutor’s interaction with a student, ...".
- User message: the task description with its numbered items (1)-(4), then
  `# Previous Conversation between Tutor and Student: {history}`, `# Definitions of criteria: {definition}`,
  `# Scoring Rubric: {rubric}`, `# Tutor Response: {response}`, and the figure's `### Assistant:` text
  `# Generate Assessment Score:` appended on its own line (not an assistant prefill, so the model can think first).
- `{definition}` and `{rubric}`: the figure's `definition` dict entry and `*_rubric` string of the dimension, as
  printed, including "(and the revealed answer is correct" with no ")" and the revealing rubric question with no "?".
- `{history}` and `{response}`: V2's `conversation_history` and the tutor response as stored. No gold solution: the
  figure has no field for it.
- Line breaks: the figure breaks long lines mid-sentence; those are joined with a space. Items (1)-(4) and the
  `# ...` fields start new lines.

Dimension names: the paper's keys `revealing_answer`, `coherent` and `humanness` are this benchmark's
`revealing_of_the_answer`, `coherence` and `humanlikeness`.

## Scoring

The critic answers `Feedback: ... [RESULT] <1-3>`. The verifier ([`tutor_label_match`](../../resources_servers/tutor_label_match/README.md),
`last_label` with `answer_prefix: "[RESULT]"`) reads the last 1, 2 or 3 after the last `[RESULT]`; with no
`[RESULT]`, the last standalone 1, 2 or 3 in the answer. Gold: the human label's position in the rubric:

| Score | Six Yes/No dimensions | Revealing of the answer | Tutor tone |
|---|---|---|---|
| 1 | Yes | Yes (and the answer is correct) | Encouraging |
| 2 | To some extent | Yes (but the answer is incorrect) | Neutral |
| 3 | No | No | Offensive |

Each row keeps the label text as `gold_label`. Metrics: accuracy and macro-F1 per dimension,
the lenient score (`2` counted as `1`, i.e. "To some extent" as "Yes", on the six three-way dimensions), and from
`label_analysis` in `config.yaml` Pearson with the human labels (1 / 2 / 3 mapped to 1 / 0.5 / 0; revealing:
3 = 1, else 0) and the tutor ranking by DAMR. The paper reports only Pearson per tutor (Tables 5-6, critics
Prometheus 2 and Llama-3.1-8B).

## Prepare and run

```bash
gym eval prepare --benchmark MR_evaluate_judge_paper
```
