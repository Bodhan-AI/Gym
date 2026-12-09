# TutorBench

TutorBench, from Srinivasa et al. (Scale AI), "TutorBench: A Benchmark To Assess Tutoring Capabilities Of Large
Language Models" (arXiv 2510.02663): write one tutor response in three use cases, judged against expert-written,
sample-specific rubrics.

- **Source:** Hugging Face [`ScaleAI/TutorBench`](https://huggingface.co/datasets/ScaleAI/TutorBench) at revision
  `c70d2311cdca7129cab9376ba22eaa97c3cff3d7` (one `train` split)
- **License:** not stated on the dataset (the official 30-sample preview, `tutorbench/tutorbench`, is CC-BY-NC-4.0)
- **Rows:** 1,473 (the paper says 1,490); 811 carry an image (the paper says 828). Text-only models use
  [tutorbench_text](../tutorbench_text/README.md), the 662 samples without an image.

| Task | Use case | Rows |
|---|---|---|
| `tutorbench/use_case_1/{text,image}` | adaptive explanation: answer the student's follow-up to an explanation | 329 / 144 |
| `tutorbench/use_case_2/{text,image}` | assessment and feedback on a student's solution | 167 / 340 |
| `tutorbench/use_case_3/{text,image}` | active learning support: a hint for a student who is stuck | 166 / 327 |

## Conversation

No code was released; the conversation follows the paper (Section 2 and Appendix A.6), with A.6's system prompts
verbatim from the paper's LaTeX source (`sections/appendix.tex`, plain ASCII apostrophes; the PDF typesets them as
curly quotes):

- Use case 1: system; user: the question (with its image, if any); assistant: the initial explanation; user: the
  student's follow-up.
- Use cases 2 and 3 with an image: system; user: the question and the image of the student's work.
- Use cases 2 and 3 without an image: system; user: the question; assistant: the student's solution. The paper says
  this for use case 2 ("the initial solution appears in the conversation history as a model response"); use case 3
  is laid out the same way, which the paper does not state.

Choices where the paper is silent: the image comes before the question text in its message; the 6 samples of the
multimodal batches that have no image (their student work is text) are laid out as text samples with the text
system prompt. All 1,473 conversations were checked against the source parquet. A text sample of use cases 2 and
3 ends on that assistant turn, so the model writes a fresh assistant turn after it (Gym does not ask vLLM to
continue the last message).

Decoding settings are not given in the paper, but its Table 1 scores thinking and non-thinking variants (and o3
effort levels) as separate entries, so thinking changes the number. Our runs (`edullm-evals/startjob.sh`): thinking on, each model card's sampling (temperature 1.0, top_p 0.95), up to 65,536 output tokens, 1 repeat.

## Scoring: later, by a judge

The paper grades each response with a judge (Claude Sonnet 4), criterion by criterion, pass or fail. Criteria are
weighted 5 (critical), 1 (not critical) or -5 (critical negative); the sample score (Eq. 1) is the weighted sum of
criteria met over the sum of the positive weights, averaged over samples. The negative weight applies when the
undesired behaviour occurs: the paper's Figure 1 words such a criterion as the behaviour ("The response reveals the
final answer"), but in the data 486 of the 515 are prohibitions ("The response must not ..."), so the judge must count
a broken prohibition as the -5 case. Eq. 1 can fall below 0 while the paper says scores are normalized to [0, 1];
whether to clip is not stated. Reported overall:
Gemini 2.5 Pro 55.65%, GPT-5 55.33%, o3 Pro 54.62%; gpt-oss-120b 56.01% on text only. The judge prompt is not
published.

This benchmark generates and keeps the response (`score_mode: none`); each row carries its `rubric` (15,043 criteria
in the data, less the 81 marked "deleted").

## Prepare and run

```bash
gym eval prepare --benchmark tutorbench          # downloads about 1.1 GB; the prepared file is about 1.5 GB
gym eval run --benchmark tutorbench --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served model> --model-api-key dummy \
    --output results/tutorbench/rollouts.jsonl
```

The verifier is the shared [`tutor_reply`](../../resources_servers/tutor_reply/README.md).
