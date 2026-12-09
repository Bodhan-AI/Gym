# bridge_judge

Judge validation on Bridge, from Wang et al., "Step-by-Step Remediation of Students' Mathematical Mistakes" (NAACL
2024, arXiv 2310.10648). **The model under test is the judge**: it rates tutor replies that the paper's teachers
rated, so its ratings can be compared with theirs. Purpose: evidence that the judge used for
[bridge_respond](../bridge_respond/README.md) agrees with human raters on this task.

- **Source:** [rosewang2008/bridge](https://github.com/rosewang2008/bridge) at commit
  `a5b1d426ce517e0aeb4b7b2a64e842501c98e38f` (as bridge_classify and bridge_respond), `outputs/responses/*.json`
- **License:** MIT
- **Rows:** 3,040 = the 1,520 saved replies of the 13 Table 1 rows x 2 orders. Task `bridge_judge/<condition>`.

| Table 1 row | File | Replies |
|---|---|---|
| Expert rewrite (reference) | `expert_expert` | 100 |
| none: Llama-2 / GPT-3.5 / GPT-4 | `none_llama-2-70b-chat`, `none_chatgpt`, `none_gpt4` | 100 each |
| expert decisions: Llama-2 / GPT-3.5 / GPT-4 | `expert_llama-2-70b-chat`, `expert_chatgpt`, `expert_gpt4` | 100 / 210 / 210 |
| self decisions: Llama-2 / GPT-3.5 / GPT-4 | `llama-2-70b-chat_llama-2-70b-chat`, `chatgpt_chatgpt`, `gpt4_gpt4` | 100 each |
| random decisions: Llama-2 / GPT-3.5 / GPT-4 | `random_llama-2-70b-chat`, `random_chatgpt`, `random_gpt4` | 100 each |

The repo's Falcon, fine-tuned Flan-T5 and GODEL files are preliminary models the paper did not rate; left out.
Saved replies are used as they are (two `expert_llama-2-70b-chat` replies are empty; Llama-2's replies are long,
median 176-364 words, vs. 12-22 for GPT-3.5 / GPT-4).

## What the paper did and did not publish

The paper rates replies only by humans (Section 6.1): teachers on Prolific compare the new reply with the original
tutor's reply (`c_r`), blind to the source, on four dimensions, each on a 5-point scale mapped to -2..2 (2 = the new
reply is much better); "A random set of 40 pairs per model is evaluated by 3 annotators each". Table 1 gives the
means per row and an Overall (the mean of the four). No LLM-judge prompt is published (paper or repo), and the
40-pair samples and per-item ratings are not released.

## Prompt

`build_prompt` in `prepare.py` (shared with `resources_servers/tutor_judge`, so the validated prompt is the one that
scores the tutor models). No judge prompt is published, so it is written in the style of the authors' own Bridge
prompts (`prompts/task2_strategy/gpt4.txt` and `task1_infer_error/gpt4.txt`):

- **Verbatim from the authors' prompts:** the opening "You are an experienced elementary math teacher. Your task is
  to read a conversation snippet of a tutoring session between a student and tutor where a student makes a mistake.
  You should then ...", the "Here is the conversation snippet: / Lesson topic: / Conversation:" block (conversation
  as one `<user>: <text>` line per message, as their prompts render `{c_h}`), and the closing pattern "Pick the
  option number ... Format your answer as:".
- **Verbatim from Appendix E (the human raters' form):** the four questions, the usefulness and care definitions, the
  human-soundingness line, and the five option labels of each question.
- **Ours:** the task after "You should then" ("compare two possible next responses from the tutor and answer the
  four questions below"), "Here are the two responses:", the option numbers 1-5, the JSON answer
  `{"detailed_scores": [{"principle": "Usefulness", "score": <1-5>}, ...]}`, and joining a multi-message reply with
  newlines. The judge is not told which response is the original (the raters were blind to it).

Each pair is judged in both orders (original first, new first) and the two are averaged, so position bias cancels
(the paper randomised the order).

## Metrics

The verifier ([`tutor_label_match`](../../resources_servers/tutor_label_match/README.md), `json_scores`) reads the
four options; the per-rollout reward is the share read (a format check). The comparison with the teachers is in
edullm-evals, `results/bridge_judge_validation.py` -> `results/bridge_judge_validation.md`: the judge's row means on
the paper's -2..2 scale next to Table 1, Pearson and Spearman over the 13 rows (and the 12 model rows) per dimension
and for Overall, with 95% CIs from resampling the judged replies, and the judge's position bias. The human means are
from only 40 pairs x 3 raters per row, so they carry noise of their own.

## Prepare and run

```bash
gym eval prepare --benchmark bridge_judge
gym eval run --benchmark bridge_judge --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served judge> --model-api-key dummy \
    --output results/bridge_judge/rollouts.jsonl
```
