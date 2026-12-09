# bridge_respond

Bridge response generation, from Wang et al., "Bridging the Novice-Expert Gap via Models of Decision-Making: A Case
Study on Remediating Math Mistakes" (NAACL 2024): write the tutor's next message after a student mistake, with and
without the expert's decisions in the prompt.

- **Source:** [rosewang2008/bridge](https://github.com/rosewang2008/bridge) at commit
  `a5b1d426ce517e0aeb4b7b2a64e842501c98e38f`: `dataset/test.json`, `prompts/task3_generate_response/gpt4_rFalse.txt`
  and the authors' saved random decisions `outputs/responses/random_gpt4.json`
- **License:** MIT
- **Rows:** 520

| Task | Decisions in the prompt | Rows |
|---|---|---|
| `bridge_respond/none` | none | 210 |
| `bridge_respond/expert` | the expert's error, strategy and intention | 210 |
| `bridge_respond/random` | the random decisions the authors drew (shared by all their models) | 100 |

The paper's fourth condition, `self` (the model's own decisions), is two-stage: it needs a model's
[bridge_classify](../bridge_classify/README.md) answers first, so it is not included yet. v1's ablations (error
only, strategy and intention only) are not included either.

Item coverage differs from the authors' saved outputs: they generated `none` and `self` for the first 100 test
items and `random` for another 100 (94 distinct snippets), and their Llama `expert` run used that random subset;
here `none` and `expert` cover all 210 test items and `random` the authors' 100. The paper's human ratings used 40
items per condition, which were not released.

## Prompt

The authors' GPT-4/GPT-3.5 prompt, verbatim, as one user message, ending "tutor (maximum one sentence):". Decisions
are written in as the authors' saved prompts show: the error description from `scripts/constants.py` and a space,
then "In your response, <strategy> to <intention>." with the listed names lowercased; an annotator's free-text label
is pasted in as written, as in the authors' Llama prompts (23 expert rows read oddly, e.g. "In your response, Said
goodbye to the student to The student asked to go.", and two contain a line break from the label "End session\n").
The final paper's Figures 6-7 show a different template, "{e} {z_what} in order to {z_why}."; the saved prompts are
followed. The conversation is one message per line as `<user>: <text>`.

The 100 `random` prompts are identical, character for character, to the `model_prompt` the authors saved for GPT-4
and GPT-3.5. For `expert`, the decision sentence matches the one in the authors' saved Llama-2 prompts.

## Scoring: later, by a judge

The paper scores replies by human pairwise comparison with the original tutor's reply (`c_r`): teachers rate which
reply is more useful, more caring, more human-like, and which they would rather send, on a -2..2 scale (Table 1).
GPT-4 overall: 0.51 (none), 0.83 (expert), 0.26 (random), 0.84 (self); the expert-written reply scores 1.02.
The paper used greedy decoding; it states no token limit. Our runs (`edullm-evals/startjob.sh`): thinking on, each model card's sampling (temperature 1.0, top_p 0.95), up to 65,536 output tokens, 1 repeat.

This benchmark generates and keeps the reply (`score_mode: none`); each row carries `original_reply` (the tutor's
real reply) and `expert_reply` (the expert's rewrite, from `c_revision`: in the authors' saved random-condition file
`c_r_` holds GPT-4's reply, not the expert's) for a pairwise judge run later with `gym eval reverify`.

## Prepare and run

```bash
gym eval prepare --benchmark bridge_respond
gym eval run --benchmark bridge_respond --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served model> --model-api-key dummy \
    --output results/bridge_respond/rollouts.jsonl
```

The verifier is the shared [`tutor_reply`](../../resources_servers/tutor_reply/README.md).
