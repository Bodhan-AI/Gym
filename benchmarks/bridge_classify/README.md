# bridge_classify

Bridge decision classification, from Wang et al., "Bridging the Novice-Expert Gap via Models of Decision-Making: A
Case Study on Remediating Math Mistakes" (NAACL 2024): given a 4-message tutoring snippet that ends in a student
mistake, predict the expert's decisions: the student's error type, the remediation strategy and its intention.

- **Source:** [rosewang2008/bridge](https://github.com/rosewang2008/bridge) at commit
  `a5b1d426ce517e0aeb4b7b2a64e842501c98e38f`: `dataset/test.json` and the prompts in `prompts/`
- **License:** MIT
- **Rows:** 420 = 210 test snippets x 2 prompts (error; strategy and intention)

## Setup: Tasks A and B of the paper's first version

The final paper (arXiv v2/v3) reports no classification accuracy; it reports only the entropy of the models'
own decision paths (Figure 2), which this benchmark does not compute. Its first version (arXiv 2310.10648v1,
"Step-by-Step Remediation of Students' Mathematical Mistakes") ran these as Task A (error) and Task B (strategy and
intention), zero-shot on the 210 test rows, and this benchmark follows it:

- Prompts: `prompts/task1_infer_error/gpt4.txt` and `prompts/task2_strategy/gpt4.txt`, verbatim, as one user
  message (the GPT-4 copy of the strategy prompt has the typo "own own"; it is kept).
- The snippet is written one message per line as `<user>: <text>`, as in the authors' saved prompts.
- The model answers with JSON, `[{"answer": #, "reason": ...}]` or `[{"strategy": #, "intention": #, ...}]`; the
  first number given for each key is read as an option number (`json_options`). Some of the authors' GPT-4
  answers list two choices, and v1's numbers match taking the first.
- Option order follows the prompts: in the error prompt 5 is "other" and 6 is "diagnose" (the repo's
  `constants.py` lists them the other way round).

Reading the authors' saved predictions this way gives GPT-4 37.1 / 30.5 / 8.1 % and GPT-3.5 19.5 / 13.3 / 14.8 %
(error / strategy / intention). v1 reports 37 / 31 / 9 and 20 / 14 / 15 (error in its Table 1, strategy and
intention in Table 2): four of the six cells match, and GPT-3.5 strategy and GPT-4 intention are one point lower
here, for a reason not found (reading the last answer instead, or dropping unreadable answers, does not close it).
Reading the first answer also matches the decisions the authors saved for their "self" condition on 100 of 100
rows per field and model. An option given as a name (`"answer": "guess"`) is not read.

Run settings. Our runs (`edullm-evals/startjob.sh`): thinking on, each model card's sampling (temperature 1.0, top_p 0.95), up to 65,536 output tokens, 1 repeat. v1 used greedy decoding without thinking.

## Metrics to compare

Per group (`bridge_classify/error`, `/strategy`, `/intention`): `accuracy`, exact match with the expert's label
over all 210 rows, as v1 reports it. When the annotator wrote free text instead of picking an option (test: 20
errors, 10 strategies, 10 intentions), the gold is `free_text` and no prediction matches it, which is how v1's
numbers come out. `macro_f1` is also reported but includes `free_text` as a class with F1 0. `mean/reward` pools error rows with
strategy-and-intention rows (0, 0.5 or 1) and is not a paper metric.

v1 (Table 2) also reports Cohen's kappa per annotator, which needs annotator identities the dataset does not hold.
The test split repeats 23 snippets (46 rows with identical prompts), and 22 of those pairs carry different expert
labels. Expert agreement is low: on contexts two experts labelled, they agree on 30% (error) and 22% (strategy,
intention); about half of the test snippets also appear in train or validation with the other expert's labels.

## Prepare and run

```bash
gym eval prepare --benchmark bridge_classify
gym eval run --benchmark bridge_classify --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served model> --model-api-key dummy \
    --output results/bridge_classify/rollouts.jsonl
```

Scoring, the grading path, failure handling and the time contract are those of the shared
[`tutor_label_match`](../../resources_servers/tutor_label_match/README.md) verifier.
