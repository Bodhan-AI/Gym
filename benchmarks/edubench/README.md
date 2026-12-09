# EduBench

EduBench, from Xu et al., "EduBench: A Comprehensive Benchmarking Dataset for Evaluating Large Language Models in
Diverse Educational Scenarios" (arXiv 2505.16160): education requests in 9 scenarios, in English and Chinese.

- **Source:** [ybai-nlp/EduBench](https://github.com/ybai-nlp/EduBench) at commit
  `f19004a5c68c27cd9d354401654345072fb712c6`, `data/all_data/sampled_data/{en,zh}_data_sampled.jsonl`
- **License:** MIT
- **Rows:** 198 = 99 English + 99 Chinese, 11 per scenario (`edubench/<language>/<scenario>`)

Scenarios (the data's `question_type_EN`): `Q&A`, `error_correct`, `helper` (idea provision), `judge` (automatic
grading), `mood` (emotional support), `question_gen`, `material` (teaching material generation), `student_profile`
and `design` (the two personalization scenarios).

## Task

The model's input is the item's question as one user message, with no system prompt. That text, with its scenario
instructions and "in JSON format" request, is what the scored models were given. It is taken from the authors'
released scores (`model_eval_score/model_sampled_eval_scores.csv`, by language and `question_id`), which equal the
sampled files' `question` for 197 of the 198 items. For zh item 58 the sampled file repeats item 60's question (a
语文 anxiety dialogue), while the scores hold a different one (a sociology master's student); the scored question is
used, and the row is marked `question_differs_from_sampled_file`. The paper's Appendix G and the
repo's `code/evaluation/evaluation.py` show other prompt templates; this benchmark uses the data as scored. The paper
does not state the evaluated models' decoding settings. Our runs (`edullm-evals/startjob.sh`): thinking on, each model card's sampling (temperature 1.0, top_p 0.95), up to 65,536 output tokens, 1 repeat.

## Scoring: later, by a judge

The paper scores each answer with a judge (DeepSeek-V3 for the headline table; also DeepSeek-R1, GPT-4o and
QwQ-Plus) on the item's 3-8 criteria (`evaluation_metrics`, 12 criteria in all), each from 1 to 10, in one call per
item (Appendix F prompt). The scenario score is the mean over items and criteria; the overall score is the mean of
the 9 scenarios. Reported averages (DeepSeek-V3 judge): DeepSeek-R1 9.14, DeepSeek-V3 8.86, Qwen-Max 8.83.

Three things to settle when the judge is added: the criteria names in `evaluation_metrics` are in Chinese for the
English items too (e.g. `1.1 指令遵循与任务完成`), while the paper's judge prompts are language-specific, so English
names are needed (Appendix H gives them with their descriptions and anchors; [edubench_judge](../edubench_judge/README.md) builds the judge prompt from it); the paper's Table 3 columns "PLS" and "PCC" match the released scores
for `design` and `student_profile` respectively, the reverse of what the prompts suggest; and the Chinese judge
prompt is not published. The released scores reproduce Table 3 for 8 scenarios; emotional support is off by
0.01-0.03.

This benchmark generates and keeps the answer (`score_mode: none`); each row carries `evaluation_metrics`.

## Prepare and run

```bash
gym eval prepare --benchmark edubench
gym eval run --benchmark edubench --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served model> --model-api-key dummy \
    --output results/edubench/rollouts.jsonl
```

The verifier is the shared [`tutor_reply`](../../resources_servers/tutor_reply/README.md).
