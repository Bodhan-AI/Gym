# edubench_judge

Judge agreement on EduBench, from Xu et al., "EduBench: A Comprehensive Benchmarking Dataset for Evaluating Large
Language Models in Diverse Educational Scenarios" (arXiv 2505.16160). **The model under test is the judge**: it
scores answers that the paper already scored, and the verifier measures how well it agrees with the paper's judges
and human evaluation. Its purpose is choosing the judge for [edubench](../edubench/README.md) (and the other
judge-scored tutoring benchmarks), next to MRBench ([MR_evaluate_judge](../MR_evaluate_judge/README.md)).

- **Source:** [ybai-nlp/EduBench](https://github.com/ybai-nlp/EduBench) at commit
  `f19004a5c68c27cd9d354401654345072fb712c6` (the commit `edubench` uses),
  `data/all_data/model_eval_score/model_sampled_eval_scores.csv`
- **License:** MIT
- **Rows:** 990 = the paper's 198 test items (99 English, 99 Chinese, 11 per scenario) x 5 generation models
  (DeepSeek-R1, DeepSeek-V3, Qwen-Max, Qwen2.5-14B-Instruct, Qwen2.5-7B-Instruct). Task `edubench_judge/<language>/<scenario>`.
  The question and answer are the ones in the released scores; the questions equal `edubench`'s inputs.

## Prompt

The paper's evaluation prompt (Appendix F, "Model Evaluation Prompt Design"), verbatim, one call per answer, all of
the item's criteria at once (the paper's setup, Section 4.1). The judge returns
`{"detailed_scores": [{"principle", "score", "reason"}, ...]}`.

- `{principle}` is not published filled in. Here it lists each of the item's criteria with its name, description
  and level anchors (9-10, 7-8, 5-6, 3-4, 1-2), copied from Appendix H (PDF line-break hyphens undone).
- The item's criteria are its `metrics` in the score file (Chinese names "1.1 ..." to "3.4 ..."), mapped to
  Appendix H by number (H.1.1 to H.3.4). The mapping reproduces which criteria were scored in all 3,960 rows.
- The paper used "language-specific descriptions", but only the English prompt is published. The Chinese items use
  the English prompt and criteria; their question and answer stay in Chinese.

## Metrics

Computed by the shared [`tutor_label_match`](../../resources_servers/tutor_label_match/README.md) verifier
(`json_scores` rows, config `score_analysis` in `config.yaml`). No extra model call.

1. **Model-level agreement with the paper's human evaluation.** This is the only human signal released: per-item
   human scores are not public, only the averages in Tables 2 and 3. The judge's averages per generation model
   are computed the way those tables are (mean over answers and criteria), then compared with the human cells:
   `judge/human_criterion_table_pearson` (60 cells, Table 2), `judge/human_scenario_table_pearson` (45 cells,
   Table 3), their `_spearman` versions, `judge/human_model_ranking_spearman` (5 models by their Table 3
   "Average"), and `judge/human_mean_offset` (judge mean minus human mean; the paper's judges are about 1 point
   above the humans). The same keys under `paper_<judge>/` give the four paper judges on the same rows, as
   baselines.
2. **Per-answer agreement with the paper's judges.** `judge_vs_<judge>/...` for DeepSeek-V3 (the paper's headline
   judge and, by its Table 5, the most consistent one), DeepSeek-R1, GPT-4o, QwQ-Plus, and `paper_judges_mean`
   (their mean score). Each has `pearson`, `spearman`, `mae`, `mean_diff`, `exact`, `within_1`, and
   `within_item_spearman_mean` (does the judge rank the 5 answers to one item as the reference does). There are
   also per-language `pearson` and `mae` values.
3. **Readability.** `criteria_scored` and `answers_fully_scored`. The per-rollout reward is the share of the
   item's criteria the verifier could read a 0-10 score for. It is a format check, not quality.

Weight (1) above (2): the paper's judges agree only moderately with each other per answer (table below).

| Paper judge, scored as the candidate | Pearson vs V3 | MAE vs V3 | within-item rho vs V3 | Pearson vs mean of the other 3 | human Table 2 r | human Table 3 r | model ranking rho | offset |
|---|---|---|---|---|---|---|---|---|
| DeepSeek-V3 | 1.00 | 0.00 | 1.00 | 0.51 | 0.49 | 0.31 | 0.80 | 0.88 |
| DeepSeek-R1 | 0.40 | 0.95 | 0.34 | 0.57 | 0.64 | 0.44 | 0.90 | 0.93 |
| GPT-4o | 0.51 | 0.70 | 0.17 | 0.59 | 0.65 | 0.19 | 1.00 | 1.01 |
| QwQ-Plus | 0.36 | 1.02 | 0.25 | 0.57 | 0.57 | 0.34 | 1.00 | 1.15 |

The model ranking has only 5 models, so its rho moves in steps of 0.1 and one swap changes it a lot.

The paper's own consistency measure (Table 5, Kendall's W between each judge and the humans: V3 0.63, R1 0.63, QwQ
0.63, GPT-4o 0.56) cannot be reproduced. It needs per-item human scores, and no variant of W over the published
tables gives its values, so it is not reported.

Notes on the human tables: values as printed. Table 3's columns PLS and PCC are the data's `design` and
`student_profile` (the released DeepSeek-V3 scores reproduce Table 3 with this mapping; emotional support is off
by 0.01-0.03). Table 2's DeepSeek-V3 human row averages 7.81 over its cells, while the paper prints 7.89.
The released DeepSeek-V3 scores reproduce Table 2's model rows to within 0.03.

## Prepare and run

```bash
gym eval prepare --benchmark edubench_judge          # downloads the score file at the pinned commit
gym eval run --benchmark edubench_judge --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served judge> --model-api-key dummy \
    --output results/edubench_judge/rollouts.jsonl
```
