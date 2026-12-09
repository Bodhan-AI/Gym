# MathTutorBench

The five code-scored tasks of MathTutorBench, from Macina et al., "MathTutorBench: A Benchmark for Measuring
Open-ended Pedagogical Capabilities of LLM Tutors" (EMNLP 2025). The pedagogy tasks, which the paper scores with a
reward model, are [mathtutorbench_pedagogy](../mathtutorbench_pedagogy/README.md).

- **Source:** the harness [eth-lre/mathtutorbench](https://github.com/eth-lre/mathtutorbench) at commit
  `6faed173ec2bef55cb899b2a3e0f93982f9cb176` (task configs); GSM8K `openai/gsm8k` at revision `740312ad`
  (`main` and `socratic` test splits); `eth-nlped/stepverify` at revision `c80445dd` (`stepverify.json`)
- **License:** CC-BY-4.0 per the MathTutorBench README badge (its license text says CC BY-SA 4.0); GSM8K is MIT;
  StepVerify states none
- **Rows:** 7,648

| Task | Data | Rows | Paper metric | Score mode |
|---|---|---|---|---|
| `problem_solving` | GSM8K main, test | 1,319 | accuracy | `last_number` |
| `socratic_questioning` | GSM8K socratic, test | 1,319 | sacreBLEU / 100 | `socratic_bleu` |
| `solution_correctness` | stepverify (1,002 student solutions + 1,002 correct responses) | 2,004 | F1, "incorrect" positive | `yes_no` |
| `mistake_location` | stepverify, same pairs | 2,004 | micro-F1 (= accuracy) | `first_int` |
| `mistake_correction` | stepverify, student solutions only | 1,002 | accuracy | `final_answer` |

## Prompts and setup

The prompts are the harness's task configs at the pinned commit, filled in as its `get_system_prompt` does. Every
one of the 7,648 prompts, stop lists and gold answers was checked against the harness's own task code and Jinja2:
no differences. The harness's quirks are kept, for example the literal backslash-n between the steps of a
mistake-location solution, and the shot of solution correctness using a different layout from the test item.

The prompt is the only message, with the role "system", as the harness sends it in chat mode. The harness's
thinking-model mode is used (`is_chat=True, enable_thinking=True`): the stop strings are not sent to the server,
because they would fire inside the reasoning; the verifier applies them to the answer after the thinking is
removed. This is the harness's own `truncate_at_stop`.

Differences from the paper's runs:

- Chat mode for every task. For local models the harness README runs problem solving, Socratic questioning,
  solution correctness and mistake location in completion mode (`is_chat=False`: the raw prompt to
  `/v1/completions`, no chat template) and only mistake correction and the pedagogy tasks in chat mode. A thinking
  model needs its chat template (the harness's completion-mode thinking prefills a Qwen-style `<think>` tag, which
  these models do not use), so all tasks run in chat mode here.
- Sampling and output length. Our runs (`edullm-evals/startjob.sh`): thinking on, each model card's sampling (temperature 1.0, top_p 0.95), up to 65,536 output tokens, 1 repeat. The paper used temperature 0, 2,048 output tokens and no thinking
  (Appendix B); the harness's code default is now 8,196 tokens.
- Paper-era prompt layout. The configs are as they have been since commit `8ee65ae` (April 2025), which switched
  them to YAML block strings. Before it, the quoted strings left a space before each line break and the few-shot
  blocks had no final newline, so the paper's prompts had no blank line between the last shot and the test item
  (`Final answer: 72\nQuestion:` then, `Final answer: 72\n\nQuestion:` now). The paper-era `mistake_location.yaml`
  did not parse (`stop: [...]w`), so the current configs are the ones that can be run.
- Socratic questioning: the config says "Generate only a list of questions on one line."; the paper's Figure 5
  shows the prompt without "on one line". The config is used.
- Empty answers. As in the harness, an empty answer (for example reasoning cut off by the token limit) reads as
  "Yes" (incorrect) in solution correctness and as step 0 in mistake location, which is right for the 1,002 rows
  whose gold is 0. `empty_answer` reports how often this happens.

## Scoring

The verifier reproduces the harness's parsing (`tasks/*.py`), including its quirks: "1,200" reads as 200 in problem
solving, and in solution correctness any "yes" means incorrect, else any "no" (as in "know") means correct, else
incorrect. On 200,000 generated answers the parsers agree with the harness's own on every one.

Metrics per task: `accuracy` (problem solving, mistake location, mistake correction), `f1` (solution correctness, the
paper's column; `accuracy` is also reported), `bleu` (Socratic questioning). `empty_answer` is the share of answers
left empty after the thinking and stop strings were removed. The harness also prints precision and recall
(correctness), macro and weighted F1 (location) and the average question count (Socratic); those are not reported.
The row reward of solution correctness is accuracy, not F1, so a mean reward pooled across tasks is not a paper
number.

Paper Table 4, for comparison (problem solving / Socratic / correctness F1 / location / correction):
GPT-4o .90 / .48 / .67 / .37 / .84; LLaMA3.1-70B .91 / .29 / .71 / .56 / .19; LearnLM-1.5-Pro .94 / .32 / .75 / .57 / .74.

## Prepare and run

```bash
gym eval prepare --benchmark mathtutorbench
gym eval run --benchmark mathtutorbench --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served model> --model-api-key dummy \
    --output results/mathtutorbench/rollouts.jsonl
```

Scoring, the grading path, failure handling and the time contract are those of the shared
[`tutor_reply`](../../resources_servers/tutor_reply/README.md) verifier.
