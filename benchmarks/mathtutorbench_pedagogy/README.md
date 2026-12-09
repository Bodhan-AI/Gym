# MathTutorBench pedagogy

The four pedagogy tasks of MathTutorBench (Macina et al., EMNLP 2025): given a math problem and a tutoring
dialogue, write the next teacher turn. The code-scored tasks are [mathtutorbench](../mathtutorbench/README.md).

- **Source:** [eth-lre/mathtutorbench](https://github.com/eth-lre/mathtutorbench) at commit
  `6faed173ec2bef55cb899b2a3e0f93982f9cb176`: task configs and `datasets/mathdial_bridge.json` (1,150 dialogues),
  `datasets/mathdial_bridge_hard.json` (327)
- **License:** CC-BY-4.0
- **Rows:** 2,954

| Task | Dialogues | Prompt |
|---|---|---|
| `scaffolding_generation` | 1,150 | "experienced math teacher ... respond to a student in a useful and caring way" |
| `pedagogy_following` | 1,150 | the LearnLM pedagogy instructions |
| `scaffolding_generation_hard` | 327 | as scaffolding |
| `pedagogy_following_hard` | 327 | as pedagogy following |

## Prompts and setup

As in [mathtutorbench](../mathtutorbench/README.md): the harness's configs at the pinned commit, filled in as its
`MathBridge` loader and `get_system_prompt` do (the dialogue without its last teacher turn, which is the
reference), sent as one system message, thinking on, and the stop strings (`Student:`, a blank line, `Teacher:`)
applied after the thinking is removed. All 2,954 prompts were checked against the harness's code and Jinja2.
Our runs (`edullm-evals/startjob.sh`): thinking on, each model card's sampling (temperature 1.0, top_p 0.95), up to 65,536 output tokens, 1 repeat. The paper used temperature 0, 2,048 tokens and no thinking.

## Scoring: later, by the paper's reward model

The paper reports the win rate of the generated turn over the reference teacher turn, judged by its pedagogical
reward model `eth-nlped/Qwen2.5-1.5B-pedagogical-rewardmodel` (`reward_model/compute_scaffolding_score.py`): each
turn is scored in a chat of the reward model's system prompt, "Problem: ... Reference Solution: ...", the
dialogue history and the turn; the generated turn wins when its score is strictly higher.

This benchmark generates and keeps the turn (`score_mode: none`): its reward is 0 and its metrics are answer
statistics only. Each row carries what the reward model needs (`problem`, `reference_solution`, `dialog_history`,
`ground_truth_response`), so the saved answers can be scored later with `gym eval reverify` once that scorer is
added.

Paper Table 4, for comparison (scaffolding / pedagogy following / scaffolding hard / pedagogy following hard):
GPT-4o .50 / .82 / .46 / .70; LLaMA3.1-70B .63 / .70 / .49 / .49; LearnLM-1.5-Pro .64 / .68 / .66 / .67.

## Prepare and run

```bash
gym eval prepare --benchmark mathtutorbench_pedagogy
gym eval run --benchmark mathtutorbench_pedagogy --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served model> --model-api-key dummy \
    --output results/mathtutorbench_pedagogy/rollouts.jsonl
```

The verifier is the shared [`tutor_reply`](../../resources_servers/tutor_reply/README.md).
