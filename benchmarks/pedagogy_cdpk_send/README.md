# Pedagogy Benchmark: SEND

The Special Educational Needs and Disabilities (SEND) split of the Pedagogy Benchmark
([Lelièvre et al., 2025, arXiv:2506.18710](https://arxiv.org/abs/2506.18710)). These are multiple-choice
questions from Chilean Ministry of Education teacher-qualification exams, translated into English, on teaching
learners with special educational needs. It is scored by the shared `mcqa` resources server. The sibling benchmark
`pedagogy_cdpk_main` covers the CDPK split.

> The dataset authors ask users **not to reveal examples from this dataset online**, to limit leakage into
> training corpora. `data/example.jsonl` holds five real questions; keep this benchmark out of public forks.

## Provenance

| | |
|---|---|
| Source | HF `AI-for-Education/pedagogy-benchmark`, config `cdpk_send`, split `train` |
| Pinned revision | `55133a11b8f3c05adc186c11d8e4e100219dd36d` |
| Data license | MIT (HF dataset tag; the GitHub repo is MIT too) |
| Original code | https://github.com/AI-for-Education/pedagogy-benchmark (commit `21a43a3`), not vendored |
| Access | Gated on HF (auto-approved): set `hf_token` in `env.yaml` or `HF_TOKEN` |
| Scored tasks | **220** of 223 |

The HF config has 223 rows. The paper used three of them (`question_id` 920, 921, 922) as fixed few-shot exemplars
and scored the other 220. `prepare.py` drops those three so this benchmark scores the same 220 questions as the
paper and its leaderboard. The exemplar ids come from matching the authors' `CDPK_send_dev.csv` (DVC-tracked in the
GitHub repo) against the HF rows. The remaining 220 rows match the authors' `CDPK_send_test.csv` exactly: question
text, options and answers.

Two scored questions, `question_id` 1047 and 1056, are verbatim copies of exemplars 920 and 922. In the paper's
3-shot prompt they were answered with the solution in context; here the prompt is zero-shot, so they are ordinary
questions. They stay in the scored set to keep the paper's question set.

Every SEND row has `category: SEND`; `secondary_category` holds the subject: General 79, Literacy 69, Maths 33,
Science 17, Geography 10, History 5, Technology 4, Physical Education 3. Every question has exactly four options
(A-D).

## Task contract

- Prompt: `benchmarks/prompts/eval/aai/mcq-4choices-boxed.yaml`, zero-shot, applied at rollout time to the row's
  `problem` (the question, a blank line, then `A) ...` to `D) ...`). It asks for a last line of the form
  `Answer: \boxed{X}`.
- Row fields: `question`, `problem`, `options`, `expected_answer`, `task_id` (the HF `question_id`), `uuid`, and
  `metadata` (`secondary_category`, `pedagogical_subdomain`, `age_group`, `year`, `source_question_id`,
  `source_revision`). Grading ignores `metadata`.

## Scoring

- `mcqa` with `grading_mode: strict_single_letter_boxed`: reward 1.0 when the letter in the last `\boxed{}` equals
  the gold letter, otherwise 0.0. A response with no parseable box scores 0 and counts as `no_answer`.
- Grading path: `mcqa` wraps scoring in `observe_programmatic_grading` (path A, programmatic). No judge is used.
- Headline metric: accuracy over all questions (`pass@1`), as in the paper.
- No episode deadline: one model call (`simple_agent`), bounded by the run's `max_output_tokens`.
- Repeats: `num_repeats: 1`.

### Per-category breakdown

`mcqa` reports only overall metrics. `breakdown.py` computes accuracy and the no-answer rate per
`secondary_category`, `pedagogical_subdomain`, `age_group` and `year` from saved rollouts, with no inference:

```bash
python -m benchmarks.pedagogy_cdpk_send.breakdown --rollouts results/pedagogy_cdpk_send/rollouts.jsonl
```

It warns when the no-answer rate is above 5%, the paper's threshold for excluding a model from the leaderboard.

## Differences from the paper

Scores are **not directly comparable** to the paper or its leaderboard:

| | Paper | This benchmark |
|---|---|---|
| Prompt | 3-shot (fixed exemplars); "Only provide the letter for your answer. Stop exactly after the letter." | Zero-shot, `\boxed{}` answer (Gym standard) |
| Parsing | Four anchored regexes for a bare letter | Last `\boxed{}` letter |
| Sampling | Temperature 0 (1 for reasoning models) | Set per run |
| Question set | 220 | Same 220 |

The score has not yet been validated against a reference. `verified` stays `false` until a baseline is run.

## Usage

```bash
gym eval prepare --benchmark pedagogy_cdpk_send

gym env start --model-type vllm_model --benchmark pedagogy_cdpk_send

gym eval run --no-serve \
    --agent pedagogy_cdpk_send_mcqa_simple_agent \
    --input benchmarks/pedagogy_cdpk_send/data/pedagogy_cdpk_send_benchmark.jsonl \
    --output results/pedagogy_cdpk_send/rollouts.jsonl \
    --prompt-config benchmarks/prompts/eval/aai/mcq-4choices-boxed.yaml
```

## Citation

```bibtex
@misc{lelievre2025pedagogybenchmark,
  title={Benchmarking the Pedagogical Knowledge of Large Language Models},
  author={Maxime Lelièvre and Amy Waldock and Meng Liu and Natalia Valdés Aspillaga and Alasdair Mackintosh and
          María José Ogando Portela and Jared Lee and Paul Atherton and Robin A. A. Ince and Oliver G. B. Garrod},
  year={2025},
  eprint={2506.18710},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2506.18710},
}
```
