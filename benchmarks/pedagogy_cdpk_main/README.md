# Pedagogy Benchmark: CDPK

The Cross-Domain Pedagogical Knowledge (CDPK) split of the Pedagogy Benchmark
([Lelièvre et al., 2025, arXiv:2506.18710](https://arxiv.org/abs/2506.18710)). These are multiple-choice
questions from Chilean Ministry of Education teacher-qualification exams, translated into English. They cover
seven subjects and five pedagogical subdomains. It is scored by the shared `mcqa` resources server. The sibling
benchmark `pedagogy_cdpk_send` covers the SEND split.

> The dataset authors ask users **not to reveal examples from this dataset online**, to limit leakage into
> training corpora. `data/example.jsonl` holds five real questions; keep this benchmark out of public forks.

## Provenance

| | |
|---|---|
| Source | HF `AI-for-Education/pedagogy-benchmark`, config `cdpk_main`, split `train` |
| Pinned revision | `55133a11b8f3c05adc186c11d8e4e100219dd36d` |
| Data license | MIT (HF dataset tag; the GitHub repo is MIT too) |
| Original code | https://github.com/AI-for-Education/pedagogy-benchmark (commit `21a43a3`), not vendored |
| Access | Gated on HF (auto-approved): set `hf_token` in `env.yaml` or `HF_TOKEN` |
| Scored tasks | **899** of 920 |

The HF config has 920 rows. The paper used 21 of them as fixed few-shot exemplars, the first three of each subject
(`question_id` 0-2, 186-188, 340-342, 490-492, 619-621, 732-734, 841-843), and scored the other 899. `prepare.py`
drops those 21 so this benchmark scores the same 899 questions as the paper and its leaderboard. The exemplar ids
come from matching the authors' per-subject `dev` CSVs (DVC-tracked in the GitHub repo) against the HF rows. The
remaining 899 rows match the authors' `test` CSVs exactly: question text, options, answers and per-subject counts.

Per-subject counts: Science 183, Literacy 151, Creative arts 147, Maths 126, Social studies 110, Technology 106,
General 76. Every question has exactly four options (A-D).

## Task contract

- Prompt: `benchmarks/prompts/eval/aai/mcq-4choices-boxed.yaml`, zero-shot, applied at rollout time to the row's
  `problem` (the question, a blank line, then `A) ...` to `D) ...`). It asks for a last line of the form
  `Answer: \boxed{X}`.
- Row fields: `question`, `problem`, `options`, `expected_answer`, `task_id` (the HF `question_id`), `uuid`, and
  `metadata` (`category`, `pedagogical_subdomain`, `age_group`, `year`, `source_question_id`, `source_revision`).
  Grading ignores `metadata`.

## Scoring

- `mcqa` with `grading_mode: strict_single_letter_boxed`: reward 1.0 when the letter in the last `\boxed{}` equals
  the gold letter, otherwise 0.0. A response with no parseable box scores 0 and counts as `no_answer`.
- Grading path: `mcqa` wraps scoring in `observe_programmatic_grading` (path A, programmatic). No judge is used.
- Headline metric: accuracy over all questions (`pass@1`), as in the paper.
- No episode deadline: one model call (`simple_agent`), bounded by the run's `max_output_tokens`.
- Repeats: `num_repeats: 1`. The paper reports a maximum standard deviation of 0.43% over 20 runs.

### Per-category breakdown

`mcqa` reports only overall metrics. `breakdown.py` computes accuracy and the no-answer rate per `category`,
`pedagogical_subdomain`, `age_group` and `year` from saved rollouts, with no inference:

```bash
python -m benchmarks.pedagogy_cdpk_main.breakdown --rollouts results/pedagogy_cdpk_main/rollouts.jsonl
```

It warns when the no-answer rate is above 5%, the paper's threshold for excluding a model from the leaderboard.

## Differences from the paper

Scores are **not directly comparable** to the paper or its leaderboard:

| | Paper | This benchmark |
|---|---|---|
| Prompt | 3-shot (fixed exemplars per subject); "Only provide the letter for your answer. Stop exactly after the letter." | Zero-shot, `\boxed{}` answer (Gym standard) |
| Parsing | Four anchored regexes for a bare letter | Last `\boxed{}` letter |
| Sampling | Temperature 0 (1 for reasoning models) | Set per run |
| Question set | 899 | Same 899 |

The score has not yet been validated against a reference. `verified` stays `false` until a baseline is run.

## Usage

```bash
gym eval prepare --benchmark pedagogy_cdpk_main

gym env start --model-type vllm_model --benchmark pedagogy_cdpk_main

gym eval run --no-serve \
    --agent pedagogy_cdpk_main_mcqa_simple_agent \
    --input benchmarks/pedagogy_cdpk_main/data/pedagogy_cdpk_main_benchmark.jsonl \
    --output results/pedagogy_cdpk_main/rollouts.jsonl \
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
