# indic_compete_bench_hard

Indic Compete Bench Hard (ICB-Hard): questions from Indian competitive examinations (JEE Advanced, JEE Main, NEET, GATE, UPSC, CSIR NET,
UGC NET and others) that most strong open models fail, in English and 14 Indian languages (Assamese, Bengali,
Gujarati, Hindi, Kannada, Malayalam, Marathi, Nepali, Odia, Punjabi, Sanskrit, Tamil, Telugu, Urdu). Scored by the
shared [`jee_neet`](../../resources_servers/jee_neet/README.md) resources server, with the same prompts and rules
as `neet_ug`, `jee_main` and `jee_advanced`.

## Provenance

| | |
|---|---|
| Source | Hugging Face [`bodhan-ai/indic-compete-bench`](https://huggingface.co/datasets/bodhan-ai/indic-compete-bench), split `indic_compete_bench_hard` (private: needs `hf_token` in `env.yaml` or `$HF_TOKEN`) |
| Revision | `4348d4ab5763642977281421e2f68fc65e6469fb` (pinned in `prepare.py`) |
| License | not stated in the dataset card |
| Questions | 637: 408 single-correct MCQ, 38 multi-correct MCQ (MSQ), 191 numerical (NAT) |
| Domains / exams | 14 domains, 22 exams (see the dataset card for the distribution) |
| Images | 202 questions show an image in the question or an option; 435 do not |

108 of the 191 NAT keys are ranges (e.g. 3.8–4.7); 83 are a single value.
Rows are one question in one language: 9,555 rows (637 × 15), text-only 6,525.
Questions that test the English language itself (`english_language_question: true`) keep their English text in every
language column, as the dataset ships them; they are kept in every language.

ICB-Hard is a subset of [`indic_compete_bench`](../indic_compete_bench/README.md): its rows are identical to the
matching ICB rows, and an ICB run already reports this score as `by_difficulty_tier/hard/...`. Run this benchmark
only when you want ICB-Hard alone.

## Task contract

Identical to `jee_advanced`: English instructions with the question and options in the row's language; option
questions say "One or more of the options may be correct. Select all the correct options." whatever their type;
NAT questions say "The answer is a numerical value." with no rounding instruction; the answer goes in `\boxed{}`;
images are inline `input_image` parts where the text has `<image N>`. Templates: `benchmarks/prompts/eval/jee_neet/`.
Scoring rules: [`jee_neet` README](../../resources_servers/jee_neet/README.md).

## Variants

| Config | Benchmark name | Rows | For |
|---|---|---|---|
| `config.yaml` | `indic_compete_bench_hard` | 9,555 | multimodal models |
| `config_text_only.yaml` | `indic_compete_bench_hard/config_text_only` | 6,525 | text-only models: questions with an image are dropped |

## Prepare

```bash
gym eval prepare --benchmark indic_compete_bench_hard
gym eval prepare --config benchmarks/indic_compete_bench_hard/config_text_only.yaml
gym eval prepare --benchmark indic_compete_bench_hard "+prepare_script_args={languages:[english,hindi]}"   # overwrites the file
```

## Scoring

Reward 1.0 or 0.0 per rollout. Headline `pass@1/accuracy` (`pass@1[avg-of-k]/accuracy` with k repeats; default 1
repeat, change with `--num-repeats`), with breakdowns `by_language`, `by_question_type`, `by_domain`, `by_exam`,
`by_difficulty_tier`, `by_image_subset` and `by_language_text_only`.
