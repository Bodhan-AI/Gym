# indic_compete_bench

Indic Compete Bench (ICB): questions from Indian competitive examinations (JEE Advanced, JEE Main, NEET, GATE, UPSC, CSIR NET,
UGC NET and others) that most strong open models fail, in English and 14 Indian languages (Assamese, Bengali,
Gujarati, Hindi, Kannada, Malayalam, Marathi, Nepali, Odia, Punjabi, Sanskrit, Tamil, Telugu, Urdu). Scored by the
shared [`jee_neet`](../../resources_servers/jee_neet/README.md) resources server, with the same prompts and rules
as `neet_ug`, `jee_main` and `jee_advanced`.

## Provenance

| | |
|---|---|
| Source | Hugging Face [`bodhan-ai/indic-compete-bench`](https://huggingface.co/datasets/bodhan-ai/indic-compete-bench), split `indic_compete_bench` (private: needs `hf_token` in `env.yaml` or `$HF_TOKEN`) |
| Revision | `4348d4ab5763642977281421e2f68fc65e6469fb` (pinned in `prepare.py`) |
| License | not stated in the dataset card |
| Questions | 1,000: 653 single-correct MCQ, 52 multi-correct MCQ (MSQ), 295 numerical (NAT) |
| Domains / exams | 14 domains, 22 exams (see the dataset card for the distribution) |
| Images | 331 questions show an image in the question or an option; 669 do not |

177 of the 295 NAT keys are ranges (e.g. 3.8–4.7); 118 are a single value.
Rows are one question in one language: 15,000 rows (1,000 × 15), text-only 10,035.
Questions that test the English language itself (`english_language_question: true`) keep their English text in every
language column, as the dataset ships them; they are kept in every language.

## ICB-Hard inside ICB

Every ICB-Hard question is also in ICB, with an identical row. Each ICB row carries `difficulty_tier: hard` (in
ICB-Hard) or `standard`, so an ICB run also reports the ICB-Hard score as `by_difficulty_tier/hard/...`, from the
same rollouts. The standalone [`indic_compete_bench_hard`](../indic_compete_bench_hard/README.md) benchmark is for
running only those 637 questions.

## Task contract

Identical to `jee_advanced`: English instructions with the question and options in the row's language; option
questions say "One or more of the options may be correct. Select all the correct options." whatever their type;
NAT questions say "The answer is a numerical value." with no rounding instruction; the answer goes in `\boxed{}`;
images are inline `input_image` parts where the text has `<image N>`. Templates: `benchmarks/prompts/eval/jee_neet/`.
Scoring rules: [`jee_neet` README](../../resources_servers/jee_neet/README.md).

## Variants

| Config | Benchmark name | Rows | For |
|---|---|---|---|
| `config.yaml` | `indic_compete_bench` | 15,000 | multimodal models |
| `config_text_only.yaml` | `indic_compete_bench/config_text_only` | 10,035 | text-only models: questions with an image are dropped |

## Prepare

```bash
gym eval prepare --benchmark indic_compete_bench
gym eval prepare --config benchmarks/indic_compete_bench/config_text_only.yaml
gym eval prepare --benchmark indic_compete_bench "+prepare_script_args={languages:[english,hindi]}"   # overwrites the file
```

## Scoring

Reward 1.0 or 0.0 per rollout. Headline `pass@1/accuracy` (`pass@1[avg-of-k]/accuracy` with k repeats; default 1
repeat, change with `--num-repeats`), with breakdowns `by_language`, `by_question_type`, `by_domain`, `by_exam`,
`by_difficulty_tier`, `by_image_subset` and `by_language_text_only`.
