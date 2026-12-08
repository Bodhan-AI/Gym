# neet_ug

NEET-UG questions in English and 14 Indian languages (Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi,
Nepali, Odia, Punjabi, Sanskrit, Tamil, Telugu, Urdu), scored by the shared [`jee_neet`](../../resources_servers/jee_neet/README.md)
resources server.

## Provenance

| | |
|---|---|
| Source | Hugging Face [`bodhan-ai/neet-ug-bench`](https://huggingface.co/datasets/bodhan-ai/neet-ug-bench) (private: needs `hf_token` in `env.yaml` or `$HF_TOKEN`) |
| Revision | `c55fb5ccf87a0c85401603f88604b522aa2f06a5` (pinned in `prepare.py`) |
| License | not stated in the dataset card |
| Questions | 1,127: 1,127 single-correct MCQ |
| Subjects | Biology 591, Chemistry 275, Physics 261 |
| Years | 2022–2026 |
| Images | 114 questions show an image in the question or an option; 1,013 do not |

Rows are one question in one language, so the full set has 16,905 rows (1,127 × 15) and
the text-only set 15,195 rows. The worked solutions and solution images are not used.

## Task contract

- Instructions are in English for every language; the question and options are in the row's language.
- Option questions are labelled `(A)`–`(D)` and the model is told "One or more of the options may be correct. Select
  all the correct options." whether the question is single- or multi-correct. NAT questions say "The answer is a
  numerical value." No rounding instruction is given. Templates: `benchmarks/prompts/eval/jee_neet/`.
- The answer goes in `\boxed{}`. Scoring rules are in the [`jee_neet` README](../../resources_servers/jee_neet/README.md).
- Images are placed inline where the source text has `<image N>`, as `input_image` parts (base64 data URLs,
  `detail: high`), so a question or option can mix text and images. No system prompt. One turn (`max_steps: 1`).
- Because images sit inside the text, the prompt is built by `prepare.py` (`prompt_source: prepared`).

## Variants

| Config | Benchmark name | Rows | For |
|---|---|---|---|
| `config.yaml` | `neet_ug` | 16,905 | multimodal models |
| `config_text_only.yaml` | `neet_ug/config_text_only` | 15,195 | text-only models: questions with an image are dropped |

A full run also reports `by_image_subset/text_only/...` on the same questions as the text-only variant, so every
model gets one comparable text-only number.

## Prepare

```bash
gym eval prepare --benchmark neet_ug                                  # all 15 languages, with images
gym eval prepare --config benchmarks/neet_ug/config_text_only.yaml    # text-only variant
# only some languages (this overwrites the prepared file):
gym eval prepare --benchmark neet_ug "+prepare_script_args={languages:[english,hindi]}"
```

## Scoring

Reward 1.0 or 0.0 per rollout. Headline metric: `pass@1/accuracy` (`pass@1[avg-of-k]/accuracy` with k repeats), with
breakdowns by language, question type, subject and image subset (`by_<key>/<value>/...`). The default is one repeat
(`num_repeats: 1`); change it per run with `--num-repeats`.
