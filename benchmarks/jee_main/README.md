# jee_main

JEE-Main questions in English and 14 Indian languages (Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi,
Nepali, Odia, Punjabi, Sanskrit, Tamil, Telugu, Urdu), scored by the shared [`jee_neet`](../../resources_servers/jee_neet/README.md)
resources server.

## Provenance

| | |
|---|---|
| Source | Hugging Face [`bodhan-ai/jee-main-bench`](https://huggingface.co/datasets/bodhan-ai/jee-main-bench) (private: needs `hf_token` in `env.yaml` or `$HF_TOKEN`) |
| Revision | `ee8585e333dd5ef4c6405bf1b71b0e3faed03852` (pinned in `prepare.py`) |
| License | not stated in the dataset card |
| Questions | 2,531: 1,899 single-correct MCQ, 632 numerical (NAT) |
| Subjects | Mathematics 853, Physics 844, Chemistry 834 |
| Years | 2019–2026 |
| Images | 302 questions show an image in the question or an option; 2,229 do not |

629 of the 632 NAT keys are a single value; 3 are ranges (e.g. 72.56–73.0).
Rows are one question in one language, so the full set has 37,965 rows (2,531 × 15) and
the text-only set 33,435 rows. The worked solutions and solution images are not used.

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
| `config.yaml` | `jee_main` | 37,965 | multimodal models |
| `config_text_only.yaml` | `jee_main/config_text_only` | 33,435 | text-only models: questions with an image are dropped |

A full run also reports `by_image_subset/text_only/...` on the same questions as the text-only variant, so every
model gets one comparable text-only number.

## Prepare

```bash
gym eval prepare --benchmark jee_main                                  # all 15 languages, with images
gym eval prepare --config benchmarks/jee_main/config_text_only.yaml    # text-only variant
# only some languages (this overwrites the prepared file):
gym eval prepare --benchmark jee_main "+prepare_script_args={languages:[english,hindi]}"
```

## Scoring

Reward 1.0 or 0.0 per rollout. Headline metric: `pass@1/accuracy` (`pass@1[avg-of-k]/accuracy` with k repeats), with
breakdowns by language, question type, subject and image subset (`by_<key>/<value>/...`). The default is one repeat
(`num_repeats: 1`); change it per run with `--num-repeats`.
