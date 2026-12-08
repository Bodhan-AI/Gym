# jee_advanced

JEE-Advanced questions in English and 14 Indian languages (Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi,
Nepali, Odia, Punjabi, Sanskrit, Tamil, Telugu, Urdu), scored by the shared [`jee_neet`](../../resources_servers/jee_neet/README.md)
resources server.

## Provenance

| | |
|---|---|
| Source | Hugging Face [`bodhan-ai/jee-advanced-bench`](https://huggingface.co/datasets/bodhan-ai/jee-advanced-bench) (private: needs `hf_token` in `env.yaml` or `$HF_TOKEN`) |
| Revision | `168e6488e680593e807fb0a54fc4f16f58e4eb3e` (pinned in `prepare.py`) |
| License | not stated in the dataset card |
| Questions | 1,748: 1,204 single-correct MCQ, 404 multi-correct MCQ (MSQ), 140 numerical (NAT) |
| Subjects | Mathematics 749, Chemistry 554, Physics 445 |
| Years | 1978–2026 |
| Images | 323 questions show an image in the question or an option; 1,425 do not |

137 of the 140 NAT keys are a single value; 3 are ranges (e.g. 7.70–7.73).
Rows are one question in one language, so the full set has 26,220 rows (1,748 × 15) and
the text-only set 21,375 rows. The worked solutions and solution images are not used.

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
| `config.yaml` | `jee_advanced` | 26,220 | multimodal models |
| `config_text_only.yaml` | `jee_advanced/config_text_only` | 21,375 | text-only models: questions with an image are dropped |

A full run also reports `by_image_subset/text_only/...` on the same questions as the text-only variant, so every
model gets one comparable text-only number.

## Prepare

```bash
gym eval prepare --benchmark jee_advanced                                  # all 15 languages, with images
gym eval prepare --config benchmarks/jee_advanced/config_text_only.yaml    # text-only variant
# only some languages (this overwrites the prepared file):
gym eval prepare --benchmark jee_advanced "+prepare_script_args={languages:[english,hindi]}"
```

## Scoring

Reward 1.0 or 0.0 per rollout. Headline metric: `pass@1/accuracy` (`pass@1[avg-of-k]/accuracy` with k repeats), with
breakdowns by language, question type, subject and image subset (`by_<key>/<value>/...`). The default is one repeat
(`num_repeats: 1`); change it per run with `--num-repeats`.
