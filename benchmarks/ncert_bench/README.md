# NCERT-Bench

Free-form questions from NCERT (CBSE classes 6-12) textbook exercises, in English and 14 Indian languages, graded by
an LLM judge against the textbook solution. Scored by the [`ncert_bench`](../../resources_servers/ncert_bench)
resources server. The image variant is [`ncert_bench_vision`](../ncert_bench_vision).

## Provenance

- Source: private Hugging Face dataset `bodhan-ai/ncert-bench`, config `all` (`all/data-00000-of-00001.parquet`),
  pinned to revision `c774a646d4336dc461e50c332193f07274951a6c`. License: MIT (dataset card).
- 10,200 source questions: classes 6-10 (Maths, Science, Social Science, English, Hindi) and 11-12 (13 subjects),
  200 per class and subject. Types: subjective 8,839, MCQ 649, fill in the blank 434, true/false 276, unset 2.
- Languages: `English` (the source `question` / `solution` columns) plus machine translations into Assamese,
  Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Nepali, Odiya, Punjabi, Sanskrit, Tamil, Telugu and Urdu.
- Prepared rows: 153,000 (10,200 per language).

## Row selection

`prepare.py` reproduces the original ncert-bench evaluation pipeline (see `resources_servers/ncert_bench/conversion.py`):

- `English` is the source columns, so the 2,491 Hindi-medium rows (including all Hindi-subject questions) are in
  Hindi under the `English` label. Language-subject questions (English and Hindi literature and grammar) are kept in
  every translation.
- A translated language drops a row when its question or solution translation is missing or `*#NA#*`; any language
  drops an empty question. None are dropped at this revision.
- Kept as in the source: 84 source ids that appear twice with identical content (the repeat gets task id
  `<language>/<id>~2`), 3 rows with an empty `solution`, and empty solution translations.

## Task contract

- Prompt (`benchmarks/prompts/eval/ncert_bench/default.yaml`): system `You are a helpful assistant.`, user = the
  question text, unchanged. No answer-format instruction. Rows are prepared (`prompt_source: prepared`).
- Harness: `simple_agent`, one model call (`max_steps: 1`), no tools.
- The reference answer is never shown to the policy.

## Scoring

- Judge: Gemma-4-31B-IT on vLLM (`resources_servers/ncert_bench/configs/ncert_bench_judge_model.yaml`), temperature
  0, max 16,384 tokens, JSON-schema output. Set `NCERT_JUDGE_BASE_URL` (and `NCERT_JUDGE_API_KEY` /
  `NCERT_JUDGE_MODEL` if needed).
- The judge sees the question in the row's language and the **source-language** solution (English, or Hindi on
  Hindi-medium rows), as in the original pipeline, and scores the answer 1-5 with a correctness-first rubric
  (`resources_servers/ncert_bench/prompts/judge.yaml`).
- Reward: 1.0 when the judge score is >= 4, else 0.0. Report accuracy per language
  (`by_language/<Language>/pass@1[avg-of-k]/accuracy`); `mean_judge_score` gives the 1-5 average.
- Judge failures are masked, not scored 0 (see the resources server README).

## Usage

```bash
# Private dataset: put hf_token in env.yaml or export HF_TOKEN.
gym eval prepare --benchmark ncert_bench
gym eval prepare --benchmark ncert_bench +prepare_script_args='{languages:[English,Hindi]}'   # a subset

export NCERT_JUDGE_BASE_URL=http://<judge-host>:<port>/v1
gym eval run --benchmark ncert_bench --model-type vllm_model \
    --split benchmark --limit 5 --num-repeats 1 --output results/ncert_bench_smoke.jsonl
```

## Limitations

- The translations are machine-generated and not reviewed; the dataset is expected to be cleaned and re-published,
  after which only the revision pin in `prepare.py` changes.
- 183 questions mention a figure or diagram but carry no image.
- Scores depend on the judge model; changing it, the rubric or `pass_threshold` makes results incomparable.
