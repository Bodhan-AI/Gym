# NCERT-Bench-Vision

Free-form NCERT (CBSE classes 6-12) questions that come with one or more question images, in English and 14 Indian
languages, graded by a vision LLM judge against the textbook solution. Scored by the shared
[`ncert_bench`](../../resources_servers/ncert_bench) resources server; the text variant is
[`ncert_bench`](../ncert_bench).

## Provenance

- Source: private Hugging Face dataset `bodhan-ai/ncert-bench-vision`, config `all` (`all/train.parquet`), pinned
  to revision `f541ff48fdfabb919cd93e8391208425de6a11ab`. License: **not stated on the dataset card**.
- 646 source questions (no overlap with NCERT-Bench): Maths 243, Science 231, Chemistry 74, Physics 48, Biology 38,
  Computer Science 12; 637 with one image, 6 with two, 3 with four (661 images, 660 PNG and 1 JPEG).
- Languages: `English` plus the same 14 translations as NCERT-Bench. Prepared rows: 9,643 (English 646; a
  translated language drops the 0-8 questions whose translation is empty).

## Row selection and images

Same rules as [NCERT-Bench](../ncert_bench/README.md#row-selection). Images are the original bytes from the
dataset, base64-encoded as `input_image` parts after the question text (detail `auto`), so the prepared file is
about 3.1 GB. Question text is unchanged, including `[Image N]` tags (168 rows) and markdown image links to the
original web source (70 rows) where the source has them.

## Task contract and scoring

As for [NCERT-Bench](../ncert_bench/README.md#task-contract), except that both the policy and the judge must be
vision-capable: the judge receives the question images after the rubric text.

## Usage

```bash
gym eval prepare --benchmark ncert_bench_vision          # private dataset: hf_token or HF_TOKEN
export NCERT_JUDGE_BASE_URL=http://<judge-host>:<port>/v1
gym eval run --benchmark ncert_bench_vision --model-type vllm_model \
    --split benchmark --limit 5 --num-repeats 1 --output results/ncert_bench_vision_smoke.jsonl
```

## Known data issue

At this revision many translated questions do not match their source question: spot checks found translations of a
different question in about half of the flagged rows (for example, a "coordinates of C" question translated as an
"AB = PQ = XY" question in Hindi, Telugu and Tamil while Bengali is correct). The judge grades against the English
reference, so **translated-language scores at this revision are unreliable**; the English rows are unaffected. The
dataset is expected to be fixed and re-published, after which only the revision pin in `prepare.py` changes.
