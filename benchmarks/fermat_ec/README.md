# FERMAT Error Correction (fermat_ec)

Given a photo of a handwritten math solution, rewrite the complete corrected answer in LaTeX, or answer `NA` when there is no error. The policy answers `**Reasoning:** ... **Corrected Answer LaTeX:** ...`. This is the paper's EC strategy (Fig. 26). From *Can Vision-Language Models Evaluate Handwritten Math?* (Nath et al., 2025,
[arXiv:2501.07244](https://arxiv.org/abs/2501.07244)). Scored by the [`fermat`](../../resources_servers/fermat)
resources server. The other FERMAT tasks: [`fermat_ed`](../fermat_ed), [`fermat_el`](../fermat_el). The policy must be vision-capable.

## Provenance

- Source: Hugging Face dataset `ai4bharat/FERMAT`, split `train` (`data/train-*.parquet`), pinned to revision
  `80ff9934c38615bb8d3a33c24252db02e21774f0`. License: CC-BY-4.0 (dataset card). Gated: accept the terms on the
  dataset page and set `hf_token` (or `HF_TOKEN`).
- Method: [AI4Bharat/FERMAT@ec1d8ac](https://github.com/AI4Bharat/FERMAT/tree/ec1d8ac) (MIT License; `config.yaml`,
  `steps/Step_*.py`) and the paper (Sections 4-5, Appendix C and F). The repository has no grader or metric code.
- 2,244 photos of handwritten solutions (PNG, median about 2 MB, up to 7 MB / 7.8 MP; 47 annotator ids, paper: 43) of 532 grade
  7-12 problems. `has_error`: 1,904 true, 340 false (the superficial perturbations 5.1 variable rename, 5.2 step
  omission, 5.3 irrelevant info). Error axes: CO 611, CP 609, NO 255, PR 429, SU 340; the 22 perturbation counts
  match the paper's Table 2. Domains: alg 668, art 477, apt 380 (MCQs with explanations), clc 276, mgm 234, pst 108,
  trg 101. 219 hard-to-read handwriting, 691 poor image quality, 186 rotated images (149 left, 32 right, 5 upside
  down).
- Differences from the paper's description: 532 distinct problems (paper: 609) and 380 MCQs (paper: 430); domain
  counts differ slightly from Table 1.
- Known data issue, kept as published: 6 rows have `has_error: true` but a perturbed answer identical to the gold
  answer (`img_136_pert_2.5`, `img_374_pert_3.3`, `img_564_pert_3.3`, `img_173_pert_4.3`, `img_564_pert_4.5`,
  `img_564_pert_1.5`). The handwritten image may or may not show an error.
- Prepared rows: 2,244, task id `ec/<new_custom_id>`. Each row embeds its original image bytes (not rotated or
  resized) as a base64 data URL, so the prepared file is about 6.4 GB.

## Task contract

- Prompt (`benchmarks/prompts/eval/fermat/ec.yaml`): the authors' system and user prompt for experiment
  "3.1" in `config.yaml`, exactly as their code sends it after `yaml.safe_load`. The user turn is the
  text followed by the handwritten image (`input_image`, `detail: auto`), as in the authors' code. Rows are prepared
  (`prompt_source: prepared`).
- Sampling is not pinned in the rows: set `--temperature` / `--max-output-tokens` for the run. The paper used
  temperature 0 and 1,024 output tokens, which truncates thinking models.
- Harness: `simple_agent`, one model call (`max_steps: 1`), no tools. Answer text, gold solution and perturbation
  explanation are never shown to the policy.

## Scoring

- A grader model (not the model under test) applies the paper's rubric (Fig. 32 for erroneous solutions, Fig. 31 for
  superficial ones) against the gold solution, sees the handwritten image, and returns 0/1 = the reward. See the
  [`fermat`](../../resources_servers/fermat) README for the rubric, parsing and masking.
- Deviation from the paper: on an erroneous solution, a `Corrected Answer LaTeX` of `NA` scores 0 without a grader call,
  whatever the reasoning says (the paper's rubric lets the grader award 1 when the reasoning covers the error).
  Graders used that clause to overrule the dataset's error label, so this rule makes scores stricter than the
  paper's protocol. `ec/predicted_no_error_total` counts `NA` predictions.
- Headline: `ec/pass@1[avg-of-k]/accuracy` (the paper's EC accuracy). Paper reference (Table 3, EC, GPT-4o grader):
  Gemini-1.5-Pro 0.76, Gemini-1.5-Flash 0.70, GPT-4o 0.66, GPT-4o-mini 0.56. Scores are only comparable with a
  similar grader.
- Set `FERMAT_JUDGE_BASE_URL` and `FERMAT_JUDGE_MODEL` (vision-capable, OpenAI-compatible) before running.

```bash
gym eval prepare --benchmark fermat_ec
```
