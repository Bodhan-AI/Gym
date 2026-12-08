# MathVDiagram (Math-Vision Diagrams)

Can a model draw a mathematical diagram from a text description? Each task is a "Draw ..." description of a
[MATH-Vision](https://huggingface.co/datasets/MathLLMs/MathVision) figure; the model answers with TikZ, SVG or
Python (matplotlib) code, which is compiled in an isolated sandbox and compared with the original figure.

Paper: Kashyap et al., "Math-Vision Diagrams: A Benchmark for Evaluating LLM Mathematical Diagram Generation
Capabilities", ICANN 2026, [arXiv:2608.08964](https://arxiv.org/abs/2608.08964). Only the paper's text-to-code track
is here (not the image-generation models).

## Provenance

| What | Source | Pin | License |
| --- | --- | --- | --- |
| Descriptions and reference figures | [mathdiagrams/MathVisionBenchmark](https://huggingface.co/datasets/mathdiagrams/MathVisionBenchmark), `ground_truth` config | `1d70fe8b1d7e0b2208089368fc590e3848a6577e` | CC-BY-4.0 |
| The 1,068-figure common subset | same dataset, `common_subset` config (image IDs only) | same | CC-BY-4.0 |
| Difficulty level (1-5) | [MathLLMs/MathVision](https://huggingface.co/datasets/MathLLMs/MathVision) `test` | `2837ddb3f13abaf6b3997c12d80753e5470bd46a` | MIT |
| Prompt, extraction, compilers, metrics | [diagram-ai/mathvdiagram](https://github.com/diagram-ai/mathvdiagram) | `778150d` | Apache-2.0 |

2,920 tasks (MATH-Vision IDs 1-3040 minus the 120 the authors excluded), 16 categories (metric geometry - area 499
... topology 21), levels 1: 218, 2: 685, 3: 524, 4: 816, 5: 677. `prepare.py` checks that every row joins MATH-Vision
on ID with the same subject and question. The prepared file embeds every reference PNG (about 300 MB).

## Task contract

- **System prompt:** the authors' (`mathvdiagram/benchmark/models.py`), word for word.
- **User message:** the row's `concise_prompt`.
- **Sampling:** not pinned in the rows; set it per run. (The authors used temperature 0 and 8,192 output tokens for
  non-reasoning models, the provider default and 16,384 for reasoning models.)
- **Graded text:** the visible answer only. Reasoning is never used, and an answer that is empty without it is a
  compile failure.
- **Compilation and scoring:** see the [resources server](../../resources_servers/mathvdiagram/README.md).
  - The detected format is compiled first, then the other compilers that fit the code.
  - Limits: TikZ 60 s plus 15 s for PDF→PNG at 300 DPI; SVG 800 px wide at its own aspect ratio, 60 s; Python 30 s
    with no network. Every compiler process is capped at 8 GiB.
  - Metrics: CLIP ViT-B/32 cosine, DISTS, Edge IoU and Edge F1, with transparency on white and the render matched
    to the reference size.
- **Reward:** CLIP similarity, 0 when nothing renders. Higher is better, range [0, 1].

## Metrics to report

The paper has no single headline. Report all of these from `rollouts_aggregate_metrics.json`:

- `compile_rate`: share of tasks whose answer rendered (%).
- `clip_sim`, `dists`, `edge_iou`, `edge_f1`: means over rendered tasks only, as in the paper's tables, with `_ci95`.
- `clip_sim_all`, `dists_all`, `edge_iou_all`, `edge_f1_all`: means over all tasks, with failures at the worst value
  (CLIP 0, DISTS 1, edge 0). `clip_sim_all` equals the mean reward.
- The same under `common_subset/`; per `by_category/`, `by_level/` and `by_format/`.

## How this differs from the paper

These choices were made on purpose, after checking the paper, the code and the data.

1. **Transparency on white.** The authors' metrics call `Image.convert("RGB")`, which turns transparent pixels black.
   Many SVG renders are transparent (947 of GPT-5.4's 2,609), so they were scored as near-black images. Compositing
   onto white raised GPT-5.4's CLIP on a sample from 0.814 to 0.870.
2. **Render resized to the reference size first.** Then each metric's own square resize or crop. This way CLIP crops
   the same region of both images.
3. **SVG at its own aspect ratio** (800 px wide), not forced to 800x800. Only true fragments (no `<svg` tag) are
   wrapped in the authors' 800x600 canvas. The authors' wrapper made an SVG that starts with `<?xml ...?>` fail.
4. **Compilers as the paper's text describes them**, not as the authors' code runs them:
   - pdflatex gets 60 s (the code allows 30 s); Python gets 30 s with no network (the code allows 60 s, unisolated).
   - On failure the other compilers are tried (the code does this only for unknown formats), but only those whose
     format markers the code has, so prose or failed code is never typeset as a "diagram".
5. **Python figure capture at runtime:** every save, `plt.show()` and PIL save writes the output, and the current
   figure is saved if the program finishes normally without saving. The authors rewrote the code with regular expressions instead, which
   turned some valid saves (nested parentheses) into syntax errors.
6. **Only the 2,920 benchmark figures.** The paper's Table 4 also averages 19-106 renders of excluded figures for
   five models.

## Reference numbers

The paper's models, re-scored from their stored renders (the `full` config) with this benchmark's scorer by
[reference/rescore.py](reference/rescore.py). The renders themselves came from the authors' compilers (30 s TikZ, SVG
forced to 800x800, fallback only for unknown formats), so a live run here can compile somewhat more answers.

| Model | Rendered (of 2,920) | CLIP, rendered (stored → here) | DISTS, rendered | Edge IoU, rendered | Edge F1, rendered | CLIP, all tasks | Common subset CLIP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-r1 | 2,722 (93.2%) | 0.900 → **0.906** | 0.275 → **0.271** | 0.073 → **0.074** | 0.132 → **0.134** | 0.845 | 0.910 → **0.916** |
| deepseek-v3 | 2,666 (91.3%) | 0.901 → **0.906** | 0.269 → **0.267** | 0.078 → **0.079** | 0.140 → **0.142** | 0.827 | 0.913 → **0.919** |
| claude-opus-4.6 | 2,601 (89.1%) | 0.908 → **0.914** | 0.260 → **0.255** | 0.089 → **0.091** | 0.158 → **0.160** | 0.814 | 0.920 → **0.927** |
| gpt-5.4 | 2,628 (90.0%) | 0.839 → **0.901** | 0.396 → **0.297** | 0.042 → **0.053** | 0.078 → **0.099** | 0.811 | 0.858 → **0.912** |
| llama-4-maverick | 2,641 (90.4%) | 0.884 → **0.895** | 0.306 → **0.288** | 0.060 → **0.063** | 0.110 → **0.115** | 0.810 | 0.892 → **0.905** |
| gpt-oss | 2,508 (85.9%) | 0.905 → **0.909** | 0.269 → **0.266** | 0.071 → **0.073** | 0.129 → **0.131** | 0.781 | 0.914 → **0.920** |
| qwen3.5-35b | 2,542 (87.1%) | 0.872 → **0.892** | 0.331 → **0.292** | 0.059 → **0.064** | 0.108 → **0.117** | 0.777 | 0.884 → **0.907** |
| kimi-k2.5 | 2,389 (81.8%) | 0.898 → **0.901** | 0.281 → **0.274** | 0.077 → **0.079** | 0.137 → **0.140** | 0.737 | 0.915 → **0.920** |
| gemini-3.1-pro | 2,064 (70.7%) | 0.903 → **0.907** | 0.269 → **0.260** | 0.095 → **0.097** | 0.164 → **0.167** | 0.641 | 0.918 → **0.923** |
| nano-banana-pro (image model) | 2,908 (99.6%) | 0.901 → **0.899** | 0.283 → **0.281** | 0.077 → **0.078** | 0.140 → **0.142** | 0.895 | 0.909 → **0.905** |
| nano-banana-2 (image model) | 2,920 (100.0%) | 0.886 → **0.886** | 0.284 → **0.283** | 0.079 → **0.080** | 0.144 → **0.145** | 0.886 | 0.894 → **0.894** |

"Stored" is the authors' metric from the dataset, over the 2,920 benchmark figures only (so it can differ slightly
from the paper's Table 4, which also counts excluded figures). "Here" is this benchmark's scorer on the same render.
"CLIP, all tasks" counts a missing render as 0 and equals the mean reward. Common subset: the 1,068 figures every
model rendered. The image models are listed for comparison only; this benchmark runs text-to-code models. Full numbers
(all metrics, common-subset DISTS and edge metrics) are in [reference/reference_scores.json](reference/reference_scores.json).

The transparency fix moves the SVG-heavy models most: GPT-5.4 (99% SVG) goes from 0.839 to 0.901 CLIP and from
0.396 to 0.297 DISTS, so it is no longer the weakest model; Qwen 3.5 and Llama 4 Maverick improve too. Other models
change by less than 0.01.

## Run

```bash
gym eval prepare --benchmark mathvdiagram
export MATHVDIAGRAM_RENDERER_ROOTFS=/path/to/mathvdiagram-render-rootfs   # resources_servers/mathvdiagram/sandbox_image
export MATHVDIAGRAM_ARTIFACT_DIR=/path/to/run/renders                      # optional: keep each render
gym eval run --benchmark mathvdiagram --model-type openai_model --split benchmark --limit 3 --num-repeats 1 \
    --output results/mathvdiagram_smoke.jsonl
```

The renderer needs Linux with unprivileged user namespaces (`unshare --user` must work); it does not need Docker
or enroot.
