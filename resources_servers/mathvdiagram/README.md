# MathVDiagram resources server

Scores a model's drawing of a mathematical diagram. The policy gets a "Draw ..." description of a MATH-Vision figure
and answers with TikZ, SVG or Python (matplotlib) code; the server compiles it in an isolated sandbox and compares
the image with the original figure. Used by [benchmarks/mathvdiagram](../../benchmarks/mathvdiagram/README.md).

## Measurement contract

`verify()` does three steps:

1. **Extraction** ([extraction.py](extraction.py), the authors' rules). Only the visible answer is used:
   `<think>` blocks are removed and reasoning text is never a fallback. The last fenced code block is the code and
   its language tag the format hint; without a fence the whole answer is the code. The format is the hint, else
   content heuristics, else `unknown`. An empty answer is a compile failure.
2. **Compilation** ([renderer.py](renderer.py) inside the [sandbox](sandbox_image/README.md)). The detected format
   is tried first, then the other compilers in the order TikZ, SVG, Python, each only if the code carries markers of
   its format (LaTeX/TikZ commands; an `<svg` tag; Python always). Without that rule pdflatex typesets any text,
   such as prose or Python that failed, as a page of text that would count as a compiled diagram.
   - TikZ: the authors' preamble is added when there is no `\documentclass`; pdflatex (60 s), pdftoppm at 300 DPI,
     first page (15 s).
   - SVG: CairoSVG, 800 px wide, height from the SVG's own aspect ratio (60 s). Code with no `<svg` tag is wrapped
     in the authors' 800x600 canvas; an SVG with an `<?xml` or `<!DOCTYPE` header is not wrapped.
   - Python (30 s): matplotlib's Agg backend; every figure save and `plt.show()` writes the output at 300 DPI with
     `bbox_inches='tight'`, PIL saves to a file name are redirected too, and if nothing was saved the current figure
     is saved if the program finishes normally. The exit status is ignored: a saved image counts.
   - Every compiler process: 8 GiB address-space limit. Hitting a time or memory limit is a compile failure.
3. **Scoring** ([metrics.py](metrics.py)): CLIP ViT-B/32 cosine (`openai/clip-vit-base-patch32` at
   `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`), DISTS (piq 0.8.0), Edge IoU and Edge F1 (Canny 50/150 at 512x512,
   3x3 dilation), plus edge precision and recall. Two corrections to the authors' preparation: transparency is
   composited onto white (the authors' `convert("RGB")` made it black), and the render is first resized to the
   reference image's size (LANCZOS); then DISTS resizes to 256x256, the edge metrics to 512x512, and CLIP centre-crops
   224x224, as the authors did.

`reward` = CLIP cosine similarity, rounded to 6 decimals and clamped to [0, 1]; 0 when nothing renders. Every metric
is in the rollout (`clip_sim`, `dists`, `edge_iou`, `edge_f1`, `edge_precision`, `edge_recall`; empty when nothing
rendered), with `compiled`, `detected_format`, `compiler`, `render_outcome` and the compile attempts.

`compute_metrics` reports, over unmasked rollouts:

- `compile_rate` (%);
- `<metric>`: the mean over compiled rollouts only (as in the paper), with `<metric>_ci95` (normal 95% CI half-width);
- `<metric>_all`: the mean over all rollouts with failures at the worst value (CLIP 0, DISTS 1, edge 0);
- the same under `common_subset/` (the paper's 1,068 figures all 11 models rendered), and compile rate and the four
  metrics `by_category/`, `by_level/` (MATH-Vision difficulty 1-5) and `by_format/` (detected format);
- `render_outcome/<outcome>_total`, `compiler/<compiler>_total`, and pass@k statistics of the reward.

### Grading path and failures

Grading path A: the score calculation (and the zero for an empty answer or a compile failure) runs inside
`observe_programmatic_grading`. There is no judge.

| Outcome | Reward | Masked |
| --- | --- | --- |
| Rendered and scored | CLIP | no |
| Empty answer, every compiler failed, or an output the host cannot decode | 0 | no |
| Sandbox gave no result (could not start, ran past its deadline, no valid `result.json`), after `inconclusive_verification_retries` (1) fresh retries | 0 | yes, `mathvdiagram:sandbox_failed` |
| Scorer raised | 0 | yes, `mathvdiagram:scoring_failed` |

### Time contract

There is no episode deadline in this server. Each compiler has its own limit (above). The whole sandbox run has a
deadline of the sum of the compiler limits plus 60 s (`RenderLimits.deadline_s`, 225 s by default), enforced by
`sandbox.render` on the event loop clock; past it the sandbox is killed and the row is masked. The policy call is
bounded by the run's `max_output_tokens`; `simple_agent.max_steps` is 1.

## Configuration

| Key | Default | Meaning |
| --- | --- | --- |
| `renderer_rootfs` | `${MATHVDIAGRAM_RENDERER_ROOTFS}` | the unpacked renderer image |
| `artifact_dir` | `${MATHVDIAGRAM_ARTIFACT_DIR,null}` | if set, each rollout's `code.*`, `output.png` and `render.json` (with compile logs) go to `<dir>/<image_id>/<id>/` |
| `render_concurrency`, `metrics_concurrency`, `torch_threads` | 4, 2, 4 | parallel sandboxes, parallel scorings, torch threads |
| `tikz_timeout_s`, `pdftoppm_timeout_s`, `svg_timeout_s`, `python_timeout_s` | 60, 15, 60, 30 | compiler limits |
| `memory_limit_gib`, `workspace_size_mib` | 8, 2048 | per compiler process; sandbox `/workspace` and `/tmp` |
| `run_preflight` | true | render one known-good answer per compiler in the sandbox at startup |

Memory: each sandbox can use up to `memory_limit_gib` per compiler process plus its two tmpfs mounts, so size the
job at roughly `render_concurrency x 12 GiB` for the worst case; typical renders use far less.

## Tests

```bash
gym env test --resources-server mathvdiagram
# The real sandbox and compilers (Linux, unprivileged user namespaces):
MATHVDIAGRAM_TEST_ROOTFS=/path/to/mathvdiagram-render-rootfs pytest resources_servers/mathvdiagram/tests/test_sandbox.py
```

`tests/authors_metrics.py` is the authors' exact image preparation; `test_metrics.py` checks it reproduces the
metrics stored in the Hugging Face dataset for four renders (`tests/fixtures/parity_rows.jsonl`, from
mathdiagrams/MathVisionBenchmark@1d70fe8, CC-BY-4.0) and that the corrected scorer fixes a transparent render.

## Provenance

`extraction.py`, the TikZ preamble and compiler calls in `renderer.py`, and `tests/authors_metrics.py` adapt
[diagram-ai/mathvdiagram](https://github.com/diagram-ai/mathvdiagram) at `778150d` (Apache-2.0):
`mathvdiagram/benchmark/generate.py` and `mathvdiagram/benchmark/evaluate.py`.
