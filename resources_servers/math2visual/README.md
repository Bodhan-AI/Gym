# Math2Visual resources server

Scores [Math2Visual](https://aclanthology.org/2025.findings-acl.586/) (Wang et al., *Generating Pedagogically
Meaningful Visuals for Math Word Problems*, Findings of ACL 2025). The policy reads a Grade 1-3 math word problem and
writes the paper's **visual language** (VL), a tree such as

```text
addition(container1[entity_name: apple, entity_type: apple, entity_quantity: 9, container_name: Marin, ...],
         container2[...], result_container[...])
```

Benchmarks: [`math2visual_expr`](../../benchmarks/math2visual_expr) (the prompt includes the solution expression) and
[`math2visual_noexpr`](../../benchmarks/math2visual_noexpr) (it does not). Data, prompt and provenance are described
in the benchmark READMEs; this page covers scoring.

## What one rollout is scored on

Every rollout is scored on **structure**. When a grader model is configured (`config_grader`), the same rollout is
also scored on its **rendered visual**. The reward is always Logic Match (c).

### Structure (programmatic, grading path A: `observe_programmatic_grading`)

1. **Extraction and parsing** (`vl_parse.py`). The leniency of the authors' `parse_dsl` is kept, with these fixes:
   - `<think>` blocks and code fences are dropped.
   - The expression is taken after the **last** `visual_language:` marker (case-insensitive; `visual language:` and
     markdown bold also count). Without a marker the answer is unparseable, as in the authors' `extract_visual_language`.
   - Text after the closing parenthesis and `<...>` around the expression are dropped.
   - `comparison` may be nested.
   - Attributes split only at commas that start a new `key:`, so `1,000` and `Bob, Mary, and Sue` stay intact.
   - `result_entity[...]` counts as a result.
   - A non-numeric quantity is kept as text and compared as written, never silently turned into 0.0.

   Every gold VL in the dataset parses, including the 7 with unbalanced brackets.
2. **Logic Match** (`vl_metrics.py`). The paper says "operations and quantities exactly match" but released no scoring
   code. Three readings are computed, all ignoring result containers:

   | Metric | Reading |
   |---|---|
   | `lm_multiset` (a) | The multisets of operation names are equal, and the input quantities pair one-to-one with the gold. |
   | `lm_ordered` (b) | Same tree shape and operation at every node; equal quantity at every aligned input. |
   | **`lm_commutative` (c) = reward** | As (b), but the inputs of `addition`/`multiplication` may come in any order. Regrouping ((a+b)+c vs a+(b+c)) is a different shape and fails. |

   Quantities are compared with **math-verify 0.8.0** (`parse` + `verify`), so `9.0`, `$9`, `5 cents` (= 5), `1/2`
   (= 0.5), `0.1+0.2` and `12 r2` count as equal to the bare number, while `nine` does not. Identical strings are
   equal without a call. The comparisons run in a forked child with a deadline
   (`quantity_check_timeout_seconds`, and `math_verify_timeout_seconds` per pair). A timeout counts as unequal and is
   reported (`quantity_check`, `quantity_check_timeouts`, `quantity_check_timeout_total`).
3. **Tree edit distance**: Zhang-Shasha (`zss`), with unit costs. Containers are labelled by attributes normalised to
   lowercase with whitespace collapsed; quantities in canonical numeric form.

   | Metric | Container label | Result containers |
   |---|---|---|
   | `ed` (headline) | all 7 attributes | left out |
   | `ed_type_quantity` | entity_type + entity_quantity | left out |
   | `ed_with_result` | all 7 attributes | last child of their operation |

   `*_all` averages count an unparseable answer as the size of the gold tree (insert everything). `*_parsed`
   averages cover parsed answers only. `parse_rate` is reported alongside.

### Visual (grader model, grading path A: `observe_llm_judge_grading` + `call_judge`)

1. **Render.** The parsed VL is drawn with the authors' **Formal** renderer, rasterised on white with `resvg-py`, and
   downscaled to `grader_image_max_side`. The renderer is vendored in `renderer/formal.py` from
   `eth-lre/math2visual@8c42a2c`, Apache-2.0 per its README; see `renderer/NOTICE`. Fixes to the vendored copy:
   - The icon-name fallback (plural/singular, hyphen, fuzzy match) referenced `inflect`, `difflib` and a cache it
     never defined. Any icon name not in the set therefore failed the whole visual; it now works.
   - When nothing matches, a labelled grey placeholder icon is drawn.
   - Output is returned rather than written and displayed.

   Rendering runs in a forked child with `render_timeout_seconds` and SVG size/pixel caps. Exceeding a cap is a
   render failure (`render_failure`: `render_failed`, `too_large`, `raster_failed`, `render_timeout`,
   `render_crashed`, `render_error`). All 1,268 gold VLs render through this path at the gold PNG's exact size, with a
   median pixel difference of 1.7/255.
2. **Icons.** The renderer needs the authors' 1,549 icons (`svg_dataset/`). They are not redistributed:
   `setup_icons.py` downloads the pinned repository archive (about 47 MB) on first server start into
   `resources_servers/math2visual/.icons/` (gitignored) and checks a content digest. For offline nodes, point
   `icons_dir` at a verified copy and set `icons_auto_download: false`.
3. **Grade.** One user message goes to the grader: the problem text, the dataset's gold Formal PNG (REFERENCE) and the
   rendered candidate (CANDIDATE), then the rubric (`prompts/grader.yaml`):
   - the paper's four Section 3.7 criteria (Accuracy, Completeness, Clarity, Cognitive Load Optimization), each
     scored 1-5 with this port's 1/3/5 anchors;
   - the five Table 3 error types as true/false flags.

   The reply is JSON (`response_format` json_schema when `judge_structured_output`). The paper used human raters,
   so these scores have no published reference.
4. **Score.** `visual_score = (mean of the 4 criteria - 1) / 4`, in [0, 1]. Two averages are reported:
   - `visual_score` / `visual_score_all`: every row, with parse and render failures as 0 and no grader call;
   - `visual_score_rendered`: rendered rows only.

   Also reported: `render_rate`, `<criterion>_rendered` (mean, 1-5) and `<flag>_rate` (%).

### Failure handling

| Event | Outcome |
|---|---|
| Wrong, unparseable or empty answer | Unmasked 0 (`parse_failure`: `empty_response`, `no_marker`, `no_expression`, `bad_container`, `bad_operation`, `too_large`, `too_deep`) |
| Quantity check timeout/crash | Counted as unequal (so usually reward 0), flagged; not masked |
| Render failure | `visual_score` 0, no grader call; reward unaffected |
| Grader unreachable | `judge_failed`, `mask_sample` (base class `judge_failsafe`); re-judged from the saved answer on recovery |
| Grader reply never parses (`judge_parse_attempts`) | `judge_unparseable`, `mask_sample` |

With the grader on, a masked row leaves **all** aggregates, Logic Match included, until it is re-judged.

**Time contract.** No episode deadline: `simple_agent` makes one model call (`max_steps: 1`); the model call is
bounded by the run's output-token limit. Verification bounds: `quantity_check_timeout_seconds` (default 60 s) and
`render_timeout_seconds` (default 120 s), each enforced by `isolation.run_in_child` on the event loop's clock. When
either expires the child is killed: the quantity check then counts the row's quantities as unequal, and the render
is reported as `render_timeout`. Grader calls use `call_judge`'s retry policy.

## Metrics (`compute_metrics`)

- `pass@1[avg-of-k]/accuracy` is Logic Match (c), the headline; `.../lm_multiset` and `.../lm_ordered` are the other
  two readings.
- `ed_all`, `ed_parsed`, `ed_type_quantity_*`, `ed_with_result_*`, `parse_rate`.
- With the grader: `pass@1[avg-of-k]/visual_score` (all rows), `.../visual_score_rendered`, `render_rate`,
  criteria means and error-flag rates.
- Breakdowns `by_<key>/<value>/...` for `grade`, `top_operation`, `num_operations` (1/2/3+) and `solution_type`
  (ASDiv): pass@k metrics, `ed_all` and `count`.
- Counters: `parse_failure/<kind>_total`, `render_failure/<kind>_total`, `quantity_check_timeout_total`.

Masked rollouts are left out.

## Configuration

See `configs/math2visual.yaml` for all fields with their defaults. The grader model is defined in
`configs/math2visual_judge_model.yaml` and set with `MATH2VISUAL_JUDGE_BASE_URL`, `MATH2VISUAL_JUDGE_MODEL` and
optionally `MATH2VISUAL_JUDGE_API_KEY`. It must be vision-capable, and it runs at temperature 0.

## Tests

```bash
gym env test --resources-server math2visual
```

96 tests. The rendering tests download the icon set once (they skip when offline). Coverage is 95% overall: 99-100%
for `app`, `vl_parse`, `vl_metrics`, `render` and `conversion`, and 88% for the vendored renderer.
`isolation.py`'s child body runs in forked processes, which coverage does not follow.
