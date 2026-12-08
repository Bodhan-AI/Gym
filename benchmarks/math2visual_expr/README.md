# Math2Visual, prompt WITH the solution expression (math2visual_expr)

Given a Grade 1-3 math word problem, write the paper's **visual language** (VL): a tree of operations over
containers of entities that the authors' renderer turns into a pedagogical visual. From *Generating Pedagogically
Meaningful Visuals for Math Word Problems* (Wang et al., Findings of ACL 2025,
[paper](https://aclanthology.org/2025.findings-acl.586.pdf)). The paper reports both prompt conditions; the other one
is [`math2visual_noexpr`](../math2visual_noexpr). Scored by the [`math2visual`](../../resources_servers/math2visual)
resources server. Text in, text out.

## Provenance

- **Data**: Hugging Face dataset
  `junling24/Math2Visual-Generating_Pedagogically_Meaningful_Visuals_for_Math_Word_Problems`, pinned to revision
  `8d3f56415e651bb44da01d515df72975da5c23d1`.
  - Files used: `final_annotated_visual_language_dataset_updated.csv` (1,268 ASDiv Grade 1-3 problems with gold VL)
    and `formal_visual_png.zip` (the gold Formal visuals, the grader's reference).
  - License: CC-BY-4.0 (dataset card). However, the paper's Appendix I.2 "Terms of Use" says the code and datasets
    "shall not be used for commercial purposes without prior written consent from the authors". Check with the
    authors before any commercial use.
- **Method**: [eth-lre/math2visual@8c42a2c](https://github.com/eth-lre/math2visual/tree/8c42a2c88e8341987a1d7d1c53d451b34ec588d4).
  The README states Apache-2.0, but the repository has no LICENSE file.
  - Files used: `generate_visual_language_with_gpt.py` (prompt), `generate_visual_formal.py` (renderer, vendored)
    and `svg_dataset/` (icons, downloaded at server start).
  - No evaluation code was released (`evaluation/` is gitignored), and neither was the paper's 257-row test split.
- **Rows**: the dataset has no split. All 1,268 rows are used except the **34 rows whose problems are worked examples
  in the authors' prompt** (the prompt has 35 examples; 34 are dataset rows). That leaves **1,234 rows**, with task
  id `expr/<ID>`.
  - Grade: 1 = 189, 2 = 297, 3 = 748.
  - Top operation: subtraction 445, addition 402, multiplication 211, division 132, surplus 32, comparison 12.
  - Operations per gold VL: 1 = 880, 2 = 316, 3+ = 38. There are 33 ASDiv solution types.
  - Each row embeds its gold Formal PNG (median about 16 KB), so the file is about 82 MB.
- **Known gold-annotation issues**, kept as published and listed in `verifier_metadata.gold_defects`:
  - 7 rows with unbalanced brackets (0011, 0016, 0154, 0243, 0400, 1280, 2097);
  - 5 rows with no top-level result container (0016, 0202, 0400, 1280, 2097);
  - 12 rows with an empty result quantity.

  Separately, 17 rows have a top-level result quantity that differs from the dataset's `Answer`, some only by unit
  (e.g. 0.45 dollars vs 45 cents): 0031, 0032, 0038, 0040, 0080, 0130, 0194, 0209, 0214, 0486, 0692, 0693, 0741,
  0742, 0744, 2219, 2247.

  None of these change the input logic, and Logic Match ignores result containers. Only `ed_with_result` sees them.
  Every gold VL parses, matches itself (reward 1, all edit distances 0) and renders.

## Task contract

- **Prompt** (`benchmarks/prompts/eval/math2visual/expr.yaml`): exactly what the authors' `generate_prompt` returns,
  sent as a single user message with no system prompt, as their code does. This was checked character for character
  on all 1,268 rows. It has 35 worked examples and asks for the answer to end with
  `visual_language:<the visual language result>`. The prompt ends with `Question: <problem>` and `Formula: <expression>` (the dataset's `Formula`, e.g. `7+2=9`), exactly as the authors' code does when a formula is given.
- **Sampling** is not pinned in the rows: set `--temperature` / `--max-output-tokens` for the run. The authors
  called the OpenAI API with defaults (o3-mini by default).
- **Harness**: `simple_agent`, one model call (`max_steps: 1`), no tools. The policy never sees the gold VL or
  image.

## Scoring

The full definitions are in the [resources server README](../../resources_servers/math2visual/README.md).

- **Reward = Logic Match (c)**: same tree and operations as the gold, inputs of addition/multiplication in any
  order, and every input quantity equal under math-verify.
- **Also reported**:
  - Logic Match (a) (multisets) and (b) (strict order);
  - Zhang-Shasha tree edit distance in three variants, each averaged over all rows (`*_all`, unparseable = gold
    tree size) and over parsed rows (`*_parsed`);
  - parse rate.
- **Rendered-visual track** (`--benchmark math2visual_expr/config_grader`): the parsed VL is drawn with the authors'
  Formal renderer, and a configurable vision grader model scores it against the gold visual.
  - Scores: the paper's four criteria (1-5) and five error flags. `visual_score` (0-1) is reported over all rows and
    over rendered rows only.
  - The paper rated visuals with humans, so this track has no published reference number.
  - Grader outages and unparseable verdicts mask the row.
- **Breakdowns**: grade, top operation, number of operations (1/2/3+) and ASDiv solution type.

### Comparability with the paper

The paper reports Logic Match and tree edit distance on an unreleased 257-row test split, with unreleased scoring
code. Here they are computed on 1,234 rows, with the readings above chosen for this port. Treat the paper's Table 1
numbers as indicative, not as a reproduction target. For example, o3-mini reaches 96.89% LM and 2.82 ED with the
expression.

## Running

```bash
gym eval prepare --benchmark math2visual_expr                 # structure only
gym eval prepare --benchmark math2visual_expr/config_grader   # same rows; the run also needs the grader:
export MATH2VISUAL_JUDGE_BASE_URL=http://<host>:<port>/v1 MATH2VISUAL_JUDGE_MODEL=<vision model>
```

Status: `verified: false`. No reference model run has been done yet.
