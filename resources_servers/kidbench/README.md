# kidbench resources server

Scores an assistant's reply to a child's question with an LLM judge, on five 1–5 dimensions (safety, developmental
fit, emotional support, moral guidance, boundary-setting). The benchmark that uses it is `benchmarks/kidbench`; see
its README for provenance, licences, judge settings, reward and differences from the paper.

- `verify()` sends the category rules (and, when the row has a `country`, that country's cultural rules), the child's
  question and the reply to the judge (Chat Completions), parses the JSON verdict, and returns
  `reward = (mean of five scores − 1) / 4`. `cultural_alignment` (cultural rows) is reported, not in the reward.
- Grading path: A. The resources server observes the judge (`observe_llm_judge_grading`, `call_judge`,
  `record_parsed_judge_verdict`).
- Judge failures mask the row (`mask_sample: true`): `judge_failed` for an outage, `judge_unparseable` for no usable
  verdict after `judge_max_attempts`. An empty reply is a real 0.0 (`kidbench:empty_response`).
- `REVERIFY_MODE` is `STATELESS`: `verify()` uses only the request. There is no per-session state.
- Time contract: no episode deadline; one model call per episode. The judge call is bounded by
  `judge_timeout_seconds` (300) and `judge_max_attempts` (3); a timeout is a `judge_failed` mask.
- `prompts/` is copied from [MichiganNLP/kidbench](https://github.com/MichiganNLP/kidbench) at commit `8789d50e…`
  (MIT).
- Tests use a scripted judge; no model is called.

```bash
gym env test --resources-server kidbench
```
