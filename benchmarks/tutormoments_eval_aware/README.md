# Tutor Moments (1 tutor turn, evaluation-aware prompt)

[Tutor Moments](../tutormoments_plain/README.md) with the paper's **evaluation-aware** tutor prompt (the harness's
`scaffolding_rigor` mode, `prompts/tutor/scaffolding_rigor.txt` at `78a52ec`): it describes the trade-off between
scaffolding, over-scaffolding and pushing for rigor. Same 520 moments, input layout, 1-turn setting, pending 5-turn
setting and scoring plan as [`tutormoments_plain`](../tutormoments_plain/README.md); see its README.

Tasks: `tutormoments_eval_aware/scaffolding` (260) and `tutormoments_eval_aware/rigor` (260).

```bash
gym eval prepare --benchmark tutormoments_eval_aware
```
