# TutorBench, text samples

The 662 [TutorBench](../tutorbench/README.md) samples without an image, for text-only models: the 656 samples of
the text batches and the 6 samples of the multimodal batches whose student work is given as text. Source, license,
conversation layout, system prompts and rubrics are tutorbench's own; see its README.

| Task | Rows |
|---|---|
| `tutorbench/use_case_1/text` | 329 |
| `tutorbench/use_case_2/text` | 167 |
| `tutorbench/use_case_3/text` | 166 |

The paper reports text-only scores separately (for example gpt-oss-120b 56.01%, DeepSeek-R1 48.38%), so these
compare with its text column.

```bash
gym eval prepare --benchmark tutorbench_text
gym eval run --benchmark tutorbench_text --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served model> --model-api-key dummy \
    --output results/tutorbench_text/rollouts.jsonl
```
