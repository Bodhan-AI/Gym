# TutorEval-ClosedBook

The 370 TutorEval questions that can be understood without the textbook chapter, asked without it. This suits
short-context models. From *Language Models as Science Tutors* (Chevalier et al., 2024,
[arXiv:2402.11111](https://arxiv.org/abs/2402.11111)). Scored by the [`tutoreval`](../../resources_servers/tutoreval)
resources server. The main, open-book setting is [`tutoreval`](../tutoreval); see its README for full provenance.

## Provenance

- Source: Hugging Face dataset `princeton-nlp/TutorEval`, split `train`, pinned to revision
  `aafd8c96c506f11755c005842c893677b76f20ca`. No license is declared.
- Rows: the 370 questions with `closed_book: true` (as `generate.py --closedbook` selects them). Domains: math 159,
  computer science 100, physics 65, life sciences 26, environmental science 20. Task id
  `closed_book/<source row index>`, the same index as the question's open-book row.

## Task contract

- Prompt (`benchmarks/prompts/eval/tutoreval/closed_book.yaml`, verbatim from `closedbook_generation_template.txt`):
  one user message holding only the question. No system message.
- Sampling pinned in every row: `temperature: 0.6`, `max_output_tokens: 32768` (the paper: greedy, 800 tokens);
  change them per run with `--temperature` / `--max-output-tokens`.
- Harness: `simple_agent`, one model call, no tools.

## Scoring

- The judge uses the paper's closed-book rubric: question, key points and final answer, without the chapter.
- Reward = `correctness / 3`. Headline: `pass@1[avg-of-k]/correctness` (x 100 = the paper's ClosedBook score).
  Breakdowns as for `tutoreval` (`by_closed_book/` has only `yes` here).
- Judge: not chosen yet. Set `TUTOREVAL_JUDGE_BASE_URL` and `TUTOREVAL_JUDGE_MODEL`.

## Usage

```bash
gym eval prepare --benchmark tutoreval_closedbook
gym eval run --benchmark tutoreval_closedbook --model-type vllm_model \
    --split benchmark --limit 5 --num-repeats 1 --output results/tutoreval_closedbook_smoke.jsonl
```
