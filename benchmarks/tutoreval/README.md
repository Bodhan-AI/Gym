# TutorEval

Free-form questions that students might ask about a science textbook chapter, written by 17 STEM researchers, with
the chapter in the prompt (open-book). An LLM judge grades each answer against expert key points. From *Language
Models as Science Tutors* (Chevalier et al., 2024, [arXiv:2402.11111](https://arxiv.org/abs/2402.11111)). Scored by
the [`tutoreval`](../../resources_servers/tutoreval) resources server. The setting without the chapter is
[`tutoreval_closedbook`](../tutoreval_closedbook).

## Provenance

- Source: Hugging Face dataset `princeton-nlp/TutorEval`, split `train` (`data/train-*.parquet`), pinned to revision
  `aafd8c96c506f11755c005842c893677b76f20ca`. The dataset card and the GitHub repository declare no license.
- Method: [princeton-nlp/LM-Science-Tutor@82c63dc](https://github.com/princeton-nlp/LM-Science-Tutor/tree/82c63dc719d13857468508adbd856c7be33840e1/tutoreval)
  (`generate.py`, `grade.py`, `get_results.py`) and the paper (Section 3, Appendix C).
- 834 English questions on 199 LibreTexts chapters (median about 1,500 words, longest about 6,100). Domains: math 362,
  computer science 205, physics 167, environmental science 53, life sciences 47. Tags: 370 closed-book, 307 answer in
  chapter, 114 misleading, 241 hard. A few counts differ slightly from the paper's Table 1 (physics 174, life
  sciences 40, misleading 113, answer in chapter 308). No images, no duplicates.
- Prepared rows: 834, task id `open_book/<source row index>`.

## Task contract

- Prompt (`benchmarks/prompts/eval/tutoreval/open_book.yaml`, verbatim from `generation_template.txt`): one user
  message, `Here is a passage from a textbook I am trying to understand: """<chapter>""" <question>`. No system
  message, as in the paper's runs of open models. Rows are prepared (`prompt_source: prepared`).
- Sampling pinned in every row: `temperature: 0.6`, `max_output_tokens: 32768`. Use `--temperature` and
  `--max-output-tokens` to change them for a run. The paper used greedy decoding and 800 new tokens. The larger budget
  leaves room for thinking models, but it makes scores not strictly comparable to the paper's leaderboard. Prompts
  reach about 10k tokens, so models need a context window of about 44k or more.
- Harness: `simple_agent`, one model call (`max_steps: 1`), no tools. The key points are never shown to the policy.

## Scoring

- The judge sees the chapter, the question, the key points and the final answer (`<think>` removed), and grades
  presentation and correctness 0-3 in half points with the paper's open-book rubric. See the resources server README.
- Reward = `correctness / 3`. Headline: `pass@1[avg-of-k]/correctness` (x 100 = the paper's TutorEval score).
  Secondary: `.../presentation`. Breakdowns: `by_domain/`, `by_difficulty/`, `by_misleading/yes` (the paper's
  "misleading" column), `by_answer_in_chapter/`, `by_closed_book/`.
- Judge: not chosen yet. Set `TUTOREVAL_JUDGE_BASE_URL` and `TUTOREVAL_JUDGE_MODEL`. Scores depend on the judge: the
  paper's GPT-4-Turbo-1106 is no longer available, so numbers are not directly comparable to the paper's.
- Judge failures are masked and can be re-judged; an empty final answer scores 0 without a judge call.

## Usage

```bash
gym eval prepare --benchmark tutoreval

export TUTOREVAL_JUDGE_BASE_URL=http://<judge-host>:<port>/v1
export TUTOREVAL_JUDGE_MODEL=<served-judge-model>
gym eval run --benchmark tutoreval --model-type vllm_model \
    --split benchmark --limit 5 --num-repeats 1 --output results/tutoreval_smoke.jsonl
```
