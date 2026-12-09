# MathDial

MathDial tutor response generation, from Macina et al., "MathDial: A Dialogue Tutoring Dataset with Rich
Pedagogical Properties Grounded in Math Reasoning Problems" (Findings of EMNLP 2023), Table 3: write the next teacher
turn of a real tutoring dialogue, compared with the turn the teacher wrote.

- **Source:** Hugging Face [`eth-nlped/mathdial`](https://huggingface.co/datasets/eth-nlped/mathdial) at revision
  `acc3878459e0bd8c04ab840056572f0b8b1abe1f`, test split (599 dialogues; identical to the GitHub `data/test.jsonl`)
- **License:** CC-BY-4.0
- **Rows:** 3,686, one per teacher turn with text: `mathdial/seen` 2,192 (problem also in train), `mathdial/unseen`
  1,494. Seen/unseen is by problem id; 358 of the 599 dialogues are seen (the paper's "around 60%").

## No simulated student

The paper has two evaluations. Table 3, used here, runs offline on the dataset: "T is moved throughout the dialogue to
evaluate each intermediate teacher turn", with the real dialogue as context. The interactive evaluation (Success@k,
Telling@k) needs an LLM student and is not part of this benchmark.

## Targets and context

Every teacher turn is a target, including the first turn of each dialogue (599 rows, no history) and the last; the
paper says "each intermediate teacher turn" and does not say whether the first is included. 13 teacher segments hold
only a move tag and no text; they are neither targets nor history. The history is the dialogue before the target:
teacher turns as `assistant`, student turns as `user`, as the authors' interactive code maps them. Consecutive teacher
turns (96 pairs) are joined into one assistant message with a newline, because Gym concatenates consecutive assistant
messages without a separator. The teacher-move tags ("(focus)", "(probing)", "(telling)", "(generic)") are removed
from the history and the reference; each row keeps its tag as `teacher_move`. No dialogue needs truncation.

## Prompt

The paper never prints the Table 3 prompt. Appendix F (the human-evaluation protocol) says the ChatGPT prompt "is the
same as in the interactive tutoring scenario (Section E) with an additional section containing student solution";
this benchmark takes that as the Table 3 prompt. The system message is the Appendix E prompt as printed (line
breaks only where the paper marks `\n`), with the added section written as a line `Student solution: <solution>`
after the correct solution, labelled like the paper's own student prompt (Appendix C.1). Its wording and place are
this benchmark's choice.

The authors' code (`interactivetutoring/teachers.py`, `utils.py`) differs: its teacher prompt reads "polite, helpful,
professional, on topic, and factually correct", puts the solution on its own line, and calls gpt-3.5-turbo at
temperature 0 with 512 tokens and stop strings "Student:" / "student:". The rows carry those stop strings, which the
verifier applies to the answer after the thinking is removed.

Run settings. Our runs (`edullm-evals/startjob.sh`): thinking on, each model card's sampling (temperature 1.0,
top_p 0.95), up to 65,536 output tokens, 1 repeat. The paper does not state its Table 3 decoding.

## Metrics

The paper released no code for Table 3, but cites the work of its co-author Daheim for its metrics and uses the same
BERTScore model; that metric code (github.com/ndaheim/faithful-dialogue, `recipe/ukp/huggingface/evaluation.py` at
commit `093b14759f9d1a549c39593236d4f5763c2df446`) is followed:

- `sbleu`: sacreBLEU corpus BLEU of the generated turns against the reference turns (`BLEU().corpus_score`), / 100.
- `kf1`: knowledge F1 against the math problem, on spaCy `en_core_web_sm` tokens, lowercased, without stop words
  and punctuation, averaged over turns. The paper's "(uT+1, MWP)" column: the knowledge is the problem text only.

Both are reported per task and for `mathdial/all` (the paper's main column). BERTScore (`deberta-large-mnli`) and
Uptake need extra models and are not computed; the generated turns are kept for them. The row reward is the
sentence BLEU (`sbleu_sentence`), which is not a paper metric.

Table 3, ChatGPT zero-shot: sBLEU 2.2, BERTScore 47.7, KF1 22.6, BERTScore against the problem 50.3, Uptake 92.7;
seen 2.1 / 22.8 and unseen 2.3 / 22.2 (sBLEU / KF1).

## Prepare and run

```bash
gym eval prepare --benchmark mathdial
gym eval run --benchmark mathdial --model-type vllm_model --split benchmark \
    --model-url http://localhost:8000/v1 --model <served model> --model-api-key dummy \
    --output results/mathdial/rollouts.jsonl
```

The verifier is the shared [`tutor_reply`](../../resources_servers/tutor_reply/README.md).
