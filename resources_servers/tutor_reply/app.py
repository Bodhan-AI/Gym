# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verifier for tutoring benchmarks whose answer is free text: a reply, a solution or a list of questions.

The answer is the assistant message with any thinking removed, then stripped and cut at the earliest of the row's
`stop` strings. The stop strings are never sent to the model (they would fire inside the reasoning); applying them
here is what the MathTutorBench harness does for thinking models (`truncate_at_stop`). With thinking off it differs
from a server-side stop in one case: an answer that starts with a stop string (e.g. a leading blank line) is
stripped first here, while a server-side stop would return an empty answer.

Each row names a `score_mode`:
- `none`          Generation only. The answer is kept for a judge or reward model run later
                  (`gym eval reverify`); the reward is 0 and the metrics report only answer statistics.
- `last_number`   MathTutorBench problem solving: the last number in the answer (`-?\\d*\\.?\\d+`) equals the gold
                  number (within 1e-6).
- `final_answer`  MathTutorBench mistake correction: the number after "Final Answer:" (case-sensitive), else
                  the last number, equals the gold number.
- `yes_no`        MathTutorBench solution correctness: "yes" anywhere in the lowercased answer is "Yes",
                  else "no" anywhere is "No", else "Yes".
- `first_int`     MathTutorBench mistake location: the first integer in the answer, 0 if none.
- `socratic_bleu` MathTutorBench Socratic questioning: the best sacreBLEU sentence score of any answer line
                  against all reference questions, divided by 100.
- `reference_overlap` MathDial next-turn generation, as the metric code of the paper's co-author
                  (github.com/ndaheim/faithful-dialogue, recipe/ukp/huggingface/evaluation.py at 093b1475):
                  `sbleu`, sacreBLEU corpus BLEU of the answers against the reference turns (`references[0]`),
                  computed per task in `compute_metrics`, / 100; and `kf1`, token F1 against the grounding
                  `knowledge` on spaCy `en_core_web_sm` tokens, lowercased, stop words and punctuation removed,
                  averaged over rows. The row reward is the sentence BLEU (`sbleu_sentence`), which is not a paper
                  metric.
Number and label modes follow the harness's own parsing (tasks/*.py at the pinned MathTutorBench commit),
including its quirks: "1,200" reads as 200, and "know" counts as "no".
"""

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, ClassVar, Literal

import sacrebleu
from pydantic import ConfigDict

from nemo_gym.server_runtime.base_resources_server import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture


ScoreMode = Literal["none", "last_number", "final_answer", "yes_no", "first_int", "socratic_bleu", "reference_overlap"]


class TutorReplyResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class TutorReplyVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    task: str
    score_mode: ScoreMode
    expected_answer: str | None = None
    references: list[str] | None = None
    # reference_overlap only: the grounding text the knowledge F1 is measured against.
    knowledge: str | None = None
    stop: list[str] | None = None


class TutorReplyVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    answer: str
    extracted_answer: str | None = None
    # Per-row scores this verifier computed; compute_metrics averages each one per task.
    scores: dict[str, float]


_THINK_BLOCK = re.compile(r"<(think|thinking)>.*?</\1>", re.S | re.I)
_NUMBER = re.compile(r"-?\d*\.?\d+")
_FINAL_ANSWER = re.compile(r"Final Answer:\s*\$?([-,\d]*\.?\d+)")
_DOLLAR_NUMBER = re.compile(r"\$?([-,\d]*\.?\d+)")
_INT = re.compile(r"\d+")


def answer_text(body: BaseVerifyRequest) -> str:
    """The assistant message text with thinking removed (reasoning items are not messages, so they are skipped)."""
    texts: list[str] = []
    for item in body.response.output:
        if getattr(item, "type", None) == "message" and getattr(item, "role", None) == "assistant":
            content = getattr(item, "content", None)
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                texts.extend(c.text for c in content if isinstance(getattr(c, "text", None), str))
    text = _THINK_BLOCK.sub("", "\n".join(texts))
    # An unclosed think block from a reasoning parser that did not split it: keep what follows it.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def truncate_at_stop(text: str, stop: list[str] | None) -> str:
    """MathTutorBench `truncate_at_stop`: cut at the earliest stop string, then strip."""
    if not text or not stop:
        return text
    cut = len(text)
    for s in stop:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut].strip()


def _float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return None


def parse_last_number(text: str) -> str | None:
    """tasks/gsm8k.py `parse_response`."""
    numbers = _NUMBER.findall(text)
    return numbers[-1] if numbers else None


def parse_final_answer(text: str) -> str | None:
    """tasks/mistake_correction.py `parse_response`: "Final Answer:" number, else the last number."""
    m = _FINAL_ANSWER.search(text)
    if m:
        return m.group(1)
    numbers = _DOLLAR_NUMBER.findall(text)
    return numbers[-1] if numbers else None


def parse_yes_no(text: str) -> str:
    """tasks/solution_correctness.py `parse_response`: substring tests, defaulting to "Yes" (incorrect)."""
    lowered = text.strip().lower()
    if "yes" in lowered:
        return "Yes"
    if "no" in lowered:
        return "No"
    return "Yes"


def parse_first_int(text: str) -> str:
    """tasks/mistake_location.py `parse_response`."""
    m = _INT.search(text)
    return str(int(m.group())) if m else "0"


def socratic_bleu(text: str, references: list[str]) -> float:
    """tasks/socratic_questioning.py: best sentence BLEU of any answer line against all references, / 100."""
    lines = [line.strip() for line in text.split("\n")]
    return max(sacrebleu.sentence_bleu(line, references).score for line in lines) / 100.0


_NLP: Any = None


def spacy_tokens(text: str) -> list[str]:
    """faithful-dialogue `get_tokens`: spaCy en_core_web_sm tokens, lowercased, without stop words or punctuation."""
    global _NLP
    if _NLP is None:
        import spacy

        _NLP = spacy.load("en_core_web_sm")
    return [tok.text.lower() for tok in _NLP(text) if not tok.is_stop and not tok.is_punct]


def knowledge_f1(prediction: str, knowledge: str) -> float:
    """faithful-dialogue `f1_score` (symmetric token F1; 0 when nothing is shared)."""
    pred, ref = spacy_tokens(prediction), spacy_tokens(knowledge)
    common = sum((Counter(pred) & Counter(ref)).values())
    if not common:
        return 0.0
    return _f1(common / len(pred), common / len(ref))


class TutorReplyVerifier:
    async def verify(self, body: TutorReplyVerifyRequest) -> TutorReplyVerifyResponse:
        answer = truncate_at_stop(answer_text(body), body.stop)
        gold = (body.expected_answer or "").strip()
        extracted: str | None = None
        scores: dict[str, float] = {}

        if body.score_mode == "none":
            reward = 0.0
        elif body.score_mode == "socratic_bleu":
            if not body.references:
                raise ValueError(f"row {body.task}: socratic_bleu needs references")
            scores["bleu"] = socratic_bleu(answer, body.references)
            # sacreBLEU can return 100.00000000000004 for an exact match; the metric keeps the raw score.
            reward = min(scores["bleu"], 1.0)
        elif body.score_mode == "reference_overlap":
            if not body.references or body.knowledge is None:
                raise ValueError(f"row {body.task}: reference_overlap needs references and knowledge")
            scores["sbleu_sentence"] = sacrebleu.sentence_bleu(answer, body.references[:1]).score / 100.0
            scores["kf1"] = knowledge_f1(answer, body.knowledge)
            reward = min(scores["sbleu_sentence"], 1.0)
        elif body.score_mode in ("last_number", "final_answer"):
            extracted = parse_last_number(answer) if body.score_mode == "last_number" else parse_final_answer(answer)
            value, target = _float(extracted), _float(gold)
            if target is None:
                raise ValueError(f"row {body.task}: gold {gold!r} is not a number")
            reward = scores["accuracy"] = float(value is not None and abs(value - target) < 1e-6)
        else:
            extracted = parse_yes_no(answer) if body.score_mode == "yes_no" else parse_first_int(answer)
            reward = scores["accuracy"] = float(extracted == gold)

        scores["empty_answer"] = float(not answer)
        scores["answer_chars"] = float(len(answer))
        return TutorReplyVerifyResponse(
            **body.model_dump(), reward=reward, answer=answer, extracted_answer=extracted, scores=scores
        )


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def positive_f1(pairs: list[tuple[str, str]], positive: str) -> float:
    """Binary F1 with `positive` as the positive class (sklearn `f1_score(pos_label=...)`)."""
    tp = sum(g == positive and p == positive for g, p in pairs)
    pred_pos = sum(p == positive for _, p in pairs)
    gold_pos = sum(g == positive for g, _ in pairs)
    return _f1(tp / pred_pos if pred_pos else 0.0, tp / gold_pos if gold_pos else 0.0)


class TutorReplyResourcesServer(TutorReplyVerifier, SimpleResourcesServer):
    config: TutorReplyResourcesServerConfig
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        sums: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        counts: dict[str, int] = defaultdict(int)
        yes_no: dict[str, list[tuple[str, str]]] = defaultdict(list)
        # reference_overlap: (answer, reference) per task and for all of the benchmark's tasks together.
        corpus: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for rollouts in tasks:
            for r in rollouts:
                task = r["task"]
                groups = [task]
                if r.get("score_mode") == "reference_overlap":
                    groups.append(f"{task.split('/')[0]}/all")
                    for group in groups:
                        corpus[group].append((r.get("answer") or "", r["references"][0]))
                for group in groups:
                    counts[group] += 1
                    for name, value in (r.get("scores") or {}).items():
                        sums[group][name] += value
                if r.get("score_mode") == "yes_no":
                    yes_no[task].append((r["expected_answer"], r["extracted_answer"]))
        out: dict[str, Any] = {}
        for task in sorted(counts):
            out[f"{task}/n"] = counts[task]
            for name, total in sorted(sums[task].items()):
                out[f"{task}/{name}"] = total / counts[task]
            if task in yes_no:
                # The paper's solution-correctness column: F1 with "incorrect" (Yes) as the positive class.
                out[f"{task}/f1"] = positive_f1(yes_no[task], "Yes")
            if task in corpus:
                hyps, refs = zip(*corpus[task])
                out[f"{task}/sbleu"] = sacrebleu.BLEU().corpus_score(list(hyps), [list(refs)]).score / 100.0
        return out

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        wanted = ("/accuracy", "/f1", "/bleu", "/sbleu", "/kf1", "/empty_answer")
        return {k: v for k, v in agent_metrics.items() if k.endswith(wanted)}


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=TutorReplyVerifier,
    request_model=TutorReplyVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    TutorReplyResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = TutorReplyResourcesServer.run_webserver()  # noqa: F401
