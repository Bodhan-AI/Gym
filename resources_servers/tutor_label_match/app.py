# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Label-match verifier shared by the code-scored tutoring benchmarks.

Each row names how to read a label out of the model's answer (`parse_mode`) and the gold label
(`expected_answer`). The verifier records (gold, prediction) pairs; `compute_metrics` pools them per
`task` and reports accuracy, macro-F1 and, when the row names a `positive_label`, the paper's
balanced metrics (TPR, TNR, balanced accuracy, balanced F1, positive-class F1).

Parse modes:
- `verdict_list`   Hard2Verify step level: last `Verdict:` line, comma-separated yes/no per step, read and
                   graded as the authors' `utils.py` does (see `grade_verdict_list`). `expected_answer` is a
                   comma-separated 1/0 string; pairs are pooled per step, and a `<task>/response` group
                   scores the whole solution. Sets `reask` when the verdict count differs from the step count.
- `verdict_int`    Hard2Verify ErrorID: the last `Verdict:` line must be `-1` or a plain number, as in the
                   authors' `utils.py`; anything else is unreadable.
- `first_line_step`  StepVerify: first non-empty line; a bare 0 or "no" = no error, else first integer. Also
  `<task>/last_line_fallback`: the same read, but an unreadable first line falls back to the last line.
- `last_label`     MathDebugger and others: the label from `labels` that occurs last (whole word).
- `misconception_id`  math-misconceptions: last `MaE<n>` id in the answer.
- `json_options`   Bridge: the answer is JSON such as `[{"strategy": 1, "intention": 5, "reason": "..."}]`. Each entry
                   of `option_fields` names a JSON key, its option list and its gold label; the first value given
                   for the key is read as an option number (an answer may list several choices; Bridge v1's reported
                   accuracies take the first), and each key is scored in its own `<task>/<group>` group.
                   `expected_answer` is not used.
- `json_scores`    EduBench judge agreement: the answer is the EduBench judge JSON
                   `{"detailed_scores": [{"principle": ..., "score": ..., "reason": ...}, ...]}`; each of the row's
                   `criteria` gets the score of the entry whose `principle` names it (or, when no name matches and the
                   entry count equals the criteria count, the entry in the same position). Scores outside 0-10 or
                   unreadable are missing. Reward = share of the criteria scored; the substance is in the
                   `score_analysis` metrics. `expected_answer` is not used.

Metrics computed from the stored pairs, with no extra model call:
- `verdict_list` tasks also get `<benchmark>/error_id_from_step_level`: the first wrong step read off the graded
  step verdicts (first "0", or -1 when every step is judged right) against the gold first error, scored like
  `verdict_int` (Hard2Verify Table 3, "Step-Level prompt"; the authors' `calculate_error_id_metrics`).
- Tasks named in the config's `label_analysis` also get agreement with the gold labels beyond accuracy (MRBench,
  Maurya et al. NAACL 2025): Pearson between the gold and predicted labels mapped to numbers, pooled and per group
  (median over groups); the Spearman correlation between the groups' rate of the desired label from the gold and
  from the predicted labels (MRBench's DAMR ranking of tutors); each label's gold and predicted share; and the
  majority-label baseline.
- Benchmarks named in the config's `score_analysis` (`json_scores` rows) get the judge-agreement metrics of
  `score_analysis_metrics`: per-item agreement with each reference judge stored in the rows (Pearson, Spearman, MAE,
  mean difference, exact and within-1 agreement, mean within-item Spearman over the answers to the same item), and
  agreement of the judge's model-level averages with the human tables in the config (cell Pearson and Spearman,
  ranking of the generation models, mean offset), for the judge under test and, as baselines, each reference judge.
"""

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict

from nemo_gym.server_runtime.base_resources_server import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture


NO_PREDICTION = "__none__"

ParseMode = Literal[
    "verdict_list", "verdict_int", "first_line_step", "last_label", "misconception_id", "json_options", "json_scores"
]


class OptionField(BaseModel):
    """One option-number field of a `json_options` answer."""

    key: str
    group: str
    options: list[str]
    gold: str


class LabelAnalysis(BaseModel):
    """Correlation and ranking metrics for some label tasks (see the module docstring)."""

    tasks: list[str]
    # Label -> number for the Pearson correlation. Unreadable answers and labels not listed are left out.
    scores: dict[str, float]
    # The label whose rate per group ranks the groups (MRBench DAMR: the desired label of the dimension).
    desired: str
    # Row field that names the group (MRBench: the tutor).
    group_field: str = "tutor"


class ScoreAnalysis(BaseModel):
    """Judge-agreement metrics for a `json_scores` benchmark (see `score_analysis_metrics`)."""

    # Rows whose task starts with "<benchmark>/".
    benchmark: str
    # Row fields: the answer's generation model, its scenario, and the item it answers (answers to one item share it).
    group_field: str = "gen_model"
    scenario_field: str = "scenario"
    item_field: str = "item"
    # Human averages per generation model: by criterion (criterion name -> mean) and by scenario (scenario -> mean).
    human_criterion_table: dict[str, dict[str, float]] = {}
    human_scenario_table: dict[str, dict[str, float]] = {}


class TutorLabelMatchResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    label_analysis: list[LabelAnalysis] = []
    score_analysis: list[ScoreAnalysis] = []


class TutorLabelMatchVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    expected_answer: str
    parse_mode: ParseMode
    task: str
    labels: list[str] | None = None
    case_sensitive: bool = True
    positive_label: str | None = None
    # last_label only: read the label from the text after the last occurrence of this marker, when present.
    answer_prefix: str | None = None
    # Extra `<task>/lenient` group scored after mapping gold and prediction through this table.
    lenient_map: dict[str, str] | None = None
    # verdict_list only: the prompt an environment server sends when it re-asks (not used for scoring).
    reask_input: Any = None
    # json_options only.
    option_fields: list[OptionField] | None = None
    # json_scores only: the criteria to score, and other judges' scores of the same answer (judge -> criterion -> score).
    criteria: list[str] | None = None
    reference_scores: dict[str, dict[str, float | None]] | None = None


class TutorLabelMatchVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    extracted_answer: str
    label_pairs: dict[str, list[list[str]]]
    # verdict_list only: the verdict count differs from the step count, so the authors' harness would ask again.
    reask: bool = False
    # json_scores only: criterion -> score read from the answer (None = missing or unreadable).
    scores: dict[str, float | None] | None = None


_THINK_BLOCK = re.compile(r"<(think|thinking)>.*?</\1>", re.S | re.I)
# Hard2Verify's own pattern (utils.py, parse_judgment_output).
_H2V_VERDICT_LINE = re.compile(r"\bVerdict:\s*(.+)", re.I)
_INT = re.compile(r"-?\d+")
_MISCONCEPTION = re.compile(r"MaE\s*(\d+)", re.I)


def _answer_text(body: BaseVerifyRequest) -> str:
    texts: list[str] = []
    for item in body.response.output:
        if getattr(item, "type", None) == "message" and getattr(item, "role", None) == "assistant":
            content = getattr(item, "content", None)
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                texts.extend(c.text for c in content if isinstance(getattr(c, "text", None), str))
    text = "\n".join(texts)
    text = _THINK_BLOCK.sub("", text)
    # An unclosed think block from a reasoning parser that did not split it: keep what follows it.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def _h2v_verdict(text: str) -> str:
    matches = _H2V_VERDICT_LINE.findall(text.replace("\r\n", "\n").replace("\r", "\n"))
    return matches[-1].strip() if matches else ""


def parse_verdict_list(text: str) -> list[str]:
    """Hard2Verify step level, as `parse_judgment_output`: split the verdict on commas; a part containing
    "yes" is 1, else one containing "no" is 0, else unreadable. A missing verdict is one unreadable part."""
    return [
        "1" if "yes" in v.lower() else "0" if "no" in v.lower() else NO_PREDICTION
        for v in _h2v_verdict(text).split(",")
    ]


def count_verdicts(text: str) -> int:
    """The authors' `parse_num_steps`: how many parts of the verdict say yes or no."""
    return sum(p != NO_PREDICTION for p in parse_verdict_list(text))


def grade_verdict_list(gold: list[str], parsed: list[str]) -> tuple[list[str], str]:
    """Hard2Verify's `grade_step_level_responses` for one response: unreadable parts become the wrong label;
    the solution verdict is read from the parts given (truncated to the step count) without filling in missing
    ones; missing steps are then filled with the wrong label and extra parts dropped."""
    wrong = ["0" if g == "1" else "1" for g in gold]
    fixed = [wrong[i] if p == NO_PREDICTION else p for i, p in enumerate(parsed[: len(gold)])]
    solution = "0" if "0" in fixed else "1"
    return fixed + wrong[len(fixed) :], solution


def parse_verdict_int(text: str) -> str:
    """Hard2Verify ErrorID, as `parse_judgment_output`: the verdict must be "-1" or a plain number."""
    verdict = _h2v_verdict(text)
    if verdict == "-1":
        return "-1"
    return str(int(verdict)) if verdict.isdigit() else NO_PREDICTION


def parse_first_line_step(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.match(r"^\W*no\b", line, re.I):
            return "0"
        m = _INT.search(line)
        return str(abs(int(m.group()))) if m else NO_PREDICTION
    return NO_PREDICTION


def parse_last_line_step(text: str) -> str:
    """The last non-empty line, read as `parse_first_line_step` reads the first one."""
    return parse_first_line_step("\n".join(reversed(text.splitlines())))


def parse_last_label(text: str, labels: list[str], case_sensitive: bool, answer_prefix: str | None = None) -> str:
    flags = 0 if case_sensitive else re.I
    if answer_prefix:
        cut = [m.end() for m in re.finditer(re.escape(answer_prefix), text, flags)]
        if cut:
            text = text[cut[-1] :]
    best, best_pos = NO_PREDICTION, -1
    for label in labels:
        for m in re.finditer(r"(?<![A-Za-z_])" + re.escape(label) + r"(?![A-Za-z_])", text, flags):
            # At the same position the longer label wins: "Yes (but ...)" over "Yes".
            if m.start() > best_pos or (m.start() == best_pos and len(label) > len(best)):
                best, best_pos = label, m.start()
    return best


def parse_json_option(text: str, key: str, options: list[str]) -> str:
    """The first value given for `key` (`"key": 3`, quoted or not) as an option number; out of range is unreadable."""
    matches = re.findall(r"[\"']" + re.escape(key) + r"[\"']\s*:\s*[\"']?(\d+)", text)
    if not matches:
        return NO_PREDICTION
    index = int(matches[0])
    return options[index] if index < len(options) else NO_PREDICTION


def parse_misconception_id(text: str) -> str:
    matches = _MISCONCEPTION.findall(text)
    return f"MaE{int(matches[-1]):02d}" if matches else NO_PREDICTION


_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)
_SCORE_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _json_candidates(text: str) -> list[Any]:
    """JSON values found in the answer: fenced blocks first, then the outermost {...} span."""
    found: list[Any] = []
    spans = [m.group(1) for m in _JSON_FENCE.finditer(text)]
    if "{" in text and "}" in text:
        spans.append(text[text.index("{") : text.rindex("}") + 1])
    for span in spans:
        try:
            found.append(json.loads(span))
        except (json.JSONDecodeError, ValueError):
            continue
    return found


def _score_value(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        score = float(value)
    elif isinstance(value, str):
        m = _SCORE_NUM.search(value)  # "8", "8/10", "8.5 points"
        if not m:
            return None
        score = float(m.group())
    else:
        return None
    return score if 0.0 <= score <= 10.0 and math.isfinite(score) else None


def parse_json_scores(text: str, criteria: list[str]) -> dict[str, float | None]:
    """Criterion -> score from an EduBench judge answer (see the module docstring, `json_scores`)."""
    scores: dict[str, float | None] = {c: None for c in criteria}
    entries: list[dict] = []
    for value in _json_candidates(text):
        if isinstance(value, dict):
            value = value.get("detailed_scores", value.get("scores"))
        if isinstance(value, list) and value and all(isinstance(e, dict) for e in value):
            entries = value
            break
    if not entries:
        return scores
    names = {c: _norm(c) for c in criteria}
    matched = False
    for entry in entries:
        principle = _norm(str(entry.get("principle", "")))
        if not principle:
            continue
        for c, n in names.items():
            if scores[c] is None and (n == principle or n in principle or (len(principle) >= 8 and principle in n)):
                scores[c] = _score_value(entry.get("score"))
                matched = True
                break
    if not matched and len(entries) == len(criteria):
        for c, entry in zip(criteria, entries):
            scores[c] = _score_value(entry.get("score"))
    return scores


class TutorLabelMatchVerifier:
    async def verify(self, body: TutorLabelMatchVerifyRequest) -> TutorLabelMatchVerifyResponse:
        text = _answer_text(body)
        gold = body.expected_answer.strip()
        pairs: dict[str, list[list[str]]] = {}

        reask = False
        scores = None
        if body.parse_mode == "json_scores":
            if not body.criteria:
                raise ValueError(f"row {body.task}: json_scores needs criteria")
            scores = parse_json_scores(text, body.criteria)
            extracted = json.dumps(scores, ensure_ascii=False)
            reward = sum(v is not None for v in scores.values()) / len(scores)
        elif body.parse_mode == "verdict_list":
            gold_steps = [g.strip() for g in gold.split(",")]
            parsed = parse_verdict_list(text)
            graded, pred_resp = grade_verdict_list(gold_steps, parsed)
            pairs[body.task] = [[g, p] for g, p in zip(gold_steps, graded)]
            gold_resp = "1" if all(g == "1" for g in gold_steps) else "0"
            pairs[f"{body.task}/response"] = [[gold_resp, pred_resp]]
            # The answer as read, before the grading fixes: unreadable parts stay visible here.
            extracted = ",".join(parsed)
            reward = sum(g == p for g, p in zip(gold_steps, graded)) / len(gold_steps)
            reask = count_verdicts(text) != len(gold_steps)
        elif body.parse_mode == "json_options":
            if not body.option_fields:
                raise ValueError(f"row {body.task}: json_options needs option_fields")
            read = {f.group: parse_json_option(text, f.key, f.options) for f in body.option_fields}
            for f in body.option_fields:
                pairs[f"{body.task}/{f.group}"] = [[f.gold, read[f.group]]]
            extracted = ",".join(read.values())
            reward = sum(read[f.group] == f.gold for f in body.option_fields) / len(body.option_fields)
        else:
            if body.parse_mode == "verdict_int":
                extracted = parse_verdict_int(text)
            elif body.parse_mode == "first_line_step":
                extracted = parse_first_line_step(text)
                # Variant: when the first line has no step number, read the last line (reasoning models often
                # answer last, e.g. "... occurs in Step 2.\n\nA: 2"). The headline keeps the authors' first line.
                fallback = extracted if extracted != NO_PREDICTION else parse_last_line_step(text)
                pairs[f"{body.task}/last_line_fallback"] = [[gold, fallback]]
            elif body.parse_mode == "last_label":
                extracted = parse_last_label(text, body.labels or [], body.case_sensitive, body.answer_prefix)
            else:
                extracted = parse_misconception_id(text)
            pairs[body.task] = [[gold, extracted]]
            if body.lenient_map:
                lm = body.lenient_map
                pairs[f"{body.task}/lenient"] = [[lm.get(gold, gold), lm.get(extracted, extracted)]]
            reward = float(extracted == gold)

        return TutorLabelMatchVerifyResponse(
            **body.model_dump(),
            reward=reward,
            extracted_answer=extracted,
            label_pairs=pairs,
            reask=reask,
            scores=scores,
        )


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def label_metrics(pairs: list[tuple[str, str]], positive: str | None) -> dict[str, float]:
    n = len(pairs)
    out: dict[str, float] = {"n": float(n), "accuracy": sum(g == p for g, p in pairs) / n}
    out["no_answer"] = sum(p == NO_PREDICTION for _, p in pairs) / n
    gold_labels = sorted({g for g, _ in pairs})
    f1s = []
    for label in gold_labels:
        tp = sum(g == label and p == label for g, p in pairs)
        pred_n = sum(p == label for _, p in pairs)
        gold_n = sum(g == label for g, _ in pairs)
        f1s.append(_f1(tp / pred_n if pred_n else 0.0, tp / gold_n))
    out["macro_f1"] = sum(f1s) / len(f1s)
    if positive is not None:
        pos = [(g, p) for g, p in pairs if g == positive]
        neg = [(g, p) for g, p in pairs if g != positive]
        tpr = sum(p == g for g, p in pos) / len(pos) if pos else float("nan")
        # Exact match on the negative side: for binary labels this is ordinary recall of the
        # negative class; for Hard2Verify ErrorID it is "found the true first error".
        tnr = sum(p == g for g, p in neg) / len(neg) if neg else float("nan")
        out.update(tpr=tpr, tnr=tnr, balanced_accuracy=(tpr + tnr) / 2, balanced_f1=_f1(tpr, tnr))
        tp = sum(g == positive and p == positive for g, p in pairs)
        pred_pos = sum(p == positive for _, p in pairs)
        out["positive_f1"] = _f1(tp / pred_pos if pred_pos else 0.0, tp / len(pos) if pos else 0.0)
    return out


def first_error_from_steps(steps: list[str]) -> str:
    """The first step judged wrong ("0"), as a 0-indexed string, or "-1" when every step is right."""
    return str(steps.index("0")) if "0" in steps else "-1"


def pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson correlation; None with fewer than 3 points or when either side is constant."""
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2  # ties share the mean rank
        i = j + 1
    return ranks


def _median(values: list[float]) -> float:
    v = sorted(values)
    mid = len(v) // 2
    return v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2


def label_analysis_metrics(rows: list[dict[str, Any]], spec: LabelAnalysis, task: str) -> dict[str, float]:
    """The `label_analysis` metrics of one task, from its rollouts' gold (`expected_answer`) and prediction
    (`extracted_answer`). Undefined values (e.g. a constant side) are left out."""
    out: dict[str, float] = {}
    gold = [r["expected_answer"].strip() for r in rows]
    pred = [r["extracted_answer"] for r in rows]
    n = len(rows)
    labels = rows[0].get("labels") or sorted(set(gold))
    for label in labels:
        out[f"{task}/gold_share/{label}"] = sum(g == label for g in gold) / n
        out[f"{task}/predicted_share/{label}"] = sum(p == label for p in pred) / n
    majority = max(sorted(set(gold)), key=gold.count)
    base = label_metrics([(g, majority) for g in gold], None)
    out[f"{task}/majority_baseline_accuracy"] = base["accuracy"]
    out[f"{task}/majority_baseline_macro_f1"] = base["macro_f1"]

    def scored(idx: list[int]) -> tuple[list[float], list[float]]:
        keep = [i for i in idx if gold[i] in spec.scores and pred[i] in spec.scores]
        return [spec.scores[gold[i]] for i in keep], [spec.scores[pred[i]] for i in keep]

    pooled = pearson(*scored(list(range(n))))
    if pooled is not None:
        out[f"{task}/pearson"] = pooled
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if r.get(spec.group_field) is not None:
            groups[str(r[spec.group_field])].append(i)
    field = spec.group_field
    per_group = [c for c in (pearson(*scored(idx)) for idx in groups.values()) if c is not None]
    if per_group:
        out[f"{task}/pearson_per_{field}_median"] = _median(per_group)
    if len(groups) >= 3:
        names = sorted(groups)
        gold_rate = [sum(gold[i] == spec.desired for i in groups[g]) / len(groups[g]) for g in names]
        pred_rate = [sum(pred[i] == spec.desired for i in groups[g]) / len(groups[g]) for g in names]
        rho = pearson(_ranks(gold_rate), _ranks(pred_rate))
        if rho is not None:
            out[f"{task}/{field}_ranking_spearman"] = rho
        out[f"{task}/desired_rate_max_abs_gap"] = max(abs(a - b) for a, b in zip(gold_rate, pred_rate))
    return out


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    return pearson(_ranks(xs), _ranks(ys))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def score_analysis_metrics(rows: list[dict[str, Any]], spec: ScoreAnalysis) -> dict[str, float]:
    """Judge-agreement metrics of one `json_scores` benchmark. Keys start with `<benchmark>/`:

    - `criteria_scored`, `answers_fully_scored`: how much of the judge's output could be read.
    - `judge_vs_<ref>/...` for each reference judge in the rows and for `paper_judges_mean` (their mean score), over
      all (answer, criterion) pairs both scored: `pearson`, `spearman`, `mae`, `mean_diff` (judge minus reference),
      `exact` and `within_1` (|difference| <= 1), and `within_item_spearman_mean`: per item, the Spearman correlation
      of the answers' mean scores (judge vs. reference), averaged over items (items where either side is constant
      are left out). Also per language: `<lang>/judge_vs_<ref>/pearson` and `/mae`.
    - `<evaluator>/human_...` for the judge under test (`judge`) and each reference judge (`paper_<ref>`): the
      evaluator's averages per generation model, by criterion and by scenario (mean over answers and criteria, as
      the paper's Tables 2-3), against the human tables: `human_criterion_table_pearson` / `_spearman` (cells),
      `human_scenario_table_pearson` / `_spearman`, `human_model_ranking_spearman` (models ranked by the mean of
      their scenario averages, the paper's Table 3 "Average"), and `human_mean_offset` (that mean minus the human
      one, averaged over models).
    """
    b = spec.benchmark
    out: dict[str, float] = {}
    judge = [r.get("scores") or {} for r in rows]
    crits = [r.get("criteria") or [] for r in rows]
    total = sum(len(c) for c in crits)
    if not total:
        return out
    out[f"{b}/n_answers"] = float(len(rows))
    out[f"{b}/criteria_scored"] = sum(judge[i].get(c) is not None for i in range(len(rows)) for c in crits[i]) / total
    out[f"{b}/answers_fully_scored"] = _mean(
        [float(all(judge[i].get(c) is not None for c in crits[i])) for i in range(len(rows))]
    )

    refs = sorted({j for r in rows for j in (r.get("reference_scores") or {})})

    def ref_score(i: int, j: str, c: str) -> float | None:
        if j == "paper_judges_mean":
            vals = [
                v for v in ((rows[i].get("reference_scores") or {}).get(k, {}).get(c) for k in refs) if v is not None
            ]
            return _mean(vals) if vals else None
        return ((rows[i].get("reference_scores") or {}).get(j) or {}).get(c)

    def agreement(prefix: str, idx: list[int], j: str, full: bool) -> None:
        pairs = [
            (judge[i][c], ref_score(i, j, c))
            for i in idx
            for c in crits[i]
            if judge[i].get(c) is not None and ref_score(i, j, c) is not None
        ]
        if not pairs:
            return
        xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
        diffs = [x - y for x, y in pairs]
        r = pearson(xs, ys)
        if r is not None:
            out[f"{prefix}/pearson"] = r
        out[f"{prefix}/mae"] = _mean([abs(d) for d in diffs])
        if not full:
            return
        rho = _spearman(xs, ys)
        if rho is not None:
            out[f"{prefix}/spearman"] = rho
        out[f"{prefix}/mean_diff"] = _mean(diffs)
        out[f"{prefix}/exact"] = _mean([float(d == 0) for d in diffs])
        out[f"{prefix}/within_1"] = _mean([float(abs(d) <= 1) for d in diffs])
        out[f"{prefix}/n_pairs"] = float(len(pairs))
        # Within-item ranking of the answers to the same item.
        by_item: dict[str, list[int]] = defaultdict(list)
        for i in idx:
            by_item[str(rows[i].get(spec.item_field))].append(i)
        rhos = []
        for members in by_item.values():
            jm, rm = [], []
            for i in members:
                both = [
                    (judge[i][c], ref_score(i, j, c))
                    for c in crits[i]
                    if judge[i].get(c) is not None and ref_score(i, j, c) is not None
                ]
                if both:
                    jm.append(_mean([x for x, _ in both]))
                    rm.append(_mean([y for _, y in both]))
            if len(jm) >= 3:
                rho_item = _spearman(jm, rm)
                if rho_item is not None:
                    rhos.append(rho_item)
        if rhos:
            out[f"{prefix}/within_item_spearman_mean"] = _mean(rhos)

    every = list(range(len(rows)))
    langs: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if r.get("language"):
            langs[str(r["language"])].append(i)
    for j in [*refs, "paper_judges_mean"] if refs else []:
        agreement(f"{b}/judge_vs_{j}", every, j, full=True)
        for lang, idx in sorted(langs.items()):
            agreement(f"{b}/{lang}/judge_vs_{j}", idx, j, full=False)

    if not (spec.human_criterion_table or spec.human_scenario_table):
        return out

    def human_metrics(name: str, score_of) -> None:
        crit_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
        scen_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
        for i, r in enumerate(rows):
            g, sc = str(r.get(spec.group_field)), str(r.get(spec.scenario_field))
            for c in crits[i]:
                v = score_of(i, c)
                if v is not None:
                    crit_vals[(g, c)].append(v)
                    scen_vals[(g, sc)].append(v)
        for table, vals, label in (
            (spec.human_criterion_table, crit_vals, "criterion"),
            (spec.human_scenario_table, scen_vals, "scenario"),
        ):
            cells = [(_mean(vals[(g, k)]), h) for g, row in table.items() for k, h in row.items() if vals.get((g, k))]
            if len(cells) >= 3:
                r_p = pearson([m for m, _ in cells], [h for _, h in cells])
                r_s = _spearman([m for m, _ in cells], [h for _, h in cells])
                if r_p is not None:
                    out[f"{b}/{name}/human_{label}_table_pearson"] = r_p
                if r_s is not None:
                    out[f"{b}/{name}/human_{label}_table_spearman"] = r_s
        table = spec.human_scenario_table
        models = [g for g, row in table.items() if all(scen_vals.get((g, k)) for k in row)]
        if len(models) >= 3:
            ev = [_mean([_mean(scen_vals[(g, k)]) for k in table[g]]) for g in models]
            hu = [_mean(list(table[g].values())) for g in models]
            rho = _spearman(ev, hu)
            if rho is not None:
                out[f"{b}/{name}/human_model_ranking_spearman"] = rho
            out[f"{b}/{name}/human_mean_offset"] = _mean([e - h for e, h in zip(ev, hu)])

    human_metrics("judge", lambda i, c: judge[i].get(c))
    for j in refs:
        human_metrics(f"paper_{j}", lambda i, c, j=j: ref_score(i, j, c))
    return out


class TutorLabelMatchResourcesServer(TutorLabelMatchVerifier, SimpleResourcesServer):
    config: TutorLabelMatchResourcesServerConfig
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        pooled: dict[str, list[tuple[str, str]]] = defaultdict(list)
        positive: dict[str, str | None] = {}
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rollouts in tasks:
            for r in rollouts:
                for group, group_pairs in (r.get("label_pairs") or {}).items():
                    pooled[group].extend((g, p) for g, p in group_pairs)
                    pos = r.get("positive_label")
                    positive[group] = "1" if group.endswith("/response") else pos
                task = r.get("task")
                if task is None:
                    continue
                by_task[task].append(r)
                steps = (r.get("label_pairs") or {}).get(task)
                if r.get("parse_mode") == "verdict_list" and steps:
                    group = f"{task.rsplit('/', 1)[0]}/error_id_from_step_level"
                    gold_steps = [g for g, _ in steps]
                    pred_steps = [p for _, p in steps]
                    pooled[group].append((first_error_from_steps(gold_steps), first_error_from_steps(pred_steps)))
                    positive[group] = "-1"
        out: dict[str, Any] = {}
        for group, pairs in sorted(pooled.items()):
            for name, value in label_metrics(pairs, positive.get(group)).items():
                out[f"{group}/{name}"] = value
        config = getattr(self, "config", None)
        for spec in getattr(config, "label_analysis", None) or []:
            for task in spec.tasks:
                if by_task.get(task):
                    out.update(label_analysis_metrics(by_task[task], spec, task))
        for spec in getattr(config, "score_analysis", None) or []:
            rows = [
                r
                for task, rs in by_task.items()
                if task.startswith(f"{spec.benchmark}/")
                for r in rs
                if r.get("parse_mode") == "json_scores"
            ]
            if rows:
                out.update(score_analysis_metrics(rows, spec))
        return out

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        wanted = (
            "/accuracy",
            "/macro_f1",
            "/balanced_f1",
            "/balanced_accuracy",
            "/positive_f1",
            "/pearson",
            "_ranking_spearman",
            "/mae",
            "/within_item_spearman_mean",
            "/criteria_scored",
            "/human_criterion_table_pearson",
            "/human_scenario_table_pearson",
            "/human_mean_offset",
        )
        key = {k: v for k, v in agent_metrics.items() if k.endswith(wanted)}
        if "mean/reward" in agent_metrics:
            key["mean/reward"] = agent_metrics["mean/reward"]
        return key


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=TutorLabelMatchVerifier,
    request_model=TutorLabelMatchVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    TutorLabelMatchResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = TutorLabelMatchResourcesServer.run_webserver()  # noqa: F401
