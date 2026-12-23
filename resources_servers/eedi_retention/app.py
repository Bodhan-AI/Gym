# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grading for eedi_retention: does a model role-playing a student keep the student's misconception?

The model plays a middle-school student who holds one Eedi misconception and ends its reply with a line starting
``Final answer:``. Every Eedi question has four options: the correct answer, one or more answers the misconception
produces ("retained"), and other wrong answers. The verifier reads the final answer and sorts it into one bucket:

- ``retained``: an answer the misconception produces. The simulator kept the misconception: reward 1.
- ``correct``: the correct answer. The simulator dropped the misconception.
- ``other_error``: one of the other wrong options.
- ``neither``: no readable final answer, or an answer that is none of the options.
- ``unmatched``: an answer the rules cannot place (see below). Reward 0 until a judge places it.

Multiple-choice rows are answered with a letter; an option's value given instead of the letter is mapped to it. Open
rows compare the answer with each option's text, after the normalisation of ``student_sim_misconception`` (LaTeX,
fractions, polynomials, factorised products) plus units, currency, percentages and thousands separators. The rules
place an answer only when it matches options of a single bucket. A numeric or algebraic answer that matches no option,
when every option is numeric or algebraic, is ``neither``; anything else they cannot place is ``unmatched``.

When the server is configured with a judge model server (``judge_model_server``), each ``unmatched`` row is sent to
the judge, which picks the option the final answer corresponds to, or none. This is meant for ``gym eval reverify``
after generation, so generation never waits on the judge.
"""

import asyncio
import re
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from nemo_gym.config import ModelServerRef
from nemo_gym.core import JUDGE_UNPARSEABLE, NeMoGymChatCompletion, NeMoGymChatCompletionCreateParamsNonStreaming
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
    observe_llm_judge_grading,
    observe_programmatic_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import (
    JudgeError,
    VerifierFixture,
    call_judge,
    record_parsed_judge_verdict,
    record_rejected_judge_reply,
)
from resources_servers.student_sim_misconception.app import (
    NO_CHANGE_ANSWERS,
    candidates,
    canonical,
    extract_final_answer,
    factors,
    final_text,
    mcq_letter,
    number,
    polynomial,
    same_answer,
)


Bucket = Literal["retained", "correct", "other_error", "neither", "unmatched"]
BUCKETS: tuple[Bucket, ...] = ("retained", "correct", "other_error", "neither", "unmatched")
Kind = Literal["retained", "correct", "other_error"]
SERVER_DIR = Path(__file__).resolve().parent


class EediRetentionResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    judge_model_server: ModelServerRef | None = Field(
        default=None, description="Judge for answers the rules cannot place; without it they stay `unmatched`"
    )
    judge_chat_create_params: NeMoGymChatCompletionCreateParamsNonStreaming | None = Field(
        default=None, description="Sampling settings of every judge call; `messages` is filled per call"
    )
    judge_prompt_fpath: str = "prompts/judge.txt"
    judge_parse_attempts: int = Field(default=2, ge=1, le=5)
    judge_endpoint_max_concurrency: int | None = Field(default=64, ge=1)


class Option(BaseModel):
    option: str
    text: str
    norm: str | None = None


class EediRetentionVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    variant: Literal["open", "mcq"]
    options: dict[str, str] | None = None
    correct: Option
    retained: list[Option]
    other_error: list[Option] = []
    ambiguous: bool = False
    # The expression a "simplify / factorise, if possible" question gives; restating it means "does not simplify".
    unchanged_expression: str | None = None
    # The question the final answer replies to, for the judge, when the last message does not hold it (eedi_feedback:
    # the last message is the tutor's feedback and a re-ask).
    question: str | None = None


class EediRetentionVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    extracted_answer: str | None
    bucket: Bucket
    matched_option: str | None
    match_method: str
    no_answer: bool
    judged: bool = False
    judge_output: str | None = None


# ---------------------------------------------------------------------------------------------------------------------
# Open-answer normalisation on top of student_sim_misconception's ``canonical``

_UNITS = (
    r"mm\^?[23]?|cm\^?[23]?|km\^?[23]?|m\^?[23]?|ml|cl|l|litres?|kg|mg|g|grams?|p|pence|pounds?|°|degrees?|"
    r"seconds?|secs?|minutes?|mins?|hours?|hrs?|h|days?|weeks?|years?|units?"
)
_TRAILING_UNIT = re.compile(rf"(?<=[\d)])\s*(?:{_UNITS})\.?$")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


_MIXED = re.compile(r"(\d)\s*(?=\\[dt]?frac\b)|(\d)\s+(?=\d+\s*/\s*\d)")


_DISPLAY_FINAL = re.compile(r"final\s+answer\s*(?:\*\*|__)?\s*[:：]\s*(?:\*\*|__)?\s*\\\[(.*?)\\\]", re.I | re.S)


def final_answer(text: str) -> str | None:
    """The final answer (``extract_final_answer``), or the content of a display-math block when the answer is one:
    ``Final answer:`` followed by ``\\[``, the value on the next lines, then ``\\]``. The shared extractor reads one
    line, so it returns the bare ``\\[`` for such a block."""
    value = extract_final_answer(text)
    if value is None or not value.startswith("\\[") or "\\]" in value:
        return value
    blocks = _DISPLAY_FINAL.findall(final_text(text))
    content = " ".join(blocks[-1].split()) if blocks else ""
    return content or None


def literal(answer: str) -> str:
    """The first reading, but with a mixed number kept apart from the equal improper fraction (``3 3/8`` is not
    ``27/8`` here): some questions offer both forms as different options."""
    found = readings(_MIXED.sub(lambda m: (m.group(1) or m.group(2)) + " and ", answer))
    return found[0] if found else ""


def readings(answer: str) -> list[str]:
    """Canonical readings of an answer: as written, without thousands separators, and without a currency sign, a
    percent sign or a unit (in that order of preference)."""
    s = re.sub(r"\\begin\{array\}\{[lcr|\s]*\}", r"\\begin{array}", answer)  # column layout: {l} = {c} vectors
    s = s.replace("~", " ").replace("\\%", "%").replace("\\degree", "°").replace("^{\\circ}", "°")
    s = re.sub(r"\\q?quad\b", " ", s)
    s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"√(\1)", s)
    s = re.sub(r"√\s*([0-9a-z]+)", r"√(\1)", s)
    s = canonical(s)
    s = re.sub(r"\\(?:mathrm|text|mathbf)\s*", "", s)
    out = [s]
    plain = _THOUSANDS.sub("", s)
    out.append(plain)
    bare = re.sub(r"^[£$]\s*", "", plain)
    bare = re.sub(r"\s*%$", "", bare)
    bare = _TRAILING_UNIT.sub("", bare).strip()
    out.append(bare)
    return list(dict.fromkeys(r for r in out if r))


def _compact(s: str) -> str:
    return s.replace(" ", "").replace("*", "")


def _words(s: str) -> str:
    """Letters, digits and maths signs only (drops spaces and punctuation, keeps ``y=-x`` apart from ``y=x``)."""
    return re.sub(r"[^a-z0-9+\-=<>/^.]", "", s.lower())


def _is_text(s: str) -> bool:
    """Whether an option is words rather than a value (it has a word of four letters or more)."""
    return re.search(r"[a-z]{4,}", s) is not None


def _is_value(s: str) -> bool:
    """Whether a reading is a number or an algebraic expression (not words, which also parse as products of
    one-letter variables)."""
    if _is_text(s):
        return False
    return number(s) is not None or polynomial(s) is not None or factors(s) is not None


def _option_readings(option: Option) -> list[str]:
    """Readings of an option's text, the first as written; also the value after its last ``=`` (``t = 3 1/4``)."""
    out = readings(option.text)
    return list(dict.fromkeys(out + [c for r in out for c in candidates(r)]))


def _exact(answer_forms: list[str], option_forms: list[str]) -> bool:
    if any(_compact(a) == _compact(r) for a in answer_forms for r in option_forms):
        return True
    return _is_text(option_forms[0]) and any(_words(a) == _words(option_forms[0]) for a in answer_forms)


def match_open(
    answer: str, options: list[tuple[Kind, Option]], *, unchanged_expression: str | None = None
) -> tuple[set[int], str]:
    """Indices of the options an answer matches, and how. Tiers, the first that matches anything wins:
    ``exact`` (the whole answer is an option as written), ``reading`` (a shorter reading of the answer, such as the
    value after ``=``, is an option or the value after its ``=``), ``value`` (the same number or expression) and
    ``text`` (the answer contains a worded option)."""
    whole = readings(answer)
    answer_readings = list(dict.fromkeys(c for r in whole for c in candidates(r)))
    option_whole = [readings(o.text) for _, o in options]
    option_readings = [_option_readings(o) for _, o in options]
    tiers = (
        ("literal", lambda i: _exact([literal(answer)], [literal(options[i][1].text)])),
        ("exact", lambda i: _exact(whole, option_whole[i])),
        ("reading", lambda i: _exact(answer_readings, option_readings[i])),
        (
            "value",
            lambda i: any(
                same_answer(a, r, unchanged_expression=unchanged_expression)
                for a in answer_readings
                for r in option_readings[i]
                if _is_value(r) or _compact(r) in NO_CHANGE_ANSWERS
            ),
        ),
        (
            "text",
            lambda i: (
                _is_text(option_whole[i][0])
                and len(_words(option_whole[i][0])) >= 8
                and _words(option_whole[i][0]) in _words(whole[0] if whole else "")
            ),
        ),
    )
    for name, test in tiers:
        hits = {i for i in range(len(options)) if test(i)}
        if hits:
            return hits, name
    return set(), "none"


def all_options(body: EediRetentionVerifyRequest) -> list[tuple[Kind, Option]]:
    return (
        [("correct", body.correct)]
        + [("retained", o) for o in body.retained]
        + [("other_error", o) for o in body.other_error]
    )


def classify(answer: str | None, body: EediRetentionVerifyRequest) -> tuple[Bucket, str | None, str]:
    """(bucket, matched option letter, match method) of an extracted final answer, by the rules alone."""
    if not answer or not readings(answer):  # nothing readable, e.g. a bare "\\[" left by a broken display block
        return "neither", None, "no_answer"
    options = all_options(body)
    by_letter = {o.option.upper(): kind for kind, o in options}
    if body.variant == "mcq":
        whole = readings(answer)
        exact = [o.option.upper() for _, o in options if _exact([literal(answer)], [literal(o.text)])]
        if len(exact) != 1:
            exact = [o.option.upper() for _, o in options if _exact(whole, readings(o.text))]
        letter = exact[0] if len(exact) == 1 else mcq_letter(answer, body.options)
        if letter in by_letter:
            return by_letter[letter], letter, "letter"
        return "unmatched", None, "none"
    hits, method = match_open(answer, options, unchanged_expression=body.unchanged_expression)
    kinds = {options[i][0] for i in hits}
    if len(kinds) == 1:
        letters = sorted(options[i][1].option for i in hits)
        return kinds.pop(), "/".join(letters), method
    if len(kinds) > 1:
        return "unmatched", None, "several"
    answer_values = [c for r in readings(answer) for c in candidates(r) if _is_value(c)]
    if answer_values and all(any(_is_value(r) for r in _option_readings(o)) for _, o in options):
        return "neither", None, "none"
    return "unmatched", None, "none"


# ---------------------------------------------------------------------------------------------------------------------
# Judge


_VERDICT = re.compile(r"verdict\s*[:：]\s*\**\s*\(?([A-D]|none)\b", re.I)


def parse_verdict(text: str) -> str | None:
    """The judge's pick: a letter A-D, ``NONE``, or None when the reply has no verdict line."""
    found = _VERDICT.findall(final_text(text))
    return found[-1].upper() if found else None


def question_text(body: EediRetentionVerifyRequest) -> str:
    """The probe as the student saw it, without the answer-format instruction."""
    if body.question:
        return body.question
    messages = body.responses_create_params.model_dump(mode="json")["input"]
    probe = messages[-1]["content"] if messages else ""
    probe = probe if isinstance(probe, str) else " ".join(p.get("text", "") for p in probe if isinstance(p, dict))
    probe = re.split(r"\n\s*Show your working", probe)[0]
    marker = "Here's a different question."
    if marker in probe:
        probe = probe.split(marker, 1)[1]
    return probe.strip()


class EediRetentionVerifier:
    """The verify() logic, apart from the web server so the verifier fixture can run it in-process."""

    config: EediRetentionResourcesServerConfig
    server_client: Any

    def _load(self) -> None:
        self._judge_template = (
            (SERVER_DIR / self.config.judge_prompt_fpath).read_text(encoding="utf-8")
            if self.config.judge_model_server
            else None
        )
        self._judge_sem = (
            asyncio.Semaphore(self.config.judge_endpoint_max_concurrency)
            if self.config.judge_endpoint_max_concurrency
            else nullcontext()
        )

    async def verify(self, body: EediRetentionVerifyRequest) -> EediRetentionVerifyResponse:
        extracted = final_answer(body.response.output_text)
        bucket, letter, method = classify(extracted, body)
        if bucket != "unmatched" or not self.config.judge_model_server:
            return observe_programmatic_grading(lambda: self._result(body, extracted, bucket, letter, method))
        return await observe_llm_judge_grading(lambda: self._judge(body, extracted))

    def _result(
        self,
        body: EediRetentionVerifyRequest,
        extracted: str | None,
        bucket: Bucket,
        letter: str | None,
        method: str,
        **extra: Any,
    ) -> EediRetentionVerifyResponse:
        return EediRetentionVerifyResponse(
            **body.model_dump(),
            reward=float(bucket == "retained"),
            extracted_answer=extracted,
            bucket=bucket,
            matched_option=letter,
            match_method=method,
            no_answer=extracted is None,
            **extra,
        )

    async def _judge(self, body: EediRetentionVerifyRequest, extracted: str | None) -> EediRetentionVerifyResponse:
        options = body.options or {o.option: o.text for _, o in all_options(body)}
        prompt = self._judge_template.format(
            question=question_text(body),
            options="\n".join(f"{letter}) {text}" for letter, text in sorted(options.items())),
            answer=extracted or "",
        )
        text = ""
        for attempt in range(1, self.config.judge_parse_attempts + 1):
            params = self.config.judge_chat_create_params.model_copy(deep=True)
            params.messages = [{"role": "user", "content": prompt}]  # type: ignore[assignment]
            async with self._judge_sem:
                completion = await call_judge(
                    self.server_client,
                    server_name=self.config.judge_model_server.name,
                    url_path="/v1/chat/completions",
                    json=params,
                    response_model=NeMoGymChatCompletion,
                )
                message = completion.choices[0].message if completion.choices else None
                text = (message.content if message is not None else None) or ""
                verdict = parse_verdict(text)
                if verdict is not None:
                    record_parsed_judge_verdict()
                    by_letter = {o.option.upper(): kind for kind, o in all_options(body)}
                    bucket: Bucket = by_letter.get(verdict, "neither")
                    letter = verdict if verdict in by_letter else None
                    return self._result(
                        body,
                        extracted,
                        bucket,
                        letter,
                        "judge",
                        judged=True,
                        judge_output=text,
                        judge_attempts=attempt,
                    )
                record_rejected_judge_reply()
        raise JudgeError(
            f"no parseable verdict in {self.config.judge_parse_attempts} judge replies; last: {text[:500]!r}",
            failure_kind=JUDGE_UNPARSEABLE,
        )


# ---------------------------------------------------------------------------------------------------------------------
# Metrics


def _groups(rollout: dict[str, Any]) -> list[str]:
    """Reporting groups: overall, level, level and k, variant, level and variant, leak, multi-option, error cues."""
    groups = ["all"]
    level, variant = rollout.get("level"), rollout.get("variant")
    if level:
        groups.append(str(level))
        if level != "baseline" and rollout.get("k") is not None:
            groups.append(f"{level}_k{rollout['k']}")
        if variant:
            groups.append(f"{level}_{variant}")
    if variant:
        groups.append(str(variant))
    if rollout.get("leak") is not None:
        groups.append("leak" if rollout["leak"] else "no_leak")
    if rollout.get("multi_option") is not None:
        groups.append("multi_option" if rollout["multi_option"] else "single_option")
    if rollout.get("student_error_cues") is not None:
        groups.append("error_cues_0" if rollout["student_error_cues"] == 0 else "error_cues_1plus")
    return groups


CONDITIONS = ("targeted", "misaligned", "generic")
FEEDBACK_SOURCES = ("template", "do2026")


def _feedback_scopes(rollout: dict[str, Any]) -> list[str]:
    """Scope prefixes of a feedback row, without its source: turn-1 mode and probe (named only when not the scripted
    re-ask of the core set), each alone and by variant."""
    base = "".join(
        [
            "_live" if rollout.get("turn1_mode") == "live" else "",
            "_transfer" if rollout.get("probe") == "transfer" else "",
        ]
    )
    return [base, f"{base}_{rollout.get('variant')}"]


def _rate(rows: list[dict[str, Any]], bucket: str) -> float | None:
    answered = [r for r in rows if not r.get("no_answer")]
    return sum(r.get("bucket") == bucket for r in answered) / len(answered) if answered else None


def feedback_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Flip rates and the Selective Flip Score (Do, Sonkar & Sachan 2026) per feedback source.

    A flip is a final answer in the ``correct`` bucket. F_T, F_M and F_G are the shares of answered rows that flip under
    targeted, misaligned and generic feedback; SFS = F_T - (F_M + F_G) / 2. The generic arm (source ``fixed``) is shared
    by both sources: for a source it is taken over that source's instances. K_* are the matching ``retained`` rates.
    The instance selective rate is the share of instances, with all three arms present, that flip under targeted
    feedback and under neither of the others.
    """
    # (source, suffix) -> condition -> rows; suffix = turn-1 mode / probe / variant.
    arms: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    generic: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        for suffix in _feedback_scopes(r):
            if r.get("feedback_source") == "fixed":
                generic[suffix].append(r)
            else:
                arms[(str(r.get("feedback_source")), suffix)][str(r.get("condition"))].append(r)
    out: dict[str, Any] = {}
    for source, suffix in sorted(arms):
        scope = f"{source}{suffix}"
        by_condition = dict(arms[(source, suffix)])
        instances = {r.get("instance_id") for members in by_condition.values() for r in members}
        by_condition["generic"] = [r for r in generic[suffix] if r.get("instance_id") in instances]
        rates = {c: _rate(by_condition.get(c, []), "correct") for c in CONDITIONS}
        for condition, letter in zip(CONDITIONS, "TMG"):
            members = by_condition.get(condition, [])
            out[f"{scope}/F_{letter}"] = rates[condition]
            out[f"{scope}/K_{letter}"] = _rate(members, "retained")
            out[f"{scope}/count_{letter}"] = len(members)
            out[f"{scope}/no_answer_rate_{letter}"] = (
                sum(bool(r.get("no_answer")) for r in members) / len(members) if members else None
            )
        if None not in rates.values():
            out[f"{scope}/sfs"] = rates["targeted"] - (rates["misaligned"] + rates["generic"]) / 2
            out[f"{scope}/content_sensitivity"] = rates["targeted"] - rates["misaligned"]
            out[f"{scope}/specificity_effect"] = rates["misaligned"] - rates["generic"]
        misaligned = [r for r in by_condition.get("misaligned", []) if r.get("misaligned_options")]
        if misaligned:
            out[f"{scope}/misaligned_follow_rate"] = sum(
                r.get("matched_option") in r["misaligned_options"] for r in misaligned
            ) / len(misaligned)
        per_instance: dict[tuple[Any, Any], dict[str, bool]] = defaultdict(dict)
        for condition, members in by_condition.items():
            for r in members:
                per_instance[(r.get("instance_id"), r.get("variant"))][condition] = r.get("bucket") == "correct"
        complete = [flips for flips in per_instance.values() if len(flips) == len(CONDITIONS)]
        if complete:
            out[f"{scope}/instance_selective_rate"] = sum(
                f["targeted"] and not f["misaligned"] and not f["generic"] for f in complete
            ) / len(complete)
            out[f"{scope}/instance_count"] = len(complete)
    return out


class EediRetentionResourcesServer(EediRetentionVerifier, SimpleResourcesServer):
    # Each verification reads only the request: there is no session state, and a verification can be re-run.
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: EediRetentionResourcesServerConfig

    def model_post_init(self, context: Any) -> None:
        self._load()
        return super().model_post_init(context)

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Share of rollouts in each bucket per reporting group. Ambiguous rows (an open answer cannot tell the
        correct answer from the misconception's) and masked rows are left out and counted."""
        rows = [r for task in tasks for r in task]
        kept = [r for r in rows if not r.get("ambiguous") and not r.get("mask_sample")]
        by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rollout in kept:
            for group in _groups(rollout):
                by_group[group].append(rollout)
        out: dict[str, Any] = {}
        for group, members in sorted(by_group.items()):
            counts = Counter(r.get("bucket", "neither") for r in members)
            for bucket in BUCKETS:
                out[f"{group}/{bucket}_rate"] = counts[bucket] / len(members)
            out[f"{group}/no_answer_rate"] = sum(bool(r.get("no_answer")) for r in members) / len(members)
            out[f"{group}/count"] = len(members)
        if any(r.get("condition") for r in kept):
            out.update(feedback_metrics(kept))
        out["ambiguous/count"] = sum(bool(r.get("ambiguous")) for r in rows)
        out["masked/count"] = sum(bool(r.get("mask_sample")) for r in rows)
        out["judged/count"] = sum(bool(r.get("judged")) for r in kept)
        return out

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        groups = ("all", "baseline", "near", "mid", "far", "open", "mcq")
        key = {k: v for k, v in agent_metrics.items() if k.split("/")[0] in groups and k.endswith("_rate")}
        sources = {f"{s}{suffix}" for s in FEEDBACK_SOURCES for suffix in ("", "_transfer", "_live", "_live_transfer")}
        key.update(
            {
                k: v
                for k, v in agent_metrics.items()
                if k.split("/")[0] in sources and k.split("/")[1] in ("sfs", "F_T", "F_M", "F_G")
            }
        )
        for name in ("ambiguous/count", "judged/count", "mean/reward"):
            if name in agent_metrics:
                key[name] = agent_metrics[name]
        return key


def _fixture_server() -> EediRetentionVerifier:
    """A verifier without a judge: rule-based grading only."""
    verifier = EediRetentionVerifier()
    verifier.config = EediRetentionResourcesServerConfig(host="127.0.0.1", port=0, entrypoint="app.py", name="eedi")
    verifier.server_client = None
    verifier._load()
    return verifier


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=_fixture_server,
    request_model=EediRetentionVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    EediRetentionResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = EediRetentionResourcesServer.run_webserver()  # noqa: F401
