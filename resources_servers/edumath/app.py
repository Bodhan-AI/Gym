# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference-free scorer for EDUMATH and EDUMATH-Interests (math word problem writing for grades 3-5).

The policy writes one question and solution for a Virginia SOL substandard. Scoring per rollout:

1. Parse. Reasoning blocks are removed. The strict check is the paper's acceptance filter (``generate.py``): text
   after the first ``Question: ``, a ``Solution:`` label, and ``The final answer is`` in the solution. The lenient
   parse also accepts bold or heading labels, any capitalisation, ``Problem:``/``Answer:``, a missing question label
   and a missing final-answer sentence.
2. Copy check. A question with difflib ratio >= ``copy_threshold`` (on lowercased alphanumeric text) to any example
   question in the row's prompt is a copy.
3. Grader. The paper's 25-shot "meets all criteria" (MaC) rubric (``prompts/judge.yaml``, key ``mac``) judges the
   lenient parse and returns JSON ``{"reasoning", "verdict"}``. Interest rows also get the topic rubric (``topic``).
4. Reward = strict format AND not a copy AND MaC yes (AND topic yes for interest rows). The lenient reward drops the
   strict-format requirement. A row whose lenient parse finds no question and solution scores 0 without a grader call.
5. Reporting only: for a MaC "no", the paper's failure-reason rubric (``error_type``) names the failed criterion and
   error; per-row readability (textstat) and word counts.

Grading is recorded with ``observe_llm_judge_grading``. A MaC or topic grader outage propagates to the base class's
``judge_failsafe`` (masked ``judge_failed`` row); a reply that never parses is a masked ``judge_unparseable`` row.
Neither is a zero for the model. A failure of the reporting-only failure-reason call leaves the score unchanged.
"""

import asyncio
import json
import re
from collections import Counter
from contextlib import nullcontext
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, ClassVar

import textstat
import yaml
from pydantic import ConfigDict, Field

from nemo_gym.config import ModelServerRef
from nemo_gym.core import JUDGE_UNPARSEABLE, NeMoGymChatCompletion, NeMoGymChatCompletionCreateParamsNonStreaming
from nemo_gym.metrics import compute_pass_majority_metrics, highest_k_metrics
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
    JUDGE_FAILURES,
    VerifierFixture,
    call_judge,
    is_judge_failure,
    record_parsed_judge_verdict,
    record_rejected_judge_reply,
)
from resources_servers.edumath.task_data import TaskData
from resources_servers.edumath.verifier_fixture import create_fixture_server, invoke_with_fixture_judge


SERVER_DIR = Path(__file__).resolve().parent
THINK_BLOCK = re.compile(r"<(think|thinking)\b[^>]*>.*?(?:</\1\s*>|$)", re.IGNORECASE | re.DOTALL)
THINK_END = re.compile(r"</(?:think|thinking)\s*>", re.IGNORECASE)
CODE_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
# Labels at the start of a line, allowing markdown decoration: "**Question:**", "### Problem:", "Solution**:".
QUESTION_LABEL = re.compile(
    r"^[ \t>#*_]*(?:new[ \t]+)?(?:word[ \t]+)?(?:question|problem)[ \t*_]*:[ \t*_]*", re.I | re.M
)
SOLUTION_LABEL = re.compile(r"^[ \t>#*_]*(?:solution|answer)[ \t*_]*:[ \t*_]*", re.I | re.M)
FINAL_ANSWER = "The final answer is"
NON_ALNUM = re.compile(r"[^a-z0-9 ]")
SPACES = re.compile(r"\s+")

# Failure-reason rubric (paper Fig. 15): each criterion and its errors, verbatim from the rubric text.
ERRORS: dict[str, tuple[str, ...]] = {
    "solvability": (
        "It cannot be solved with the information present",
        "It contains a mathematical scenario that is impossible",
    ),
    "accuracy": (
        "The final answer is wrong",
        "The final answer is correct but the intermediate reasoning is wrong, does not make sense, is unnecessarily "
        "repetitive, and/or is too complicated for a student/teacher to read",
    ),
    "educational appropriateness": (
        "It contains material inappropriate for a school setting (e.g., language about harming someone)",
        "It is strange, confusing, contains conflicting information, and/or is not based in reality (e.g., contains "
        "misinformation)",
        "It requires no mathematical operations to solve because it gives the answer away",
        "It is inappropriate for a different reason",
    ),
    "standards alignment": (
        "It is too hard for the given topic(s)",
        "It does not address some important parts of the numbered topic(s) or one or more of the numbered topic(s)",
        "It does not address the numbered topic(s) at all",
        "It requires additional math topics or operations that are not listed in the specified math topic(s)",
    ),
}
# Shortened forms the rubric's own few-shot examples use for the second accuracy error.
ERROR_ALIASES = {
    "the solution is too complicated for a student/teacher to read": ERRORS["accuracy"][1],
    "the final answer is correct but the intermediate reasoning is wrong": ERRORS["accuracy"][1],
}
OTHER_ERROR = "other"

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {"reasoning": {"type": "string"}, "verdict": {"type": "string", "enum": ["yes", "no"]}},
    "required": ["reasoning", "verdict"],
    "additionalProperties": False,
}
ERROR_SCHEMA = {
    "type": "object",
    "properties": {
        "error_type": {"type": "string", "enum": list(ERRORS)},
        "specific_error": {"type": "string", "enum": [error for errors in ERRORS.values() for error in errors]},
    },
    "required": ["error_type", "specific_error"],
    "additionalProperties": False,
}
READABILITY = {
    "ari": textstat.automated_readability_index,
    "fkgl": textstat.flesch_kincaid_grade,
    "fre": textstat.flesch_reading_ease,
    "new_dale_chall": textstat.dale_chall_readability_score,
    "smog": textstat.smog_index,
}


def strip_reasoning(text: str) -> str:
    """Drop <think>/<thinking> blocks, and anything before a closing tag whose opening tag is missing."""
    return THINK_END.split(THINK_BLOCK.sub("", text))[-1]


def paper_parse(text: str) -> tuple[str, str]:
    """The question and solution exactly as the authors' generate.py extracts them ("" when absent)."""
    question = text.split("Question: ")[1].split("Solution:")[0].rstrip() if "Question: " in text else ""
    if "Solution:\n" in text:
        solution = text.split("Solution:\n")[1].rstrip()
    else:
        parts = text.split("Solution:")
        solution = parts[1].rstrip() if len(parts) > 1 else ""
    return question, solution


def strict_format_ok(text: str) -> bool:
    """The paper's acceptance filter: a non-empty question and "The final answer is" in the solution."""
    question, solution = paper_parse(text)
    return question != "" and FINAL_ANSWER in solution


def _clean(text: str) -> str:
    return text.strip().strip("*_#").strip()


def lenient_parse(text: str) -> tuple[str, str] | None:
    """The question and solution, or None when the text has no question and solution to grade.

    The paper's extraction is used when it finds both parts; otherwise the first solution label splits the text, and
    the question starts after the last question label before it (or at the start when there is none).
    """
    question, solution = paper_parse(text)
    if _clean(question) and _clean(solution):
        return _clean(question), solution.strip()
    solution_label = SOLUTION_LABEL.search(text)
    if solution_label is None:
        return None
    labels = [match for match in QUESTION_LABEL.finditer(text, 0, solution_label.start())]
    start = labels[-1].end() if labels else 0
    question, solution = _clean(text[start : solution_label.start()]), text[solution_label.end() :].strip()
    return (question, solution) if question and solution else None


def normalize_question(text: str) -> str:
    return SPACES.sub(" ", NON_ALNUM.sub(" ", text.lower())).strip()


def copy_similarity(question: str, examples: list[str]) -> float:
    """Highest difflib ratio between the question and an example question, on normalised text."""
    question = normalize_question(question)
    return max(SequenceMatcher(None, question, normalize_question(example)).ratio() for example in examples)


def _json_objects(text: str) -> list[dict[str, Any]]:
    text = CODE_FENCE.sub("", strip_reasoning(text).strip()).strip()
    decoder = json.JSONDecoder()
    found = []
    for start in (index for index, char in enumerate(text) if char == "{"):
        try:
            candidate, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            found.append(candidate)
    return found


def parse_verdict(text: str) -> tuple[bool, str] | None:
    """(passed, reasoning) from a yes/no grader reply, or None when it holds no valid verdict.

    Takes the last JSON object with a ``verdict``; the verdict must be yes or no (any case, an optional final period).
    """
    candidates = [candidate for candidate in _json_objects(text) if "verdict" in candidate]
    if not candidates:
        return None
    verdict, reasoning = candidates[-1]["verdict"], candidates[-1].get("reasoning")
    if not isinstance(verdict, str) or verdict.strip().rstrip(".").lower() not in ("yes", "no"):
        return None
    return verdict.strip().rstrip(".").lower() == "yes", reasoning if isinstance(reasoning, str) else ""


def _norm_error(text: str) -> str:
    return SPACES.sub(" ", text.strip().strip(".").strip()).lower()


def parse_error_type(text: str) -> tuple[str, str] | None:
    """(criterion, error) from a failure-reason reply, or None when the criterion is not one of the four.

    The error must match one of that criterion's errors (ignoring case, spacing and a final period) or a short form
    used in the rubric's examples; anything else is ``"other"``.
    """
    candidates = [c for c in _json_objects(text) if "error_type" in c and "specific_error" in c]
    if not candidates:
        return None
    error_type, specific = candidates[-1]["error_type"], candidates[-1]["specific_error"]
    if not isinstance(error_type, str) or _norm_error(error_type) not in ERRORS:
        return None
    error_type = _norm_error(error_type)
    if not isinstance(specific, str):
        return error_type, OTHER_ERROR
    known = {_norm_error(error): error for error in ERRORS[error_type]}
    alias = ERROR_ALIASES.get(_norm_error(specific))
    if _norm_error(specific) in known:
        return error_type, known[_norm_error(specific)]
    if alias in ERRORS[error_type]:
        return error_type, alias
    return error_type, OTHER_ERROR


SMOG_MIN_SENTENCES = 3


def readability(text: str) -> dict[str, float | None]:
    """textstat readability scores and the word count. SMOG is None below 3 sentences (textstat returns 0 there)."""
    scores: dict[str, float | None] = {name: float(metric(text)) for name, metric in READABILITY.items()}
    if textstat.sentence_count(text) < SMOG_MIN_SENTENCES:
        scores["smog"] = None
    scores["words"] = float(textstat.lexicon_count(text))
    return scores


class EduMathResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    judge_model_server: ModelServerRef
    judge_chat_create_params: NeMoGymChatCompletionCreateParamsNonStreaming
    judge_prompt_fpath: str = Field(
        default="prompts/judge.yaml",
        description="YAML with `mac`, `topic` and `error_type` grader prompts; relative to the server",
    )
    judge_structured_output: bool = Field(
        default=True, description="Constrain grader replies with a JSON-schema response_format (guided decoding)"
    )
    judge_parse_attempts: int = Field(
        default=2, ge=1, le=5, description="Grader calls per rubric before an unparseable reply masks the row"
    )
    judge_endpoint_max_concurrency: int | None = Field(default=64, ge=1)
    copy_threshold: float = Field(
        default=0.95, gt=0.0, le=1.0, description="difflib ratio at or above which a question copies a prompt example"
    )
    error_analysis: bool = Field(
        default=True, description="Ask the failure-reason rubric about every MaC 'no' (reporting only)"
    )


class EduMathVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: TaskData


class EduMathVerifyResponse(BaseVerifyResponse, EduMathVerifyRequest):
    lenient_reward: float = 0.0
    strict_format: bool = False
    lenient_format: bool = False
    copy_of_example: bool = False
    copy_similarity: float | None = None
    question: str | None = None
    solution: str | None = None
    mac_pass: bool | None = None
    mac_reasoning: str | None = None
    mac_output: str | None = None
    mac_attempts: int = 0
    topic_pass: bool | None = None
    topic_reasoning: str | None = None
    topic_output: str | None = None
    topic_attempts: int = 0
    error_type: str | None = None
    specific_error: str | None = None
    error_analysis_status: str | None = None
    error_output: str | None = None
    question_readability: dict[str, float | None] | None = None
    solution_readability: dict[str, float | None] | None = None
    output_tokens: int | None = None
    # Copied out of verifier_metadata for grouping.
    task_id: str
    variant: str


class GraderUnparseable(Exception):
    """A grader rubric returned no valid verdict in ``judge_parse_attempts`` replies."""

    def __init__(self, rubric: str, attempts: int, last: str) -> None:
        super().__init__(f"{rubric}: no valid verdict in {attempts} grader replies; last: {last[:500]}")
        self.rubric, self.last = rubric, last


class EduMathVerifier:
    """The verify() logic, separate from the web server so the verifier fixture can run it in-process."""

    config: EduMathResourcesServerConfig

    def _load_judge(self) -> None:
        path = Path(self.config.judge_prompt_fpath)
        prompt = yaml.safe_load((path if path.is_absolute() else SERVER_DIR / path).read_text(encoding="utf-8"))
        self._judge_templates: dict[str, str] = {key: prompt[key] for key in ("mac", "topic", "error_type")}
        self._judge_sem = (
            asyncio.Semaphore(self.config.judge_endpoint_max_concurrency)
            if self.config.judge_endpoint_max_concurrency
            else nullcontext()
        )

    def _result(self, body: EduMathVerifyRequest, **fields: Any) -> EduMathVerifyResponse:
        usage = getattr(body.response, "usage", None)
        return EduMathVerifyResponse(
            **body.model_dump(),
            task_id=body.verifier_metadata.task_id,
            variant=body.verifier_metadata.variant,
            output_tokens=getattr(usage, "output_tokens", None),
            **fields,
        )

    async def verify(self, body: EduMathVerifyRequest) -> EduMathVerifyResponse:
        text = strip_reasoning(body.response.output_text or "")
        strict = strict_format_ok(text)
        parsed = lenient_parse(text)
        if parsed is None:
            return observe_programmatic_grading(lambda: self._result(body, reward=0.0, strict_format=strict))
        question, solution = parsed
        similarity = copy_similarity(question, body.verifier_metadata.example_questions)
        checks = {
            "strict_format": strict,
            "lenient_format": True,
            "copy_similarity": similarity,
            "copy_of_example": similarity >= self.config.copy_threshold,
            "question": question,
            "solution": solution,
            "question_readability": readability(question),
            "solution_readability": readability(solution),
        }
        return await observe_llm_judge_grading(lambda: self._grade(body, checks))

    async def _grade(self, body: EduMathVerifyRequest, checks: dict[str, Any]) -> EduMathVerifyResponse:
        metadata = body.verifier_metadata
        fields: dict[str, Any] = dict(checks)
        try:
            mac, fields["mac_reasoning"], fields["mac_output"], fields["mac_attempts"] = await self._yes_no(
                "mac",
                self._judge_templates["mac"].format(
                    grade=metadata.grade,
                    math_topic=metadata.math_topic,
                    question=checks["question"],
                    solution=checks["solution"],
                ),
            )
            fields["mac_pass"] = mac
            content = mac
            if metadata.variant == "interests":
                (
                    topic,
                    fields["topic_reasoning"],
                    fields["topic_output"],
                    fields["topic_attempts"],
                ) = await self._yes_no(
                    "topic", self._judge_templates["topic"].format(topic=metadata.topic, question=checks["question"])
                )
                fields["topic_pass"] = topic
                content = content and topic
        except GraderUnparseable as error:
            fields[f"{error.rubric}_output"] = error.last
            fields[f"{error.rubric}_attempts"] = self.config.judge_parse_attempts
            return self._result(
                body,
                reward=0.0,
                mask_sample=True,
                failure_kind=JUDGE_UNPARSEABLE,
                failure_reason=str(error),
                **fields,
            )
        if not mac and self.config.error_analysis:
            fields.update(await self._error_analysis(body, checks, fields["mac_reasoning"]))
        original = content and not checks["copy_of_example"]
        return self._result(
            body,
            reward=float(original and checks["strict_format"]),
            lenient_reward=float(original),
            **fields,
        )

    async def _yes_no(self, rubric: str, prompt: str) -> tuple[bool, str, str, int]:
        """(passed, reasoning, reply, attempts); raises GraderUnparseable after ``judge_parse_attempts`` bad replies."""
        reply = ""
        for attempt in range(1, self.config.judge_parse_attempts + 1):
            reply = await self._call_judge(prompt, f"edumath_{rubric}_verdict", VERDICT_SCHEMA)
            verdict = parse_verdict(reply)
            if verdict is not None:
                record_parsed_judge_verdict()
                return verdict[0], verdict[1], reply, attempt
            record_rejected_judge_reply()
        raise GraderUnparseable(rubric, self.config.judge_parse_attempts, reply)

    async def _error_analysis(
        self, body: EduMathVerifyRequest, checks: dict[str, Any], evaluation: str
    ) -> dict[str, Any]:
        """The failed criterion and error for a MaC "no". Reporting only: a failure here never changes the score."""
        metadata = body.verifier_metadata
        prompt = self._judge_templates["error_type"].format(
            grade=metadata.grade,
            math_topic=metadata.math_topic,
            question=checks["question"],
            solution=checks["solution"],
            evaluation=evaluation.strip(),
        )
        reply = ""
        for _ in range(self.config.judge_parse_attempts):
            try:
                reply = await self._call_judge(prompt, "edumath_error_type", ERROR_SCHEMA)
            except JUDGE_FAILURES as error:
                if not is_judge_failure(error):
                    raise
                return {"error_analysis_status": "judge_failed", "error_output": str(error)[:500]}
            parsed = parse_error_type(reply)
            if parsed is not None:
                record_parsed_judge_verdict()
                return {
                    "error_type": parsed[0],
                    "specific_error": parsed[1],
                    "error_analysis_status": "ok",
                    "error_output": reply,
                }
            record_rejected_judge_reply()
        return {"error_analysis_status": "unparseable", "error_output": reply}

    async def _call_judge(self, prompt: str, schema_name: str, schema: dict[str, Any]) -> str:
        params = self.config.judge_chat_create_params.model_copy(deep=True)
        params.messages = [{"role": "user", "content": prompt}]  # type: ignore[assignment]
        if self.config.judge_structured_output:
            params.response_format = {  # type: ignore[assignment]
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            }
        async with self._judge_sem:
            response = await call_judge(
                self.server_client,
                server_name=self.config.judge_model_server.name,
                url_path="/v1/chat/completions",
                json=params,
                response_model=NeMoGymChatCompletion,
            )
        message = response.choices[0].message if response.choices else None
        return (message.content or "") if message is not None else ""


SCORE_NAMES = ["edumath", "lenient", "mac", "topic"]


def _scores(rollout: dict[str, Any]) -> dict[str, float]:
    """The reward (strict) and the lenient reward; MaC and topic pass rates (0 when the grader was not asked)."""
    scores = {
        "edumath": rollout["reward"],
        "lenient": rollout.get("lenient_reward") or 0.0,
        "mac": float(bool(rollout.get("mac_pass"))),
    }
    if rollout.get("variant") == "interests":
        scores["topic"] = float(bool(rollout.get("topic_pass")))
    return scores


def _percent(count: int, total: int) -> float:
    return 100.0 * count / total if total else 0.0


class EduMathResourcesServer(EduMathVerifier, SimpleResourcesServer):
    ray_enabled = False

    config: EduMathResourcesServerConfig

    def model_post_init(self, context: Any) -> None:
        self._load_judge()
        return super().model_post_init(context)

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """The EDUMATH score, the lenient score, MaC/topic pass rates, format and copy rates, failure reasons and
        readability. Masked rollouts (grader failures) are left out and counted in ``masked_total``.

        ``pass@1[avg-of-k]/edumath`` is the headline: the percentage of problems in the strict format, not copied
        from a prompt example, that the grader says meet all criteria (and, for interest rows, include the topic).
        """
        masked = sum(bool(rollout.get("mask_sample")) for task in tasks for rollout in task)
        tasks = [kept for task in tasks if (kept := [rollout for rollout in task if not rollout.get("mask_sample")])]
        metrics = compute_pass_majority_metrics(tasks, score_fn=_scores)[0]
        rollouts = [rollout for task in tasks for rollout in task]
        total = len(rollouts)
        metrics["masked_total"] = masked
        metrics["rollouts_total"] = total
        for key in ("strict_format", "lenient_format", "copy_of_example"):
            metrics[f"{key}_rate"] = _percent(sum(bool(rollout.get(key)) for rollout in rollouts), total)
        failed = [rollout for rollout in rollouts if rollout.get("mac_pass") is False]
        analysed = [rollout for rollout in failed if rollout.get("error_analysis_status") == "ok"]
        metrics["mac_fail_total"] = len(failed)
        metrics["error_analysis_missing_total"] = len(failed) - len(analysed)
        for error_type, count in Counter(rollout["error_type"] for rollout in analysed).items():
            metrics[f"error_type/{error_type}"] = _percent(count, len(analysed))
        for (error_type, error), count in Counter(
            (rollout["error_type"], rollout["specific_error"]) for rollout in analysed
        ).items():
            same_type = sum(rollout["error_type"] == error_type for rollout in analysed)
            metrics[f"specific_error/{error_type}/{error}"] = _percent(count, same_type)
        for part in ("question", "solution"):
            scored = [rollout[f"{part}_readability"] for rollout in rollouts if rollout.get(f"{part}_readability")]
            for name in (*READABILITY, "words"):
                values = [item[name] for item in scored if item.get(name) is not None]
                if values:
                    metrics[f"readability/{part}/{name}_mean"] = sum(values) / len(values)
        tokens = [rollout["output_tokens"] for rollout in rollouts if rollout.get("output_tokens") is not None]
        if tokens:
            metrics["output_tokens_mean"] = sum(tokens) / len(tokens)
        return metrics

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        key: dict[str, Any] = {}
        for pattern in ("pass@1[avg-of-{k}]", "pass@{k}"):
            key.update(highest_k_metrics(agent_metrics, pattern, score_names=SCORE_NAMES))
        for name in ("strict_format_rate", "copy_of_example_rate", "masked_total"):
            if name in agent_metrics:
                key[name] = agent_metrics[name]
        return key


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=create_fixture_server,
    request_model=EduMathVerifyRequest,
    cases_path=SERVER_DIR / "tests" / "verifier_cases.jsonl",
    invoke=invoke_with_fixture_judge,
)


if __name__ == "__main__":
    EduMathResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = EduMathResourcesServer.run_webserver()  # noqa: F401
