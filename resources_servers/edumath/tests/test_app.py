# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from nemo_gym.client import ServerClient
from nemo_gym.core import JUDGE_UNPARSEABLE
from nemo_gym.verification import exercise_verifier_fixture, is_judge_failure

from ..app import (
    ERROR_SCHEMA,
    ERRORS,
    OTHER_ERROR,
    VERDICT_SCHEMA,
    VERIFIER_FIXTURE,
    EduMathResourcesServer,
    EduMathVerifyRequest,
    copy_similarity,
    lenient_parse,
    paper_parse,
    parse_error_type,
    parse_verdict,
    readability,
    strict_format_ok,
    strip_reasoning,
)
from ..verifier_fixture import create_fixture_server, mock_judge_replies


SERVER_DIR = Path(__file__).resolve().parents[1]
EXAMPLES = [
    json.loads(line) for line in (SERVER_DIR / "data" / "example.jsonl").read_text(encoding="utf-8").splitlines()
]
STANDARD = next(row for row in EXAMPLES if row["verifier_metadata"]["variant"] == "standard")
INTERESTS = next(row for row in EXAMPLES if row["verifier_metadata"]["variant"] == "interests")
GOOD = (
    "Question: A garden bed is 6 meters long and 4 meters wide. What is its area in square meters?\n\n"
    "Solution:\nThe area of a rectangle is length times width.\n6 x 4 = 24\nThe final answer is 24."
)
ERROR_REPLY = json.dumps({"error_type": "accuracy", "specific_error": "The final answer is wrong"})


def _response(text: str, usage: dict[str, Any] | None = None) -> dict[str, Any]:
    response = {
        "id": "policy",
        "created_at": 0,
        "model": "policy",
        "object": "response",
        "output": [
            {
                "id": "message",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": False,
        "tool_choice": "none",
        "tools": [],
    }
    if usage is not None:
        response["usage"] = usage
    return response


def _request(row: dict[str, Any], text: str, **response_fields: Any) -> EduMathVerifyRequest:
    return EduMathVerifyRequest.model_validate({**row, "response": _response(text, **response_fields)})


def _verdict(verdict: str, reasoning: str = "r") -> str:
    return json.dumps({"reasoning": reasoning, "verdict": verdict})


def _sent(post: AsyncMock, call: int = 0) -> dict[str, Any]:
    return post.await_args_list[call].kwargs["json"].model_dump(mode="json", exclude_none=True)


def _verify(row: dict[str, Any], text: str, replies: list[str], **config: Any) -> tuple[Any, AsyncMock]:
    server = create_fixture_server()
    for key, value in config.items():
        setattr(server.config, key, value)
    post = mock_judge_replies(server, replies)
    return asyncio.run(server.verify(_request(row, text))), post


def test_verifier_fixture() -> None:
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE, reward_range=(0.0, 1.0), higher_is_better=True, determinism="stochastic"
        )
    )


# --- parsing -------------------------------------------------------------------------------------------------------


def test_paper_parse_matches_generate_py() -> None:
    assert paper_parse("Question: Q?\nSolution:\nS.\nThe final answer is 3.  ") == ("Q?", "S.\nThe final answer is 3.")
    assert paper_parse("Question: Q? Solution: S") == ("Q?", " S")  # no newline: splits on "Solution:"
    assert paper_parse("no labels") == ("", "")
    # The text between the first and second "Question: " is the question, as in the source's split()[1].
    assert paper_parse("Question: A\nQuestion: B\nSolution:\nC")[0] == "A"


@pytest.mark.parametrize(
    ("text", "strict"),
    [
        (GOOD, True),
        ("Question: Q?\nSolution:\nIt is 3.", False),  # no final-answer sentence
        ("**Question:** Q?\n**Solution:**\nThe final answer is 3.", False),  # bold label: no "Question: "
        ("question: Q?\nsolution:\nThe final answer is 3.", False),  # the filter is case-sensitive
        ("Question: \nSolution:\nThe final answer is 3.", False),  # empty question
    ],
)
def test_strict_format(text: str, strict: bool) -> None:
    assert strict_format_ok(text) is strict


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (GOOD, ("A garden bed is 6 meters long and 4 meters wide. What is its area in square meters?", None)),
        ("**Question:** Q?\n\n**Solution:**\nS. The final answer is 3.", ("Q?", "S. The final answer is 3.")),
        ("### Problem: Q?\n### Answer: 3 apples", ("Q?", "3 apples")),
        ("QUESTION: Q?\nSOLUTION:\nS", ("Q?", "S")),
        ("Sam has 3 apples. How many?\n\nSolution: He has 3.", ("Sam has 3 apples. How many?", "He has 3.")),
        ("Intro text\nWord problem: Q?\nSolution: S", ("Q?", "S")),
        ("Question: Q?", None),  # no solution label
        ("Question: Q?\nSolution:   ", None),  # empty solution
        ("**Question:**\n**Solution:** S", None),  # empty question
        ("", None),
    ],
)
def test_lenient_parse(text: str, expected: tuple[str, str | None] | None) -> None:
    parsed = lenient_parse(text)
    if expected is None:
        assert parsed is None
    else:
        assert parsed is not None and parsed[0] == expected[0]
        if expected[1] is not None:
            assert parsed[1] == expected[1]


def test_strip_reasoning() -> None:
    assert strip_reasoning("<think>Question: draft</think>Question: final") == "Question: final"
    assert strip_reasoning("draft</think>kept") == "kept"
    assert strip_reasoning("<thinking>never closed") == ""


def test_copy_similarity_is_normalised_difflib_ratio() -> None:
    examples = ["Sam has 3 apples.", "A different question about trains."]
    assert copy_similarity("sam HAS 3 apples!!", examples) == 1.0
    assert copy_similarity("Sam has 4 apples.", examples) == pytest.approx(0.9375)
    assert copy_similarity("Totally unrelated words here", examples) < 0.5


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (_verdict("yes", "fine"), (True, "fine")),
        (_verdict("No."), (False, "r")),
        ("```json\n" + _verdict("YES") + "\n```", (True, "r")),
        ("Thinking... " + _verdict("no") + " then " + _verdict("yes"), (True, "r")),
        ('{"verdict": "yes", "reasoning": 5}', (True, "")),
        (_verdict("maybe"), None),
        ('{"verdict": true}', None),
        ('{"reasoning": "r"}', None),
        ("Yes. The question is high quality.", None),
        ("", None),
    ],
)
def test_parse_verdict(text: str, expected: tuple[bool, str] | None) -> None:
    assert parse_verdict(text) == expected


def test_parse_error_type() -> None:
    long_accuracy = ERRORS["accuracy"][1]
    assert parse_error_type(ERROR_REPLY) == ("accuracy", "The final answer is wrong")
    assert parse_error_type(
        json.dumps({"error_type": " Standards Alignment ", "specific_error": "it is too hard for the given topic(s)."})
    ) == ("standards alignment", "It is too hard for the given topic(s)")
    short = {
        "error_type": "accuracy",
        "specific_error": "The solution is too complicated for a student/teacher to read",
    }
    assert parse_error_type(json.dumps(short)) == ("accuracy", long_accuracy)
    assert parse_error_type(json.dumps({"error_type": "solvability", "specific_error": "Something else"})) == (
        "solvability",
        OTHER_ERROR,
    )
    # An alias of another criterion's error is not that criterion's error.
    wrong_alias = {**short, "error_type": "solvability"}
    assert parse_error_type(json.dumps(wrong_alias)) == ("solvability", OTHER_ERROR)
    assert parse_error_type(json.dumps({"error_type": "solvability", "specific_error": 3})) == (
        "solvability",
        OTHER_ERROR,
    )
    assert parse_error_type(json.dumps({"error_type": "grammar", "specific_error": "x"})) is None
    assert parse_error_type('{"error_type": "accuracy"}') is None


def test_readability_scores() -> None:
    scores = readability("Sam has 3 apples. He eats one. How many are left?")
    assert set(scores) == {"ari", "fkgl", "fre", "new_dale_chall", "smog", "words"}
    assert scores["words"] == 11.0 and scores["smog"] is not None
    short = readability("Sam has 3 apples. How many are left?")
    assert short["smog"] is None and short["fre"] > 0


# --- prompts -------------------------------------------------------------------------------------------------------


def test_judge_prompts_are_the_papers_with_a_json_instruction() -> None:
    prompts = yaml.safe_load((SERVER_DIR / "prompts" / "judge.yaml").read_text(encoding="utf-8"))
    mac = prompts["mac"]
    assert mac.startswith("You are an experienced elementary school teacher tasked with evaluating word problems")
    assert mac.count("Is this question high quality?") == 26  # 25 examples + the query
    assert mac.count("\nYes. ") + mac.count("\nYes,") == 2 and '"Yes." or "No."' not in mac
    assert mac.rstrip().endswith("Is this question high quality?") and '"verdict"' in mac
    assert "<start_of_turn>" not in mac and "<bos>" not in mac
    assert '"verdict"' in prompts["topic"] and "Topic: {topic}" in prompts["topic"]
    error = prompts["error_type"]
    assert error.rstrip().endswith("Evaluation: {evaluation}") and error.count("Error Type: ") == 8
    for criterion, errors in ERRORS.items():
        for text in errors:
            assert text in error, (criterion, text)
    assert ERROR_SCHEMA["properties"]["error_type"]["enum"] == list(ERRORS)


# --- verify --------------------------------------------------------------------------------------------------------


def test_strict_problem_accepted() -> None:
    metadata = STANDARD["verifier_metadata"]
    result, post = _verify(STANDARD, "<think>draft</think>" + GOOD, [_verdict("yes", "meets all")])
    body = _sent(post)
    prompt = body["messages"][0]["content"]
    assert f"Grade Level: {metadata['grade']}\n    \nMath Topic(s): \n{metadata['math_topic']}\n" in prompt
    assert "Question: A garden bed is 6 meters long" in prompt and "Solution:\nThe area of a rectangle" in prompt
    assert "draft" not in prompt
    assert body["response_format"]["json_schema"]["schema"] == VERDICT_SCHEMA and body["temperature"] == 0.0
    assert result.reward == 1.0 and result.lenient_reward == 1.0 and not result.mask_sample
    assert (result.strict_format, result.lenient_format, result.copy_of_example) == (True, True, False)
    assert (result.mac_pass, result.mac_reasoning, result.mac_attempts) == (True, "meets all", 1)
    assert result.topic_pass is None and result.error_type is None and result.error_analysis_status is None
    assert result.question_readability["words"] > 0 and result.task_id == metadata["task_id"]


def test_lenient_only_problem_scores_lenient_reward() -> None:
    text = "**Question:** Sam has 3 bags of 4 apples. How many apples?\n**Solution:** 3 x 4 = 12 apples."
    result, post = _verify(STANDARD, text, [_verdict("yes")])
    assert (
        post.await_count == 1
        and "Question: Sam has 3 bags of 4 apples. How many apples?" in (_sent(post)["messages"][0]["content"])
    )
    assert result.reward == 0.0 and result.lenient_reward == 1.0 and result.strict_format is False


def test_copy_of_a_prompt_example_scores_zero() -> None:
    copied = STANDARD["verifier_metadata"]["example_questions"][2]
    text = f"Question: {copied}\nSolution:\nThe final answer is 1."
    result, post = _verify(STANDARD, text, [_verdict("yes")])
    assert post.await_count == 1  # the grader is still asked, for the MaC rate
    assert result.copy_of_example is True and result.copy_similarity == 1.0
    assert result.reward == 0.0 and result.lenient_reward == 0.0 and result.mac_pass is True


def test_copy_threshold_is_configurable() -> None:
    copied = STANDARD["verifier_metadata"]["example_questions"][0]
    text = f"Question: {copied} Explain.\nSolution:\nThe final answer is 1."
    result, _ = _verify(STANDARD, text, [_verdict("yes")], copy_threshold=1.0)
    assert result.copy_of_example is False and result.reward == 1.0


def test_genuine_no_is_an_unmasked_zero_with_a_failure_reason() -> None:
    result, post = _verify(STANDARD, GOOD, [_verdict("no", "The answer is wrong."), ERROR_REPLY])
    error_prompt = _sent(post, 1)["messages"][0]["content"]
    assert error_prompt.endswith("Evaluation: The answer is wrong.")
    assert _sent(post, 1)["response_format"]["json_schema"]["schema"] == ERROR_SCHEMA
    assert result.reward == 0.0 and not result.mask_sample and result.mac_pass is False
    assert (result.error_type, result.specific_error, result.error_analysis_status) == (
        "accuracy",
        "The final answer is wrong",
        "ok",
    )


def test_error_analysis_can_be_disabled() -> None:
    result, post = _verify(STANDARD, GOOD, [_verdict("no")], error_analysis=False)
    assert post.await_count == 1 and result.error_analysis_status is None


def test_unparseable_error_analysis_keeps_the_score() -> None:
    result, post = _verify(STANDARD, GOOD, [_verdict("no"), "nonsense", '{"error_type": "grammar"}'])
    assert post.await_count == 3 and result.error_analysis_status == "unparseable"
    assert result.reward == 0.0 and not result.mask_sample and result.error_output == '{"error_type": "grammar"}'


def test_error_analysis_outage_keeps_the_score(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nemo_gym.verification.judge._judge_retry_wait_s", lambda attempt: 0)
    server = create_fixture_server()
    first = MagicMock(ok=True, status=200)
    first.read = AsyncMock(return_value=_completion(_verdict("no")))
    server.server_client.post = AsyncMock(side_effect=[first] + [ConnectionError("grader down")] * 10)
    result = asyncio.run(server.verify(_request(STANDARD, GOOD)))
    assert result.error_analysis_status == "judge_failed" and not result.mask_sample and result.mac_pass is False


def test_error_analysis_reraises_other_errors() -> None:
    server = create_fixture_server()
    server._call_judge = AsyncMock(side_effect=[_verdict("no"), KeyError("bug")])
    with pytest.raises(KeyError):
        asyncio.run(server.verify(_request(STANDARD, GOOD)))


def test_interest_row_needs_quality_and_topic() -> None:
    metadata = INTERESTS["verifier_metadata"]
    result, post = _verify(INTERESTS, GOOD, [_verdict("yes"), _verdict("no", "no turtles")])
    topic_prompt = _sent(post, 1)["messages"][0]["content"]
    assert f"Topic: {metadata['topic']}\n        \nQuestion: A garden bed" in topic_prompt
    assert "Solution" not in topic_prompt.split("Topic: ")[-1]  # the topic grader sees only the question
    assert (result.mac_pass, result.topic_pass, result.topic_reasoning) == (True, False, "no turtles")
    assert result.reward == 0.0 and result.lenient_reward == 0.0 and result.variant == "interests"
    both, _ = _verify(INTERESTS, GOOD, [_verdict("yes"), _verdict("yes")])
    assert both.reward == 1.0


def test_interest_row_mac_no_still_asks_topic_and_failure_reason() -> None:
    result, post = _verify(INTERESTS, GOOD, [_verdict("no"), _verdict("yes"), ERROR_REPLY])
    assert post.await_count == 3 and result.topic_pass is True and result.error_type == "accuracy"


def test_unparseable_mac_masks_the_row() -> None:
    result, post = _verify(STANDARD, GOOD, ["no json", _verdict("perhaps")])
    assert post.await_count == 2
    assert result.mask_sample is True and result.failure_kind == JUDGE_UNPARSEABLE
    assert result.mac_output == _verdict("perhaps") and result.mac_attempts == 2 and result.mac_pass is None
    assert "mac:" in result.failure_reason


def test_retry_after_unparseable_reply() -> None:
    result, post = _verify(STANDARD, GOOD, ["no json", _verdict("yes")])
    assert post.await_count == 2 and result.mac_attempts == 2 and result.reward == 1.0


def test_unparseable_topic_masks_the_row() -> None:
    result, _ = _verify(INTERESTS, GOOD, [_verdict("yes"), "x", "y"])
    assert result.mask_sample is True and result.failure_kind == JUDGE_UNPARSEABLE
    assert result.topic_output == "y" and result.mac_pass is True


def _completion(text: str) -> bytes:
    from ..verifier_fixture import fixture_judge_completion

    return fixture_judge_completion(text).model_dump_json().encode()


def test_grader_outage_raises_a_typed_judge_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nemo_gym.verification.judge._judge_retry_wait_s", lambda attempt: 0)
    server = create_fixture_server()
    server.server_client.post = AsyncMock(side_effect=ConnectionError("grader down"))
    with pytest.raises(Exception) as caught:
        asyncio.run(server.verify(_request(STANDARD, GOOD)))
    assert is_judge_failure(caught.value)


def test_empty_grader_choices_count_as_unparseable() -> None:
    server = create_fixture_server()
    server.config.judge_parse_attempts = 1
    reply = MagicMock(ok=True, status=200)
    reply.read = AsyncMock(
        return_value=json.dumps(
            {"id": "judge", "object": "chat.completion", "created": 0, "model": "judge", "choices": []}
        ).encode()
    )
    server.server_client.post = AsyncMock(return_value=reply)
    result = asyncio.run(server.verify(_request(STANDARD, GOOD)))
    assert result.mask_sample is True and result.mac_output == ""


def test_unstructured_grader() -> None:
    result, post = _verify(STANDARD, GOOD, ["Sure: " + _verdict("yes")], judge_structured_output=False)
    assert "response_format" not in _sent(post) and result.reward == 1.0


def test_no_problem_scores_zero_without_a_grader_call() -> None:
    result, post = _verify(STANDARD, "<think>Question: draft\nSolution: x</think>I cannot help.", [])
    assert post.await_count == 0 and result.reward == 0.0 and not result.mask_sample
    assert (result.lenient_format, result.strict_format, result.mac_pass) == (False, False, None)


def test_output_tokens_from_usage() -> None:
    server = create_fixture_server()
    mock_judge_replies(server, [_verdict("yes")])
    usage = {
        "input_tokens": 10,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 77,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 87,
    }
    result = asyncio.run(server.verify(_request(STANDARD, GOOD, usage=usage)))
    assert result.output_tokens == 77


# --- metrics -------------------------------------------------------------------------------------------------------


def _rollout(reward: float, **extra: Any) -> dict[str, Any]:
    return {
        "reward": reward,
        "lenient_reward": reward,
        "mac_pass": bool(reward),
        "strict_format": True,
        "lenient_format": True,
        "copy_of_example": False,
        "variant": "standard",
        "question_readability": {
            "ari": 4.0,
            "fkgl": 3.0,
            "fre": 80.0,
            "new_dale_chall": 6.0,
            "smog": None,
            "words": 20,
        },
        "solution_readability": {
            "ari": 6.0,
            "fkgl": 5.0,
            "fre": 70.0,
            "new_dale_chall": 7.0,
            "smog": 8.0,
            "words": 40,
        },
        "output_tokens": 100,
        **extra,
    }


def _metrics_server() -> EduMathResourcesServer:
    return EduMathResourcesServer.model_construct(config=create_fixture_server().config)


def test_compute_metrics() -> None:
    failed = {"mac_pass": False, "error_analysis_status": "ok"}
    tasks = [
        [_rollout(1.0), _rollout(0.0, lenient_reward=1.0, mac_pass=True, strict_format=False)],
        [_rollout(0.0, **failed, error_type="accuracy", specific_error="The final answer is wrong")],
        [_rollout(0.0, **failed, error_type="solvability", specific_error="other", copy_of_example=True)],
        [_rollout(0.0, mac_pass=False, error_analysis_status="judge_failed")],
        [_rollout(0.0, mask_sample=True, mac_pass=None)],
    ]
    metrics = _metrics_server().compute_metrics(tasks)
    # Task means: 0.5, 0, 0, 0 -> 12.5; the masked task is left out.
    assert metrics["pass@1[avg-of-2]/edumath"] == pytest.approx(12.5)
    assert metrics["pass@1[avg-of-2]/lenient"] == pytest.approx(25.0)
    assert metrics["pass@1[avg-of-2]/mac"] == pytest.approx(25.0)
    assert "pass@1[avg-of-2]/topic" not in metrics
    assert (metrics["masked_total"], metrics["rollouts_total"]) == (1, 5)
    assert metrics["strict_format_rate"] == pytest.approx(80.0) and metrics["copy_of_example_rate"] == 20.0
    assert (metrics["mac_fail_total"], metrics["error_analysis_missing_total"]) == (3, 1)
    assert metrics["error_type/accuracy"] == 50.0 and metrics["error_type/solvability"] == 50.0
    assert metrics["specific_error/accuracy/The final answer is wrong"] == 100.0
    assert metrics["readability/question/fre_mean"] == 80.0 and "readability/question/smog_mean" not in metrics
    assert metrics["readability/solution/smog_mean"] == 8.0 and metrics["output_tokens_mean"] == 100.0

    key = _metrics_server().get_key_metrics(metrics)
    assert key["pass@1[avg-of-2]/edumath"] == metrics["pass@1[avg-of-2]/edumath"]
    assert {"pass@1[avg-of-2]/lenient", "strict_format_rate", "copy_of_example_rate", "masked_total"} <= set(key)


def test_compute_metrics_interests_topic_rate() -> None:
    tasks = [[_rollout(1.0, variant="interests", topic_pass=True)], [_rollout(0.0, variant="interests")]]
    metrics = _metrics_server().compute_metrics(tasks)
    assert metrics["pass@1[avg-of-1]/topic"] == 50.0 and metrics["pass@1[avg-of-1]/edumath"] == 50.0


# --- configuration -------------------------------------------------------------------------------------------------


def test_server_loads_judge_prompt_from_config(tmp_path: Path) -> None:
    prompt = tmp_path / "judge.yaml"
    prompt.write_text(
        yaml.safe_dump({"mac": "G={grade} Q={question} S={solution} T={math_topic}", "topic": "x", "error_type": "y"}),
        encoding="utf-8",
    )
    config = {
        **create_fixture_server().config.model_dump(),
        "judge_prompt_fpath": str(prompt),
        "judge_endpoint_max_concurrency": None,
    }
    server = EduMathResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    post = mock_judge_replies(server, [_verdict("yes")])
    asyncio.run(server.verify(_request(STANDARD, GOOD)))
    metadata = STANDARD["verifier_metadata"]
    assert _sent(post)["messages"][0]["content"].startswith(f"G={metadata['grade']} Q=A garden bed")


def test_configs_parse() -> None:
    config = yaml.safe_load((SERVER_DIR / "configs" / "edumath.yaml").read_text(encoding="utf-8"))
    server = config["edumath_resources_server"]["resources_servers"]["edumath"]
    judge = yaml.safe_load((SERVER_DIR / "configs" / "edumath_judge_model.yaml").read_text(encoding="utf-8"))
    assert server["judge_model_server"]["name"] in judge
    assert "resources_servers/edumath/configs/edumath_judge_model.yaml" in config["config_paths"]
    assert (SERVER_DIR / server["judge_prompt_fpath"]).is_file()
    assert server["judge_chat_create_params"]["temperature"] == 0.0
    assert (server["copy_threshold"], server["judge_parse_attempts"]) == (0.95, 2)
