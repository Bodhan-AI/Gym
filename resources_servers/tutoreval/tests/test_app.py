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
    GRADES,
    VERDICT_SCHEMA,
    VERIFIER_FIXTURE,
    TutorEvalResourcesServer,
    TutorEvalVerifyRequest,
    parse_verdict,
    strip_reasoning,
)
from ..verifier_fixture import create_fixture_server, mock_judge_replies


SERVER_DIR = Path(__file__).resolve().parents[1]
EXAMPLES = [
    json.loads(line) for line in (SERVER_DIR / "data" / "example.jsonl").read_text(encoding="utf-8").splitlines()
]
OPEN_BOOK = next(row for row in EXAMPLES if row["verifier_metadata"]["setting"] == "open_book")
CLOSED_BOOK = next(row for row in EXAMPLES if row["verifier_metadata"]["setting"] == "closed_book")


def _response(text: str) -> dict[str, Any]:
    return {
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


def _request(row: dict[str, Any], answer: str) -> TutorEvalVerifyRequest:
    return TutorEvalVerifyRequest.model_validate({**row, "response": _response(answer)})


def _verdict(presentation: Any, correctness: Any) -> str:
    return json.dumps(
        {
            "presentation_explanation": "p",
            "presentation": presentation,
            "correctness_explanation": "c",
            "correctness": correctness,
        }
    )


def _sent_judge_body(post: AsyncMock, call: int = 0) -> dict[str, Any]:
    payload = post.await_args_list[call].kwargs["json"]
    return payload.model_dump(mode="json", exclude_none=True)


def test_verifier_fixture() -> None:
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE,
            reward_range=(0.0, 1.0),
            higher_is_better=True,
            determinism="stochastic",
        )
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (_verdict(3, 2.5), (3.0, 2.5)),
        ("```json\n" + _verdict(0, 0) + "\n```", (0.0, 0.0)),
        ('Thoughts. {"presentation": "1.5", "correctness": "2"} trailing', (1.5, 2.0)),
        (_verdict(1, 1) + " then " + _verdict(2, 3), (2.0, 3.0)),
        ("<think>" + _verdict(0, 0) + "</think>" + _verdict(3, 3), (3.0, 3.0)),
        (_verdict(3.5, 2), None),
        (_verdict(2, -0.5), None),
        (_verdict(2, 1.25), None),
        (_verdict(True, 2), None),
        (_verdict(2, "high"), None),
        (_verdict(2, None), None),
        ('{"presentation": 2}', None),
        ("PRESENTATION: fine. GRADE: 3/3\nCORRECTNESS: fine. GRADE: 3/3", None),
        ("", None),
    ],
)
def test_parse_verdict_grades(text: str, expected: tuple[float, float] | None) -> None:
    verdict = parse_verdict(text)
    if expected is None:
        assert verdict is None
    else:
        assert verdict is not None
        assert (verdict["presentation_grade"], verdict["correctness_grade"]) == expected


def test_parse_verdict_explanations() -> None:
    assert parse_verdict(_verdict(2, 1)) == {
        "presentation_grade": 2.0,
        "presentation_explanation": "p",
        "correctness_grade": 1.0,
        "correctness_explanation": "c",
    }
    assert parse_verdict('{"presentation": 2, "correctness": 1, "correctness_explanation": 7}') == {
        "presentation_grade": 2.0,
        "presentation_explanation": "",
        "correctness_grade": 1.0,
        "correctness_explanation": "",
    }


def test_strip_reasoning() -> None:
    assert strip_reasoning("<think>scratch</think>Answer") == "Answer"
    assert strip_reasoning("scratch without opening</think>Answer") == "Answer"
    assert strip_reasoning("<thinking>never closed") == ""
    assert strip_reasoning("plain") == "plain"


def test_schema_grades_are_half_points() -> None:
    assert GRADES == (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    assert VERDICT_SCHEMA["properties"]["correctness"]["enum"] == list(GRADES)


def test_open_book_judge_prompt_has_chapter_and_rubric() -> None:
    server = create_fixture_server()
    metadata = OPEN_BOOK["verifier_metadata"]
    post = mock_judge_replies(server, [_verdict(2.5, 1.5)])
    result = asyncio.run(server.verify(_request(OPEN_BOOK, "<think>hmm</think>Final answer.")))
    body = _sent_judge_body(post)
    prompt = body["messages"][0]["content"]
    assert prompt.startswith("Your task is to evaluate the teaching abilities")
    assert f'chapter used for this interaction: \n\n"""\n{metadata["chapter"]}\n"""' in prompt
    assert f'student\'s question: \n\n"""\n{metadata["question"]}\n"""' in prompt
    assert f"Key points to cover:\n{metadata['key_points']}\n" in prompt
    assert 'AI\'s answer:\n\n"""\nFinal answer.\n"""' in prompt and "hmm" not in prompt
    assert "GRADE: x/3" not in prompt and '"correctness": x' in prompt
    assert body["response_format"]["json_schema"]["schema"] == VERDICT_SCHEMA
    assert body["temperature"] == 0.0
    assert result.reward == pytest.approx(0.5)
    assert (result.presentation_grade, result.correctness_grade, result.judge_attempts) == (2.5, 1.5, 1)
    assert (result.task_id, result.setting, result.domain) == (metadata["task_id"], "open_book", metadata["domain"])
    assert (result.closed_book, result.misleading) == ("no", "no")


def test_closed_book_judge_prompt_has_no_chapter() -> None:
    server = create_fixture_server()
    post = mock_judge_replies(server, [_verdict(3, 3)])
    result = asyncio.run(server.verify(_request(CLOSED_BOOK, "Mules are usually sterile.")))
    prompt = _sent_judge_body(post)["messages"][0]["content"]
    assert prompt.startswith("You task is to evaluate")  # the source template's typo, kept verbatim
    assert "textbook chapter used for this interaction" not in prompt
    assert CLOSED_BOOK["verifier_metadata"]["question"] in prompt
    assert result.reward == 1.0 and result.closed_book == "yes" and result.setting == "closed_book"


def test_unstructured_judge() -> None:
    server = create_fixture_server()
    server.config.judge_structured_output = False
    post = mock_judge_replies(server, ["Here you go: " + _verdict(1, 0.5)])
    result = asyncio.run(server.verify(_request(CLOSED_BOOK, "answer")))
    assert "response_format" not in _sent_judge_body(post)
    assert result.reward == pytest.approx(0.5 / 3) and result.presentation_grade == 1.0


def test_unparseable_reply_is_retried_then_scored() -> None:
    server = create_fixture_server()
    post = mock_judge_replies(server, ["no json here", _verdict(2, 2)])
    result = asyncio.run(server.verify(_request(CLOSED_BOOK, "answer")))
    assert post.await_count == 2
    assert result.judge_attempts == 2 and result.reward == pytest.approx(2 / 3) and not result.mask_sample


def test_never_parseable_reply_masks_the_row() -> None:
    server = create_fixture_server()
    post = mock_judge_replies(server, ["garbage", _verdict(2, 4)])
    result = asyncio.run(server.verify(_request(CLOSED_BOOK, "answer")))
    assert post.await_count == server.config.judge_parse_attempts == 2
    assert result.mask_sample is True and result.failure_kind == JUDGE_UNPARSEABLE
    assert result.reward == 0.0 and result.correctness_grade is None and result.judge_output == _verdict(2, 4)


def test_empty_judge_choices_count_as_unparseable() -> None:
    server = create_fixture_server()
    server.config.judge_parse_attempts = 1
    reply = MagicMock(ok=True, status=200)
    reply.read = AsyncMock(
        return_value=json.dumps(
            {"id": "judge", "object": "chat.completion", "created": 0, "model": "judge", "choices": []}
        ).encode()
    )
    server.server_client.post = AsyncMock(return_value=reply)
    result = asyncio.run(server.verify(_request(CLOSED_BOOK, "answer")))
    assert result.mask_sample is True and result.failure_kind == JUDGE_UNPARSEABLE and result.judge_output == ""


def test_judge_outage_raises_a_typed_judge_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nemo_gym.verification.judge._judge_retry_wait_s", lambda attempt: 0)
    server = create_fixture_server()
    server.server_client.post = AsyncMock(side_effect=ConnectionError("judge down"))
    with pytest.raises(Exception) as caught:
        asyncio.run(server.verify(_request(CLOSED_BOOK, "answer")))
    assert is_judge_failure(caught.value)


def test_empty_answer_needs_no_judge() -> None:
    server = create_fixture_server()
    post = mock_judge_replies(server, [])
    result = asyncio.run(server.verify(_request(OPEN_BOOK, "<think>only thinking</think>   ")))
    assert post.await_count == 0
    assert result.reward == 0.0 and result.empty_response is True
    assert (result.presentation_grade, result.correctness_grade) == (0.0, 0.0)
    assert not result.mask_sample


def _rollout(reward: float, presentation: float | None, **extra: Any) -> dict[str, Any]:
    return {
        "reward": reward,
        "correctness_grade": reward * 3 if presentation is not None else None,
        "presentation_grade": presentation,
        "domain": "math",
        "difficulty": "easy",
        "misleading": "no",
        "answer_in_chapter": "yes",
        "closed_book": "no",
        **extra,
    }


def _metrics_server() -> TutorEvalResourcesServer:
    return TutorEvalResourcesServer.model_construct(config=create_fixture_server().config)


def test_compute_metrics_is_the_paper_score() -> None:
    tasks = [
        [_rollout(1.0, 3.0), _rollout(0.5, 1.5)],
        [_rollout(0.0, 0.0, domain="physics", difficulty="hard", misleading="yes", empty_response=True)],
        [_rollout(0.0, None, domain="physics", mask_sample=True)],
    ]
    metrics = _metrics_server().compute_metrics(tasks)
    # Task means 0.75 and 0.0 -> 37.5; the masked task is left out.
    assert metrics["pass@1[avg-of-2]/correctness"] == pytest.approx(37.5)
    assert metrics["pass@1[avg-of-2]/presentation"] == pytest.approx((0.75 + 0.0) / 2 * 100)
    assert metrics["by_domain/math/pass@1[avg-of-2]/correctness"] == pytest.approx(75.0)
    assert metrics["by_domain/physics/pass@1[avg-of-1]/correctness"] == 0.0
    assert any(name.startswith("by_misleading/yes/") for name in metrics)
    assert any(name.startswith("by_difficulty/hard/") for name in metrics)
    assert any(name.startswith("by_answer_in_chapter/yes/") for name in metrics)
    assert any(name.startswith("by_closed_book/no/") for name in metrics)
    assert metrics["correctness_grade/3_total"] == 1 and metrics["correctness_grade/1.5_total"] == 1
    assert metrics["correctness_grade/0_total"] == 1 and metrics["empty_response_total"] == 1

    key = _metrics_server().get_key_metrics(metrics)
    assert key["pass@1[avg-of-2]/correctness"] == metrics["pass@1[avg-of-2]/correctness"]
    assert "pass@1[avg-of-2]/presentation" in key
    assert "by_domain/math/pass@1[avg-of-2]/correctness" in key
    assert any(name.startswith("by_domain/physics/pass@1") for name in key)


def test_server_loads_judge_prompt_from_config(tmp_path: Path) -> None:
    prompt = tmp_path / "judge.yaml"
    prompt.write_text(
        yaml.safe_dump(
            {"open_book": "C={chapter} Q={question}", "closed_book": "Q={question} K={key_points} A={output}"}
        ),
        encoding="utf-8",
    )
    config = {
        **create_fixture_server().config.model_dump(),
        "judge_prompt_fpath": str(prompt),
        "judge_endpoint_max_concurrency": None,
    }
    server = TutorEvalResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    post = mock_judge_replies(server, [_verdict(3, 3)])
    asyncio.run(server.verify(_request(CLOSED_BOOK, "ans")))
    metadata = CLOSED_BOOK["verifier_metadata"]
    assert _sent_judge_body(post)["messages"][0]["content"] == (
        f"Q={metadata['question']} K={metadata['key_points']} A=ans"
    )


def test_configs_parse() -> None:
    config = yaml.safe_load((SERVER_DIR / "configs" / "tutoreval.yaml").read_text(encoding="utf-8"))
    server = config["tutoreval_resources_server"]["resources_servers"]["tutoreval"]
    assert server["judge_model_server"]["name"] in yaml.safe_load(
        (SERVER_DIR / "configs" / "tutoreval_judge_model.yaml").read_text(encoding="utf-8")
    )
    assert (SERVER_DIR / server["judge_prompt_fpath"]).is_file()
    assert server["judge_chat_create_params"]["temperature"] == 0.0
