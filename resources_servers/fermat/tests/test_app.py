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
    NO_SEPARATE_REASONING,
    VERIFIER_FIXTURE,
    FermatResourcesServer,
    FermatVerifyRequest,
    detection_metrics,
    parse_error_flag,
    parse_verdict,
    predicts_no_error,
    split_prediction,
    strip_reasoning,
    verdict_schema,
)
from ..verifier_fixture import create_fixture_server, mock_judge_replies


SERVER_DIR = Path(__file__).resolve().parents[1]
EXAMPLES = {
    row["verifier_metadata"]["task_id"]: row
    for row in (json.loads(line) for line in (SERVER_DIR / "data" / "example.jsonl").read_text().splitlines())
}
ED_ERROR = EXAMPLES["ed/img_521_pert_2.2"]
ED_CORRECT = EXAMPLES["ed/img_608_pert_5.2"]
EL_ERROR = EXAMPLES["el/img_528_pert_4.6"]
EC_ERROR = EXAMPLES["ec/img_477_pert_1.4"]
EC_CORRECT = EXAMPLES["ec/img_592_pert_5.1"]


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


def _request(row: dict[str, Any], answer: str) -> FermatVerifyRequest:
    return FermatVerifyRequest.model_validate({**row, "response": _response(answer)})


def _el(score: Any) -> str:
    return json.dumps({"reasoning": "r", "is_error_location_correct": score})


def _ec(score: Any) -> str:
    return json.dumps({"reasoning": "r", "is_error_correction_accurate": score})


def _sent_judge_body(post: AsyncMock, call: int = 0) -> dict[str, Any]:
    return post.await_args_list[call].kwargs["json"].model_dump(mode="json", exclude_none=True)


def _image(row: dict[str, Any]) -> str:
    return row["responses_create_params"]["input"][-1]["content"][1]["image_url"]


def test_verifier_fixture() -> None:
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE, reward_range=(0.0, 1.0), higher_is_better=True, determinism="stochastic"
        )
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("**Reasoning:** fine\n**Error:** 1", 1),
        ("**Reasoning:** fine\n\n**Error:** 0", 0),
        ("Reasoning: x\nError: 1", 1),
        ("**Error**: <0>", 0),
        ("**Error:** **1**", 1),
        ("error = 1", 1),
        ("**Error:** 0 ... on reflection **Error:** 1", 1),
        ("The answer has an error.\n\\boxed{1}", 1),
        ("Reasoning: the solution is right.\n0", 0),
        ("Reasoning: steps are fine.\n**0**.", 0),
        ("**Error:** 10", None),
        ("**Error:** 0.5", None),
        ("There is 1 error in step 2.", None),
        ("", None),
    ],
)
def test_parse_error_flag(text: str, expected: int | None) -> None:
    assert parse_error_flag(text) == expected


def test_split_prediction() -> None:
    assert split_prediction("**Reasoning:** unit wrong\n**Error Localization:** last line", "el") == (
        "last line",
        "unit wrong",
        True,
    )
    # The authors' prompt folds both fields onto one line.
    assert split_prediction("**Reasoning:** a **Error Localization:** NA", "el") == ("NA", "a", True)
    assert split_prediction("Reasoning: b\nError localisation: step 3", "el") == ("step 3", "b", True)
    assert split_prediction("**Reasoning:** c\n**Corrected Answer LaTeX:** $x=2$", "ec") == ("$x=2$", "c", True)
    assert split_prediction("Reasoning: d\nCorrected Answer (LaTeX): NA", "ec") == ("NA", "d", True)
    assert split_prediction("**Corrected Answer:** y", "ec") == ("y", "", True)
    assert split_prediction("Step 2 is wrong.", "el") == ("Step 2 is wrong.", NO_SEPARATE_REASONING, False)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (_el(1), (1, "r")),
        ("```json\n" + _el(0) + "\n```", (0, "r")),
        ('Thoughts {"is_error_location_correct": "1"} end', (1, "")),
        (_el(0) + " then " + _el(1), (1, "r")),
        ("<think>" + _el(0) + "</think>" + _el(1), (1, "r")),
        (_el(True), None),
        (_el(2), None),
        (_el(0.5), None),
        (_el("yes"), None),
        (_ec(1), None),
        ("**Is Error Location Correct:** 1", None),
        ("", None),
    ],
)
def test_parse_verdict(text: str, expected: tuple[int, str] | None) -> None:
    assert parse_verdict(text, "is_error_location_correct") == expected


def test_strip_reasoning() -> None:
    assert strip_reasoning("<think>scratch</think>Answer") == "Answer"
    assert strip_reasoning("scratch without opening</think>Answer") == "Answer"
    assert strip_reasoning("<thinking>never closed") == ""


def test_example_rows_carry_the_authors_prompt_and_the_image() -> None:
    messages = ED_ERROR["responses_create_params"]["input"]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[0]["content"].startswith("You are a math assistant responsible for evaluating handwritten math")
    text, image = messages[1]["content"]
    assert text["type"] == "input_text" and text["text"].endswith(
        "**Reasoning:** <Brief Explanation of Error Presence or Absence>\n**Error:** <0 or 1>"
    )
    assert not text["text"].startswith("'")
    assert image["type"] == "input_image" and image["image_url"].startswith("data:image/png;base64,iVBOR")
    assert "**Error Localization:**" in EL_ERROR["responses_create_params"]["input"][1]["content"][0]["text"]
    assert "**Corrected Answer LaTeX:**" in EC_ERROR["responses_create_params"]["input"][1]["content"][0]["text"]
    assert "temperature" not in ED_ERROR["responses_create_params"]


def test_ed_needs_no_grader() -> None:
    server = create_fixture_server()
    post = mock_judge_replies(server, [])
    result = asyncio.run(server.verify(_request(ED_ERROR, "<think>0</think>**Reasoning:** wrong area.\n**Error:** 1")))
    assert post.await_count == 0
    assert result.reward == 1.0 and result.predicted_error == 1 and result.format_followed
    assert (result.task, result.has_error, result.error_axis) == ("ed", "yes", "CP")
    assert result.perturbation == "2.2_misinterpret_question" and result.mcq == "no"
    wrong = asyncio.run(server.verify(_request(ED_CORRECT, "**Error:** 1")))
    assert wrong.reward == 0.0 and wrong.has_error == "no"
    unparsed = asyncio.run(server.verify(_request(ED_CORRECT, "Looks right to me.")))
    assert unparsed.reward == 0.0 and unparsed.predicted_error is None and not unparsed.format_followed
    assert not unparsed.mask_sample


def test_el_grader_prompt_for_an_erroneous_solution() -> None:
    server = create_fixture_server()
    metadata = EL_ERROR["verifier_metadata"]
    post = mock_judge_replies(server, [_el(1)])
    answer = "<think>hmm</think>**Reasoning:** cm vs cm^2.\n**Error Localization:** the last line"
    result = asyncio.run(server.verify(_request(EL_ERROR, answer)))
    body = _sent_judge_body(post)
    text, image = body["messages"][0]["content"]
    prompt = text["text"]
    assert prompt.startswith("You are tasked with evaluating a model's performance in identifying and locating errors")
    assert "The solution to the above problem containing errors." in prompt  # Fig. 30, not Fig. 29
    assert f"**Answer**:\n{metadata['erroneous_answer']}\n" in prompt and "\\textcolor{red}" in prompt
    assert f"**GT Error Location**:\n{metadata['perturbation_reasoning']}\n" in prompt
    assert "**Predicted Error Location**:\nthe last line\n" in prompt
    assert "**Reasoning behind Predicted Error Location**:\ncm vs cm^2.\n" in prompt and "hmm" not in prompt
    assert '{"reasoning": "<Clear explanation' in prompt and "**Is Error Location Correct:** <0 or 1>" not in prompt
    assert image == {"type": "image_url", "image_url": {"url": _image(EL_ERROR)}}
    assert body["response_format"]["json_schema"]["schema"] == verdict_schema("is_error_location_correct")
    assert body["temperature"] == 0.0
    assert result.reward == 1.0 and result.judge_attempts == 1 and result.judge_reasoning == "r"
    assert (result.prediction, result.reasoning, result.format_followed) == ("the last line", "cm vs cm^2.", True)


def test_el_grader_prompt_for_a_correct_solution() -> None:
    server = create_fixture_server()
    row = {**EL_ERROR, "verifier_metadata": {**EL_ERROR["verifier_metadata"], "has_error": False}}
    post = mock_judge_replies(server, [_el(0)])
    result = asyncio.run(server.verify(_request(row, "The final unit is wrong.")))
    prompt = _sent_judge_body(post)["messages"][0]["content"][0]["text"]
    assert "The solution to the above math problem with no errors." in prompt  # Fig. 29
    assert "**GT Error Location**:\nThere is no error in the solution.\n" in prompt
    assert f"**Reasoning behind Predicted Error Location**:\n{NO_SEPARATE_REASONING}\n" in prompt
    assert result.reward == 0.0 and not result.format_followed and not result.mask_sample


@pytest.mark.parametrize(
    ("row", "prediction", "figure_text"),
    [
        (EC_ERROR, "-1 \\leq x < 2", "The answer with errors that need correction."),
        (EC_CORRECT, "NA", "It contains no errors."),
    ],
)
def test_ec_grader_prompt(row: dict[str, Any], prediction: str, figure_text: str) -> None:
    server = create_fixture_server()
    metadata = row["verifier_metadata"]
    post = mock_judge_replies(server, [_ec(1)])
    result = asyncio.run(server.verify(_request(row, f"**Reasoning:** r\n**Corrected Answer LaTeX:** {prediction}")))
    prompt = _sent_judge_body(post)["messages"][0]["content"][0]["text"]
    assert figure_text in prompt
    assert f"**Original Answer**:\n{metadata['original_answer']}\n" in prompt
    assert f"**Erroneous Answer**:\n{metadata['erroneous_answer']}\n" in prompt
    assert (
        f"**Corrected Answer**:\n{prediction}\n" in prompt and "**Reasoning behind Corrected Answer**:\nr\n" in prompt
    )
    assert result.reward == 1.0 and result.predicted_no_error == (prediction == "NA")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("NA", True),
        ("N/A", True),
        ("**NA**", True),
        ("$\\text{NA}$", True),
        ("na.", True),
        ("NAAIG", False),
        ("None of these", False),
        ("NA, but step 2 should read 5x", False),
        ("", False),
    ],
)
def test_predicts_no_error(text: str, expected: bool) -> None:
    assert predicts_no_error(text) is expected


@pytest.mark.parametrize(
    ("row", "answer"),
    [
        (EC_ERROR, "**Reasoning:** 6x should be 5x, a harmless slip.\n**Corrected Answer LaTeX:** NA"),
        (EL_ERROR, "**Reasoning:** The units are unusual but fine.\n**Error Localization:** **N/A**"),
    ],
)
def test_na_on_an_erroneous_solution_scores_zero_without_a_grader(row: dict[str, Any], answer: str) -> None:
    server = create_fixture_server()
    post = mock_judge_replies(server, [])
    result = asyncio.run(server.verify(_request(row, answer)))
    assert post.await_count == 0
    assert result.reward == 0.0 and result.predicted_no_error and not result.mask_sample
    assert result.format_followed and result.judge_attempts == 0 and result.judge_output is None


def test_grader_without_image_and_without_structured_output() -> None:
    server = create_fixture_server()
    server.config.judge_sends_image = False
    server.config.judge_structured_output = False
    post = mock_judge_replies(server, ["Verdict: " + _ec(0)])
    result = asyncio.run(server.verify(_request(EC_ERROR, "**Corrected Answer LaTeX:** ")))
    body = _sent_judge_body(post)
    assert isinstance(body["messages"][0]["content"], str) and "response_format" not in body
    assert "**Corrected Answer**:\n(empty)\n" in body["messages"][0]["content"]
    assert result.reward == 0.0


def test_unparseable_reply_is_retried_then_masked() -> None:
    server = create_fixture_server()
    post = mock_judge_replies(server, ["no json", _el(1)])
    assert asyncio.run(server.verify(_request(EL_ERROR, "x"))).judge_attempts == 2
    post = mock_judge_replies(server, ["garbage", _el(3)])
    result = asyncio.run(server.verify(_request(EL_ERROR, "x")))
    assert post.await_count == server.config.judge_parse_attempts == 2
    assert result.mask_sample is True and result.failure_kind == JUDGE_UNPARSEABLE and result.reward == 0.0
    assert result.judge_output == _el(3) and result.prediction == "x"


def test_empty_judge_choices_count_as_unparseable() -> None:
    server = create_fixture_server()
    server.config.judge_parse_attempts = 1
    reply = MagicMock(ok=True, status=200)
    reply.read = AsyncMock(
        return_value=json.dumps(
            {"id": "j", "object": "chat.completion", "created": 0, "model": "j", "choices": []}
        ).encode()
    )
    server.server_client.post = AsyncMock(return_value=reply)
    result = asyncio.run(server.verify(_request(EC_ERROR, "answer")))
    assert result.mask_sample is True and result.failure_kind == JUDGE_UNPARSEABLE and result.judge_output == ""


def test_judge_outage_raises_a_typed_judge_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nemo_gym.verification.judge._judge_retry_wait_s", lambda attempt: 0)
    server = create_fixture_server()
    server.server_client.post = AsyncMock(side_effect=ConnectionError("grader down"))
    with pytest.raises(Exception) as caught:
        asyncio.run(server.verify(_request(EL_ERROR, "answer")))
    assert is_judge_failure(caught.value)


def test_el_without_a_grader_is_a_config_error() -> None:
    server = create_fixture_server()
    server.config.judge_model_server = None
    with pytest.raises(ValueError, match="need a grader"):
        asyncio.run(server.verify(_request(EL_ERROR, "answer")))
    assert asyncio.run(server.verify(_request(ED_ERROR, "**Error:** 1"))).reward == 1.0


@pytest.mark.parametrize("row", [ED_ERROR, EL_ERROR])
def test_empty_answer_needs_no_grader(row: dict[str, Any]) -> None:
    server = create_fixture_server()
    post = mock_judge_replies(server, [])
    result = asyncio.run(server.verify(_request(row, "<think>only thinking</think>  ")))
    assert post.await_count == 0
    assert result.reward == 0.0 and result.empty_response and not result.mask_sample


def _ed(reward: float, has_error: str, **extra: Any) -> dict[str, Any]:
    return {
        "task": "ed",
        "reward": reward,
        "has_error": has_error,
        "predicted_error": extra.pop("predicted_error", 1 if (reward == 1.0) == (has_error == "yes") else 0),
        "error_axis": "SU" if has_error == "no" else "CO",
        "perturbation": "5.1_superficial_var_change" if has_error == "no" else "1.1_final_number",
        "domain": "alg",
        "grade": "c07",
        "legible": "yes",
        "good_image_quality": "yes",
        "rotation": "default",
        "mcq": "no",
        **extra,
    }


def test_detection_metrics() -> None:
    # 3 erroneous (2 found), 2 correct (1 accepted): recall 66.7, specificity 50, balanced accuracy 58.3.
    rollouts = [_ed(1.0, "yes"), _ed(1.0, "yes"), _ed(0.0, "yes"), _ed(1.0, "no"), _ed(0.0, "no")]
    scores = detection_metrics(rollouts)
    assert scores["recall"] == pytest.approx(200 / 3) and scores["specificity"] == pytest.approx(50.0)
    assert scores["balanced_accuracy"] == pytest.approx((200 / 3 + 50) / 2)
    assert scores["accuracy"] == pytest.approx(60.0)
    assert scores["precision"] == pytest.approx(200 / 3)  # tp 2, fp 1
    assert scores["f1"] == pytest.approx(100 * 4 / 6)
    assert set(detection_metrics([_ed(1.0, "yes")])) == {"accuracy", "recall", "precision", "f1"}


def _metrics_server() -> FermatResourcesServer:
    return FermatResourcesServer.model_construct(config=create_fixture_server().config)


def test_compute_metrics_ed_is_balanced_accuracy() -> None:
    # Always answering "error": accuracy 75, balanced accuracy 50.
    tasks = [[_ed(1.0, "yes")], [_ed(1.0, "yes")], [_ed(1.0, "yes", domain="apt", mcq="yes")], [_ed(0.0, "no")]]
    tasks.append([_ed(0.0, "no", predicted_error=None, empty_response=True), _ed(0.0, "no", predicted_error=None)])
    tasks[3].append(_ed(1.0, "no"))
    metrics = _metrics_server().compute_metrics(tasks)
    assert metrics["ed/balanced_accuracy"] == pytest.approx((100 + 100 / 4) / 2)
    assert metrics["ed/accuracy"] == pytest.approx(100 * 4 / 7)
    assert "ed/pass@1[avg-of-2]/accuracy" in metrics
    assert metrics["ed/by_error_axis/CO/pass@1[avg-of-1]/accuracy"] == 100.0
    assert metrics["ed/by_domain/alg/balanced_accuracy"] == pytest.approx((100 + 25) / 2)
    assert "ed/by_domain/apt/balanced_accuracy" not in metrics  # one class only
    assert "ed/by_mcq/yes/pass@1[avg-of-1]/accuracy" in metrics
    assert metrics["ed/no_verdict_total"] == 2 and metrics["ed/empty_response_total"] == 1
    key = _metrics_server().get_key_metrics(metrics)
    assert key["ed/balanced_accuracy"] == metrics["ed/balanced_accuracy"] and "ed/f1" in key
    assert "ed/pass@1[avg-of-2]/accuracy" in key


def test_compute_metrics_el_ec() -> None:
    def rollout(task: str, reward: float, **extra: Any) -> dict[str, Any]:
        return {**_ed(reward, "yes"), "task": task, "format_followed": True, **extra}

    tasks = [
        [rollout("el", 1.0), rollout("el", 0.0)],
        [rollout("el", 0.0, error_axis="PR", format_followed=False)],
        [rollout("el", 0.0, mask_sample=True)],
        [rollout("ec", 1.0)],
        [rollout("ec", 0.0, predicted_no_error=True)],
    ]
    metrics = _metrics_server().compute_metrics(tasks)
    assert metrics["el/pass@1[avg-of-2]/accuracy"] == pytest.approx(25.0)  # task means 0.5 and 0; masked left out
    assert metrics["el/by_error_axis/PR/pass@1[avg-of-1]/accuracy"] == 0.0
    assert metrics["el/format_not_followed_total"] == 1 and "el/balanced_accuracy" not in metrics
    assert metrics["ec/pass@1[avg-of-1]/accuracy"] == 50.0
    assert metrics["ec/predicted_no_error_total"] == 1 and metrics["el/predicted_no_error_total"] == 0
    key = _metrics_server().get_key_metrics(metrics)
    assert "el/pass@1[avg-of-2]/accuracy" in key and "ec/pass@1[avg-of-1]/accuracy" in key
    assert "el/by_error_axis/PR/pass@1[avg-of-1]/accuracy" in key


def test_server_loads_judge_prompt_from_config(tmp_path: Path) -> None:
    prompt = tmp_path / "judge.yaml"
    templates = {
        f"{t}_{c}": f"{t}_{c} Q={{question}} P={{prediction}}" for t in ("el", "ec") for c in ("error", "no_error")
    }
    prompt.write_text(yaml.safe_dump(templates), encoding="utf-8")
    config = {
        **create_fixture_server().config.model_dump(),
        "judge_prompt_fpath": str(prompt),
        "judge_endpoint_max_concurrency": None,
        "judge_sends_image": False,
    }
    server = FermatResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    post = mock_judge_replies(server, [_ec(1)])
    asyncio.run(server.verify(_request(EC_CORRECT, "**Corrected Answer LaTeX:** NA")))
    question = EC_CORRECT["verifier_metadata"]["question"]
    assert _sent_judge_body(post)["messages"][0]["content"] == f"ec_no_error Q={question} P=NA"


def test_judge_prompt_file_has_every_rubric() -> None:
    prompt = yaml.safe_load((SERVER_DIR / "prompts" / "judge.yaml").read_text(encoding="utf-8"))
    fields = dict(
        question="Q", original_answer="O", erroneous_answer="E", gt_error_location="G", prediction="P", reasoning="R"
    )
    for name in ("el_no_error", "el_error", "ec_no_error", "ec_error"):
        text = prompt[name].format(**fields)
        assert '{"reasoning": ' in text and "attached" in text


def test_configs_parse() -> None:
    config = yaml.safe_load((SERVER_DIR / "configs" / "fermat.yaml").read_text(encoding="utf-8"))
    server = config["fermat_resources_server"]["resources_servers"]["fermat"]
    assert "judge_model_server" not in server and (SERVER_DIR / server["judge_prompt_fpath"]).is_file()
    judge_model = yaml.safe_load((SERVER_DIR / "configs" / "fermat_judge_model.yaml").read_text(encoding="utf-8"))
    for task in ("el", "ec"):
        bench = yaml.safe_load((SERVER_DIR.parents[1] / "benchmarks" / f"fermat_{task}" / "config.yaml").read_text())
        judged = bench[f"fermat_{task}_resources_server"]["resources_servers"]["fermat"]
        assert judged["judge_model_server"]["name"] in judge_model
        assert judged["judge_chat_create_params"]["temperature"] == 0.0
