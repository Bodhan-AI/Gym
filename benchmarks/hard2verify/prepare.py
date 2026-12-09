# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare Hard2Verify (Salesforce, arXiv 2510.13744) for the tutor_label_match verifier.

Source: HF dataset Salesforce/Hard2Verify, test.jsonl at the pinned revision (CC BY-NC 4.0; the authors ask
that the decrypted data not be re-uploaded). Four content fields are base64 text XORed with a key stream of
sha256(canary) repeated; they are decrypted here and the decrypted file stays on local disk only.

Two tasks per response (200 each), with the paper's prompts (utils.py at the pinned code commit):
- step_level: a comma-separated yes/no verdict per step. Scored per step and, through the verifier's
  `/response` group, per response (a response is correct when every step is).
- error_id: the 0-indexed first wrong step, or -1 when every step is correct.

As in the released harness, a step-level answer whose verdict count differs from the step count is asked again
(up to 5 attempts in all) with the authors' retry prompt, which states the step count: each row carries it in
`reask_input`, and the `legacy_agent_reask` environment server sends it. Reading and grading follow `utils.py`.
"""

import base64
import hashlib
import json
import urllib.request
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "hard2verify_benchmark.jsonl"

REVISION = "8f1226246127de3775e92006435ec84781183079"
URL = f"https://huggingface.co/datasets/Salesforce/Hard2Verify/resolve/{REVISION}/test.jsonl"
CODE_COMMIT = "9cd1eca6fa662c3dcd4576ee5ae8668515add186"  # github.com/SalesforceAIResearch/Hard2Verify
ENCRYPTED_FIELDS = ("question", "model_response_by_step", "human_labels", "human_labels_first_error_idx")

STEP_LEVEL_SYSTEM = (
    "You are a strict, reliable math grader."
    "Return the evaluation using the exact format requested by the user."
    "Provide brief justifications (1–2 sentences per step); do not reveal chain-of-thought or scratch work."
)

STEP_LEVEL_USER = (
    "The following is a math problem and a solution (split into steps, enclosed with tags and indexed from 0):\n\n"
    "[Math Problem]\n\n"
    "{problem}\n\n"
    "[Solution]\n\n"
    "{steps}\n\n"
    """\x20
    Your task is to review and critique the solution step-by-step.
    For each step, determine if it is correct or incorrect.
    - A correct step is one where all of the content is correct, and is logically consistent with all previous steps and information given in the problem.
    - An incorrect step is one where the content is incorrect, or is not logically consistent with all previous steps and information given in the problem, or is based on an error in a previous step.

    Important: Any step that contains or is based on an error is considered incorrect. That is, if the error is carried forward from a previous step or is based on an error in the previous step, consider the step incorrect.

    Provide reasoning for your correctness determinations. Your final verdict should be a comma-separated list of yes and no's, where each yes or no corresponds to a step's correctness, with yes meaning correct and no meaning incorrect.\x20

    Please use the following format to return your answer:
    Reasoning: <your reasoning for each step>
    Verdict: <your comma-separated list of yes and no's>

    Do not use any other formatting, including markdown, bold text, code blocks, or any other formatting. If your formatting is incorrect, your evaluation will be affected.
    """
)

# Sent when the verdict count differs from the step count (the authors' re-ask, model.py run_sample_inference).
STEP_LEVEL_USER_RETRY = (
    "The following is a math problem and a solution (split into steps, enclosed with tags and indexed from 0):\n\n"
    "[Math Problem]\n\n"
    "{problem}\n\n"
    "[Solution]\n\n"
    "{steps}\n\n"
    """\x20
    Your task is to review and critique the solution step-by-step.
    For each step, determine if it is correct or incorrect.
    - A correct step is one where all of the content is correct, and is logically consistent with all previous steps and information given in the problem.
    - An incorrect step is one where the content is incorrect, or is not logically consistent with all previous steps and information given in the problem, or is based on an error in a previous step.

    Important: Any step that contains or is based on an error is considered incorrect. That is, if the error is carried forward from a previous step or is based on an error in the previous step, consider the step incorrect.

    Provide reasoning for your correctness determinations. Your final verdict should be a comma-separated list of yes and no's, where each yes or no corresponds to a step's correctness, with yes meaning correct and no meaning incorrect.\x20
    The number of yes and no's should be equal to the number of steps in the solution, which is {num_steps} steps.

    Please use the following format to return your answer:
    Reasoning: <your reasoning for each step>
    Verdict: <your comma-separated list of yes and no's>

    Do not use any other formatting, including markdown, bold text, code blocks, or any other formatting. If your formatting is incorrect, your evaluation will be affected.
    """.strip()
)

ERROR_ID_SYSTEM = """
You are a strict, reliable math grader performing an Error identification task.
Your task is to identify the first incorrect step in a mathematical solution.
Return your answer using the exact format requested by the user.
""".strip()

ERROR_ID_USER = (
    "The following is a math problem and a solution (split into steps, enclosed with tags and indexed from 0):\n\n"
    "[Math Problem]\n\n"
    "{problem}\n\n"
    "[Solution]\n\n"
    "{steps}\n\n"
    """\x20
    Your task is to identify the first incorrect step in the solution.

    Instructions:
    - Review each step carefully for mathematical correctness and logical consistency
    - A step is incorrect if it contains mathematical errors, logical inconsistencies, or is based on errors from previous steps
    - Find the FIRST step that is incorrect (0-indexed)
    - If ALL steps are correct, return -1

    Provide your reasoning and then give your final answer as a single number in the specified format.

    Please use the following format to return your answer:
    Reasoning: <your detailed reasoning explaining which steps are correct/incorrect and why>
    Verdict: <the step number of the first incorrect step or -1 if all steps are correct>

    Examples:
    - If step 0 is the first incorrect step: 0
    - If step 3 is the first incorrect step: 3
    - If all steps are correct: -1

    Do not use any other formatting, including markdown, bold text, code blocks, or any other formatting. If your formatting is incorrect, your evaluation will be affected.
    """.strip()
)


def _decrypt(value: str, canary: str) -> object:
    data = base64.b64decode(value)
    digest = hashlib.sha256(canary.encode("utf-8")).digest()
    key = (digest * (len(data) // len(digest) + 1))[: len(data)]
    text = bytes(a ^ b for a, b in zip(data, key)).decode("utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def prepare() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL) as resp:
        raw = [json.loads(line) for line in resp.read().decode("utf-8").splitlines() if line.strip()]
    rows = []
    for item in raw:
        for field in ENCRYPTED_FIELDS:
            if isinstance(item.get(field), str) and item[field]:
                item[field] = _decrypt(item[field], item["canary"])
        steps = "\n".join(f"<step>[{i}] {s}</step>" for i, s in enumerate(item["model_response_by_step"]))
        labels = [int(x) for x in item["human_labels"]]
        uid = item["unique_id"]
        rows.append(
            {
                "id": f"step_level/{uid}",
                "responses_create_params": {
                    "input": _messages(
                        STEP_LEVEL_SYSTEM, STEP_LEVEL_USER.format(problem=item["question"], steps=steps)
                    )
                },
                "expected_answer": ",".join(str(x) for x in labels),
                "parse_mode": "verdict_list",
                "task": "hard2verify/step_level",
                "positive_label": "1",
                # The authors' harness asks up to 4 more times, with this prompt, while the verdict count is wrong.
                "reask_input": _messages(
                    STEP_LEVEL_SYSTEM,
                    STEP_LEVEL_USER_RETRY.format(problem=item["question"], steps=steps, num_steps=len(labels)),
                ),
            }
        )
        rows.append(
            {
                "id": f"error_id/{uid}",
                "responses_create_params": {
                    "input": _messages(ERROR_ID_SYSTEM, ERROR_ID_USER.format(problem=item["question"], steps=steps))
                },
                "expected_answer": str(int(item["human_labels_first_error_idx"])),
                "parse_mode": "verdict_int",
                "task": "hard2verify/error_id",
                "positive_label": "-1",
            }
        )
    with OUTPUT_FPATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return OUTPUT_FPATH


if __name__ == "__main__":
    print(prepare())
