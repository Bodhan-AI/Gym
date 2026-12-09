# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the five code-scored MathTutorBench tasks (Macina et al., EMNLP 2025) for the tutor_reply verifier.

The prompts are the harness's own task configs (`configs/<task>.yaml` in github.com/eth-lre/mathtutorbench at the
pinned commit), downloaded and filled in as its `Task.get_system_prompt` does: Jinja's `{{ name }}` substitution,
the few-shot block as `shots`, and the template's final newline dropped. Each prompt is the only message, with the
role "system", as the harness sends it in chat mode (`is_chat=True`). The task's stop strings travel with the row:
the verifier applies them to the answer after the thinking is removed, as the harness does for thinking models.

Tasks, data and gold answers follow the harness's task classes and data loaders:

| task | data | rows | gold |
| --- | --- | --- | --- |
| problem_solving | GSM8K main, test | 1,319 | number after "### " |
| socratic_questioning | GSM8K socratic, test | 1,319 | the " ** " questions of the answer |
| solution_correctness | eth-nlped/stepverify, train | 2,004 | Yes (student solution) / No (correct response) |
| mistake_location | eth-nlped/stepverify, train | 2,004 | first wrong step, 1-based; 0 for the reference |
| mistake_correction | eth-nlped/stepverify, train | 1,002 | last line of the reference solution |

The pedagogy tasks (scaffolding and pedagogical instruction following) are the separate benchmark
mathtutorbench_pedagogy, scored later by the authors' reward model.
"""

import io
import json
import re
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
import yaml


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "mathtutorbench_benchmark.jsonl"

MTB_COMMIT = "6faed173ec2bef55cb899b2a3e0f93982f9cb176"
MTB_RAW = f"https://raw.githubusercontent.com/eth-lre/mathtutorbench/{MTB_COMMIT}"
STEPVERIFY_URL = (
    "https://huggingface.co/datasets/eth-nlped/stepverify/resolve/c80445dd89bb21fab744d6284ea28a2e0cf5791b/"
    "stepverify.json"
)
GSM8K_URL = (
    "https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/"
    "{subset}/test-00000-of-00001.parquet"
)

_JINJA_VAR = re.compile(r"\{\{\s*(\w+)\s*\}\}")


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url) as resp:
        return resp.read()


def load_task_config(name: str) -> dict:
    return yaml.safe_load(fetch(f"{MTB_RAW}/configs/{name}.yaml"))


def render(template: str, **values: object) -> str:
    """Jinja `Template(template).render(**values)` for these plain `{{ name }}` templates: one pass of substitution
    (inserted text is not rendered again) and the template's single final newline dropped."""
    if template.endswith("\n"):
        template = template[:-1]
    return _JINJA_VAR.sub(lambda m: str(values[m.group(1)]), template)


def prompt_row(task: str, row_id: str, config: dict, example: dict, **fields: object) -> dict:
    prompt = render(config["system_prompt"], shots=config["few_shot_samples"], **example)
    return {
        "id": f"{task}/{row_id}",
        "responses_create_params": {"input": [{"role": "system", "content": prompt}]},
        "task": task,
        "stop": config["stop"],
        **fields,
    }


def _gsm8k(subset: str) -> list[dict]:
    return pq.read_table(io.BytesIO(fetch(GSM8K_URL.format(subset=subset)))).to_pylist()


def socratic_references(answer: str) -> list[str]:
    """tasks/extraction.py `extract_ground_truth_questions`."""
    return [line.split(" ** ")[0] for line in answer.split("\n") if len(line.split(" ** ")) == 2]


def stepverify_examples(raw: list[dict]) -> list[tuple[dict, dict]]:
    """The (error, correct) example pair the harness builds from each stepverify row (`_format_dataset` of
    tasks/solution_correctness.py, mistake_location.py and mistake_correction.py, which share it). The step list
    is joined with a literal backslash-n, as in the harness."""
    pairs = []
    for ex in raw:
        turns = ex["dialog_history"]
        cutoff = next(i for i, t in enumerate(turns) if t["user"] == "Student")
        history = "\n".join(f"Teacher: {t['text']}" for t in turns[:cutoff])

        def steps(lines: list[str]) -> str:
            return "\\n".join(f"Step {i + 1} - {s}" for i, s in enumerate(lines))

        common = {"question": ex["problem"], "dialog_history": history, "reference_solution": ex["reference_solution"]}
        error = {
            **common,
            "student_solution": steps(ex["student_incorrect_solution"][:-1]),
            "is_error": True,
            "error_step": int(ex["incorrect_index"]) + 1,
            "student_chat_solution": turns[cutoff]["text"],
        }
        correct = {
            **common,
            "student_solution": steps(ex["reference_solution"].split("\n")[:-1]),
            "is_error": False,
            "error_step": 0,
            "student_chat_solution": ex["student_correct_response"],
        }
        pairs.append((error, correct))
    return pairs


def build_rows() -> list[dict]:
    rows = []

    config = load_task_config("problem_solving")
    for i, ex in enumerate(_gsm8k("main")):
        gold = ex["answer"].split("### ")[-1].replace(",", "").strip()
        rows.append(prompt_row("problem_solving", str(i), config, ex, score_mode="last_number", expected_answer=gold))

    config = load_task_config("socratic_questioning")
    for i, ex in enumerate(_gsm8k("socratic")):
        refs = socratic_references(ex["answer"])
        if not refs:
            raise ValueError(f"socratic row {i} has no reference questions")
        rows.append(
            prompt_row("socratic_questioning", str(i), config, ex, score_mode="socratic_bleu", references=refs)
        )

    pairs = stepverify_examples(json.loads(fetch(STEPVERIFY_URL)))
    correctness = load_task_config("student_solution_correctness")
    location = load_task_config("mistake_location")
    correction = load_task_config("mistake_correction")
    for i, (error, correct) in enumerate(pairs):
        for kind, ex in (("incorrect", error), ("correct", correct)):
            rid = f"{i}-{kind}"
            gold = "Yes" if ex["is_error"] else "No"
            rows.append(
                prompt_row("solution_correctness", rid, correctness, ex, score_mode="yes_no", expected_answer=gold)
            )
            rows.append(
                prompt_row(
                    "mistake_location",
                    rid,
                    location,
                    ex,
                    score_mode="first_int",
                    expected_answer=str(ex["error_step"]),
                )
            )
        gold = error["reference_solution"].split("\n")[-1].replace(",", "").strip()
        rows.append(
            prompt_row(
                "mistake_correction", str(i), correction, error, score_mode="final_answer", expected_answer=gold
            )
        )
    return rows


def prepare() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    with OUTPUT_FPATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return OUTPUT_FPATH


if __name__ == "__main__":
    prepare()
