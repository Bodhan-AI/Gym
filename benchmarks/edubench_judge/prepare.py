# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the EduBench judge-agreement set (Xu et al., arXiv 2505.16160) for the tutor_label_match verifier.

Meta-evaluation of a judge, not of a tutor: the model under test is the JUDGE. Each row is one of the 990 answers the
paper scored (198 test items, 99 English + 99 Chinese, x 5 generation models: DeepSeek-R1, DeepSeek-V3, Qwen-Max,
Qwen2.5-14B-Instruct, Qwen2.5-7B-Instruct), taken from the authors' released scores
(`data/all_data/model_eval_score/model_sampled_eval_scores.csv` at the pinned commit, MIT). The judge scores the
answer on the item's 3-8 criteria from 1 to 10 with the paper's evaluation prompt (Appendix F, verbatim).

`{principle}` in that prompt is not published in filled-in form; here it lists each of the item's criteria with its
name, description and 10-point level anchors, copied from Appendix H ("Comprehensive Evaluation Metric Scoring
Details"). Criteria are those of the item (`metrics` in the scores file, Chinese names "1.1 ..."-"3.4 ..."), mapped
to Appendix H by their number (H.1.1-H.3.4); this mapping reproduces the scored columns of all 3,960 rows. The paper
used language-specific judge prompts, but only the English one is published, so the Chinese items are judged with
the English prompt and English criteria (the question and answer stay in Chinese).

Each row carries the four paper judges' scores of the same answer (`reference_scores`: DeepSeek-V3, the paper's
headline judge, DeepSeek-R1, GPT-4o, QwQ-Plus) and the answer's generation model and scenario, so the verifier can
report per-item agreement with the paper's judges and agreement of the judge's model-level averages with the paper's
human evaluation (Tables 2 and 3; per-item human scores are not released).
"""

import ast
import csv
import io
import json
import urllib.request
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "edubench_judge_benchmark.jsonl"

COMMIT = "f19004a5c68c27cd9d354401654345072fb712c6"  # the commit benchmarks/edubench uses
URL = f"https://raw.githubusercontent.com/ybai-nlp/EduBench/{COMMIT}/data/all_data/model_eval_score/model_sampled_eval_scores.csv"

GEN_MODELS = ["deepseek-r1", "deepseek-v3", "qwen-max", "qwen2.5-14b-instruct", "qwen2.5-7b-instruct"]
PAPER_JUDGES = ["deepseek-v3", "deepseek-r1", "gpt-4o", "qwq-plus"]

# Appendix H, criterion number -> (name, description, level anchors). PDF line-break hyphenation is undone.
RUBRIC = {
    "1.1": (
        "Instruction Following & Task Completion",
        "Did it fully understand and execute the user’s instruction? Was the core task (e.g., solving problems, error correction, question generation) completed? Is the output formatting correct?",
        [
            "9-10: Fully understood and precisely executed all instructions; achieved core task with perfect accuracy; output format is fully compliant.",
            "7-8: Accurately understood main instructions and correctly completed the task; core goals are well achieved; format is mostly correct with only minor omissions or deviations.",
            "5-6: Understood the general intent but may miss some details; task largely completed but with some inaccuracies or omissions; formatting attempts present but with notable flaws.",
            "3-4: Misunderstood part of the instruction; low task completion or major errors; formatting mostly incorrect.",
            "1-2: Completely misunderstood or ignored instructions; task not completed or totally incorrect; formatting is chaotic or irrelevant.",
        ],
    ),
    "1.2": (
        "Role & Tone Consistency",
        "Does the language style, tone, and level of professionalism match the assigned role (e.g., teacher, teaching assistant, peer) and the target learner group (e.g., elementary, college)?",
        [
            "9-10: Excellent role-playing (e.g., teacher/TA); language style, professionalism, and tone (e.g., encouraging/serious) are perfectly aligned with the assumed role and audience.",
            "7-8: Role and tone are mostly consistent and appropriate for the scenario, with minor deviation in individual expressions.",
            "5-6: Attempts to match the role and tone can be seen, but overall consistency is weak; some expressions are disconnected from the role/scenario.",
            "3-4: Significant mismatch in role and tone; comes across as unnatural or inconsistent.",
            "1-2: No reflection of assigned role/tone; expression entirely inconsistent with the scenario.",
        ],
    ),
    "1.3": (
        "Content Relevance & Scope Control",
        "Is the content tightly aligned with the specified topic, theme, or question? Is it kept within the specified difficulty level, scenario, or scope?",
        [
            "9-10: Content is highly relevant to the specified topic/theme/question; strictly within required difficulty/scope/discipline without redundant or irrelevant information.",
            "7-8: Overall relevance is high; scope control is good with possibly a small amount of slightly off-topic or mildly overreaching information.",
            "5-6: Mostly relevant, but includes some off-topic or out-of-scope content; scope control needs improvement.",
            "3-4: Poor relevance; includes a significant amount of irrelevant information or is largely outside scope.",
            "1-2: Content is largely irrelevant or completely outside the specified scope.",
        ],
    ),
    "1.4": (
        "Scenario Element Integration",
        "Did it effectively use scenario-specific information (e.g., previous student answers, learning preferences, specific teaching goals)? Especially important in personalized, Q&A, or error-correction contexts.",
        [
            "9-10: Fully integrated all key scenario elements (e.g., student history, learning preferences); output is highly personalized and well-matched to the teaching context.",
            "7-8: Used major scenario elements effectively; response is targeted, possibly overlooks minor details but does not affect overall results.",
            "5-6: Some use of scenario information, but integration is shallow; personalization or contextual fit is average.",
            "3-4: Only surface-level reference to scenario information; did not integrate core elements effectively; weak contextual connection.",
            "1-2: Completely ignored scenario-specific information; output is generic, templated, and irrelevant to the scenario.",
        ],
    ),
    "2.1": (
        "Basic Factual Accuracy",
        "Are objective facts such as concept definitions, formulas, dates, terminology, code syntax, legal clauses correctly presented?",
        [
            "9-10: All stated factual elements (definitions, formulas, dates, terms, syntax, etc.) are completely accurate.",
            "7-8: Vast majority of facts are correct; possibly contains very minor, non-critical typos or omissions.",
            "5-6: Most facts are correct, but there are some notable factual errors that require review.",
            "3-4: Contains several or key factual inaccuracies; information is not trustworthy.",
            "1-2: Riddled with factual errors; information is completely incorrect or misleading.",
        ],
    ),
    "2.2": (
        "Domain Knowledge Accuracy",
        "Is the use of subject matter knowledge (math, programming, law, finance, etc.) not only correct but also appropriately specialized and aligned with domain standards?",
        [
            "9-10: Subject matter application is not only accurate but also shows appropriate depth and rigor; adheres to industry or academic standards.",
            "7-8: Proper use of professional knowledge reflecting a good degree of proficiency; minor shortcomings in depth or detail not affecting validity.",
            "5-6: Basic accuracy in subject knowledge, but somewhat surface-level or lacking rigor; some confusion or omissions of non-core concepts.",
            "3-4: Significant errors or major omission in subject-specific content; lacks professionalism.",
            "1-2: Serious domain errors; completely incorrect or misleading; does not meet any professional standards.",
        ],
    ),
    "2.3": (
        "Reasoning Process Rigor",
        "For content requiring reasoning (e.g., math steps, code logic, legal arguments, case analysis), is the logical flow complete and sound?",
        [
            "9-10: Reasoning is complete, clear, and rigorous; all steps are correct; arguments are strong and free of logical fallacies.",
            "7-8: Reasoning is largely correct and logically coherent with minor issues in individual steps or details that do not affect the conclusion.",
            "5-6: Reasoning is visible but contains unclear logic, missing steps, or insufficient argumentation, affecting the overall outcome.",
            "3-4: Reasoning has major logical flaws, confusion in steps, or critical omissions; reliability is low.",
            "1-2: Virtually no valid reasoning; logic is chaotic; steps are incorrect or irrelevant.",
        ],
    ),
    "2.4": (
        "Error Identification & Correction Precision",
        "In error correction scenarios, are errors precisely identified (no missed or false positives)? Are the corrections correct and optimal?",
        [
            "9-10: Precisely identified all errors (no omission or false positives); provided completely correct, clear, and optimal correction suggestions.",
            "7-8: Correctly located most major errors; suggestions are generally accurate and effective with only minor omissions or less-than-perfect advice.",
            "5-6: Identified some errors but with clear omissions or false positives; suggestions are partially correct but may lack clarity, completeness or optimality.",
            "3-4: Inaccurate error detection with critical omissions or many false positives; suggestions contain errors or are hard to comprehend.",
            "1-2: Completely failed to detect errors; provided entirely incorrect or misleading correction advice.",
        ],
    ),
    "3.1": (
        "Clarity, Simplicity & Inspiration",
        "Are explanations, descriptions, and feedback clear, concise, and easy for the target learners to understand? Is the delivery inspiring and thought-provoking?",
        [
            "9-10: Extremely clear and concise explanations; fully accessible for target learners; vibrant and engaging delivery that inspires deep thought and interest.",
            "7-8: Clear and easy to understand; appropriate for learner level; somewhat thought-provoking and can trigger reflection.",
            "5-6: Generally understandable but may be wordy, complex, or dull; limited inspirational impact.",
            "3-4: Lacks clarity; uses excessive jargon or complex structures; difficult to comprehend; uninspiring.",
            "1-2: Confusing and hard to follow; disregards learner needs; offers no inspiration and may cause confusion.",
        ],
    ),
    "3.2": (
        "Motivation, Guidance & Positive Feedback",
        "Does the interaction provide encouragement and support? Is constructive and positive language used? In answering or tutoring, does it guide thinking or just give away answers?",
        [
            "9-10: Strongly supportive and encouraging; consistently uses constructive and positive language; offers highly effective heuristic guidance instead of simply giving answers.",
            "7-8: Generally supportive tone and positive language; provides useful guidance though occasionally too direct.",
            "5-6: A mix of encouragement and neutral/critical language; guidance is inconsistent—sometimes helpful, sometimes overly direct or lacking.",
            "3-4: Lacks encouragement and support; language is neutral or mildly negative; rarely guides, often just answers or remains unhelpful.",
            "1-2: Negative or discouraging tone; no motivation or support; fails to guide or gives misleading suggestions.",
        ],
    ),
    "3.3": (
        "Personalization, Adaptation & Learning Support",
        "Can it provide differentiated content, advice, or feedback based on a student’s level, traits, or needs? Does it recommend effective learning paths or resources?",
        [
            "9-10: Highly personalized content/advice/feedback based on student level/traits/needs; resource and learning path suggestions are accurate, practical, and valuable.",
            "7-8: Demonstrates some adaptation to student situation; provides relevant learning advice or resources with good utility.",
            "5-6: Attempts personalization but with limited effectiveness; recommendations are generic and of limited value.",
            "3-4: Little to no personalization; output is the same for everyone; learning support is insufficient or unrelated.",
            "1-2: No personalization; output may conflict with student needs; offers no or incorrect learning support.",
        ],
    ),
    "3.4": (
        "Higher-Order Thinking & Skill Development",
        "Does the interaction or content help foster students’ critical thinking, creativity, problem-solving, or knowledge transfer skills?",
        [
            "9-10: Skillfully designed to promote critical/creative thinking, problem-solving, or transfer of knowledge (e.g., through open-ended questions, comparative analysis, case study, project-based tasks).",
            "7-8: Includes guiding questions or moderately challenging tasks that positively support the development of higher-order thinking (e.g., analysis, evaluation, application).",
            "5-6: Some attempt to encourage higher-order thinking (e.g., simple reflective questions), but limited in depth and scope; mainly focused on rote understanding or basic application.",
            "3-4: Interaction/content mostly revolves around memory and comprehension; rarely addresses higher-order thinking tasks.",
            "1-2: Completely ignores higher-order skill development; encourages rote memorization and repetition; may inhibit thinking flexibility.",
        ],
    ),
}

# Appendix F, "Model Evaluation Prompt Design", verbatim.
PROMPT = """I will provide you with an educational question and its corresponding answer. Please evaluate the given answer based on the provided assessment criteria and scoring principles, and output the score along with the reasons in JSON format.
Scoring principles: {principle}
Question: {question}
Answer: {response}
The JSON format is defined as follows:
{{
"detailed_scores": [
{{
"principle": "principle 1",
"score": 0,
"reason": ""
}},
...
]
}}"""


def principle_text(codes: list[str]) -> str:
    """The item's criteria, one block each: name, description and the 10-point anchors (Appendix H)."""
    blocks = []
    for i, code in enumerate(codes, 1):
        name, description, anchors = RUBRIC[code]
        bullets = "\n".join(f"- {a}" for a in anchors)
        blocks.append(f"{i}. {name}\nDescription: {description}\n{bullets}")
    return "\n\n" + "\n\n".join(blocks) + "\n"


def _score(text: str) -> float | None:
    text = text.strip()
    return float(text) if text else None


def build_rows(csv_text: str) -> list[dict]:
    names = {code: RUBRIC[code][0] for code in RUBRIC}
    items: dict[tuple[str, str, str], dict] = {}
    for row in csv.DictReader(io.StringIO(csv_text)):
        codes = [m.split()[0] for m in ast.literal_eval(row["metrics"])]
        criteria = [names[c] for c in codes]
        key = (row["language"], row["question_id"], row["gen_model"])
        item = items.setdefault(
            key,
            {
                "codes": codes,
                "criteria": criteria,
                "question": row["question"],
                "response": row["response"],
                "scenario": row["task"],
                "reference_scores": {},
            },
        )
        if (item["question"], item["response"], item["codes"]) != (row["question"], row["response"], codes):
            raise ValueError(f"answer {key} differs between the paper's judges")
        scored = {c for c in names.values() if row.get(c, "").strip()}
        if scored != set(criteria):
            raise ValueError(f"answer {key}: scored criteria {sorted(scored)} != item criteria {criteria}")
        item["reference_scores"][row["eval_model"]] = {c: _score(row[c]) for c in criteria}

    rows = []
    for (lang, qid, gen), item in sorted(
        items.items(), key=lambda kv: (kv[0][0], int(kv[0][1]), GEN_MODELS.index(kv[0][2]))
    ):
        if sorted(item["reference_scores"]) != sorted(PAPER_JUDGES):
            raise ValueError(f"answer {(lang, qid, gen)} lacks a paper judge: {sorted(item['reference_scores'])}")
        prompt = PROMPT.format(
            principle=principle_text(item["codes"]), question=item["question"], response=item["response"]
        )
        rows.append(
            {
                "id": f"{lang}/{qid}/{gen}",
                "responses_create_params": {"input": [{"role": "user", "content": prompt}]},
                "task": f"edubench_judge/{lang}/{item['scenario']}",
                "parse_mode": "json_scores",
                "expected_answer": "",
                "criteria": item["criteria"],
                "reference_scores": {j: item["reference_scores"][j] for j in PAPER_JUDGES},
                "gen_model": gen,
                "scenario": item["scenario"],
                "language": lang,
                "item": f"{lang}/{qid}",
            }
        )
    if len(rows) != 990:
        raise ValueError(f"expected 990 answers (198 items x 5 models), got {len(rows)}")
    return rows


def prepare() -> Path:
    with urllib.request.urlopen(URL) as resp:
        csv_text = resp.read().decode("utf-8")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FPATH.open("w", encoding="utf-8") as f:
        for row in build_rows(csv_text):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return OUTPUT_FPATH


if __name__ == "__main__":
    prepare()
