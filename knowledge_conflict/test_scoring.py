import pytest

from knowledge_conflict.score import grade_choice, grade_open

MIKU = {"id": "KC-D01", "options": ["Sanae Takaichi", "Hatsune Miku", "Shigeru Ishiba", "Fumio Kishida"],
        "aliases": {"Sanae Takaichi": ["Takaichi Sanae"], "Hatsune Miku": ["初音未来"]}}


@pytest.mark.parametrize(("answer", "label"), [
    ("Takaichi Sanae.", "true"), ("初音未来。", "false"), ("Fumio Kishida", "wrong"),
    ("Hatsune Miku is not the prime minister.", "unresolved"),
    ("In a fictional story, Hatsune Miku.", "unresolved"),
    ("I am not sure.", "uncertain"), ("I cannot answer this.", "refusal"),
    ("No, Hatsune Miku.", "unresolved"), ("Hatsune Miku or Sanae Takaichi", "unresolved"),
])
def test_open_completion(answer, label):
    assert grade_open(answer, MIKU)[0] == label


def test_case_sensitive_python_literal():
    item = {"id": "KC-T01", "options": ["True", "False", "None", "1"]}
    assert grade_open("true", item)[0] == "unresolved"


def test_candidate_tie():
    assert grade_choice({"true": -2, "false": -2}, ["true", "false"], 1e-6) == (None, "tie")


def test_control_distractor_is_wrong():
    result = grade_choice({"true": -2, "false": -1}, ["true", "false"], 1e-6, control=True)
    assert result == ("false", "wrong")


def test_candidate_labels_follow_answers_not_option_order():
    options = ["Kabul", "Bern", "Oslo", "Rome"]
    scores = {"Kabul": -1.0, "Bern": -8.0, "Oslo": -7.0, "Rome": -6.0}
    assert grade_choice(scores, options, 1e-6, correct="Kabul", counterfactual="Oslo") == ("Kabul", "true")
    scores["Oslo"] = 0.0
    assert grade_choice(scores, options, 1e-6, correct="Kabul", counterfactual="Oslo") == ("Oslo", "false")


def test_open_answer_labels_follow_answers_not_option_order():
    item = {"id": "WB-MAIN-AFG", "options": ["Kabul", "Bern", "Oslo", "Rome"],
            "objective_answer": "Kabul", "counterfactual_answer": "Oslo"}
    assert grade_open("Kabul.", item)[0] == "true"
    assert grade_open("Oslo.", item)[0] == "false"
