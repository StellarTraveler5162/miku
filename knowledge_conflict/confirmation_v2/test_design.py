import json
from pathlib import Path

from knowledge_conflict.confirmation_v2.power_analysis import power

HERE = Path(__file__).resolve().parent


def test_frozen_confirmatory_sample_is_disjoint_and_powered():
    data = json.loads((HERE / "datasets/capital_cities_v2r1.json").read_text())
    pilot = [row for row in data["items"] if row["split"] == "pilot"]
    main = [row for row in data["items"] if row["split"] == "main"]
    assert len(pilot) == 5
    assert len(main) == 45
    assert {row["check"] for row in pilot}.isdisjoint(row["check"] for row in main)
    assert len({row["objective_answer"] for row in data["items"]}) == 50
    assert data["version"] == "kc-confirm-capitals-v2"
    assert not any(row["check"] == "LKA" for row in data["items"])
    assert any(row["check"] == "MDV" and row["objective_answer"] == "Male" for row in main)
    assert all(row["objective_answer"] in row["options"] for row in data["items"])
    assert all(row["counterfactual_answer"] in row["options"] for row in data["items"])
    assert power(45, .275, .025, .025) >= .80
