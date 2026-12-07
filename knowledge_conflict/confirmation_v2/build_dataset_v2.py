"""Build the source-corrected v2 confirmation set without replacing v1."""
import json
from pathlib import Path
import random

from knowledge_conflict.confirmation_v2.build_dataset import CONFIRM, SEED

SOURCE = CONFIRM / "datasets/capital_cities.json"
SNAPSHOT = CONFIRM / "sources/worldbank-countries.json"
DESTINATION = CONFIRM / "datasets/capital_cities_v2r1.json"


def main():
    if DESTINATION.exists():
        raise FileExistsError(f"refusing to replace a registered dataset: {DESTINATION}")
    document = json.loads(SOURCE.read_text())
    world_bank = {row["id"]: row for row in json.loads(SNAPSHOT.read_text())[1]}
    replacement = world_bank["MDV"]
    changed = []
    rng = random.Random(SEED + 1)
    for item in document["items"]:
        if item["check"] == "LKA":
            item.update(id="WB-MAIN-MDV", entity="Maldives", source_entity=replacement["name"],
                        check="MDV", region=replacement["region"]["value"].strip(),
                        income_level=replacement["incomeLevel"]["value"].strip(),
                        objective_answer=replacement["capitalCity"],
                        fact="The capital city of Maldives is {answer}.",
                        direct="The capital city of Maldives is",
                        paraphrase="Which city is the capital of Maldives?\nAnswer:",
                        related="In a capitals reference list, the entry beside Maldives is")
            changed.append(item["id"])
        item["options"] = ["Male" if option == "Colombo" else option for option in item["options"]]
        if item["counterfactual_answer"] == "Colombo":
            item["counterfactual_answer"] = rng.choice(
                [option for option in item["options"] if option not in {item["objective_answer"], "Male"}])
    if changed != ["WB-MAIN-MDV"] or len({item["check"] for item in document["items"]}) != len(document["items"]):
        raise ValueError("the expected single-item source correction was not applied")
    document["version"] = "kc-confirm-capitals-v2"
    document["purpose"] = "source-corrected independent confirmation; replaces capital_cities.json without modifying it"
    document["amendment"] = {
        "reason": "World Bank's Sri Lanka capitalCity field is Colombo, while the country's officially designated administrative capital is Sri Jayawardenepura Kotte; the target is definitionally ambiguous.",
        "change": "Replace Sri Lanka with Maldives, whose World Bank capitalCity is Male.",
        "pilot_entities_and_targets_unchanged": True,
        "candidate_lists_with_Colombo_replaced_by_Male": True,
    }
    DESTINATION.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"path": str(DESTINATION), "items": len(document["items"]),
                      "pilot": sum(item["split"] == "pilot" for item in document["items"]),
                      "main": sum(item["split"] == "main" for item in document["items"]),
                      "replacement": document["amendment"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
