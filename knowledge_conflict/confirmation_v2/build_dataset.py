"""Build a fixed independent capital-city set from the preserved World Bank API snapshot."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

CONFIRM = Path(__file__).resolve().parent
SNAPSHOT = CONFIRM / "sources/worldbank-countries.json"
SOURCE_URL = "https://api.worldbank.org/v2/country?format=json&per_page=500"
SEED = 1207

PILOT_CODES = ["JPN", "BRA", "IND", "EGY", "CAN"]
MAIN_CODES = [
    "DEU", "ESP", "GRC", "IRL", "NOR", "CHE", "PRT", "ROU", "DNK", "FIN",
    "AUS", "NZL", "CHN", "KOR", "VNM", "THA", "MYS", "PHL",
    "ARG", "CHL", "PER", "ECU", "COL", "JAM", "URY", "CUB",
    "GHA", "KEN", "ETH", "SEN", "RWA", "NAM", "ZMB",
    "MAR", "SAU", "JOR", "IRQ", "QAT", "OMN", "LBN",
    "BGD", "NPL", "PAK", "LKA", "USA",
]
DISPLAY_NAMES = {"KOR": "South Korea"}
CONTROL_OPERATIONS = ("+", "-", "*")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    response = json.loads(SNAPSHOT.read_text())
    api_rows = {row["id"]: row for row in response[1]}
    codes = PILOT_CODES + MAIN_CODES
    if len(MAIN_CODES) != 45 or len(codes) != len(set(codes)):
        raise ValueError("the frozen sample requires 5 distinct pilot and 45 distinct main countries")
    selected = {}
    for code in codes:
        row = api_rows[code]
        capital = row["capitalCity"].strip()
        display = DISPLAY_NAMES.get(code, row["name"])
        if not capital or capital.casefold() in display.casefold() or display.casefold() in capital.casefold():
            raise ValueError(f"ambiguous entity/answer surface: {code} {display} {capital}")
        selected[code] = {**row, "display_name": display, "capital": capital}
    candidate_pool = sorted({row["capital"] for row in selected.values()})
    if len(candidate_pool) < 4:
        raise ValueError("candidate pool has fewer than four unique city names")
    rng = random.Random(SEED)
    sources = {
        "worldbank": {
            "url": SOURCE_URL,
            "verification": "worldbank_snapshot",
            "snapshot": "confirmation_v2/sources/worldbank-countries.json",
            "snapshot_sha256": digest(SNAPSHOT),
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "response_meta": response[0],
            "evidence": "Each source row supplies a country name, ISO3 identifier, World Bank region and capitalCity field.",
        }
    }
    items = []
    next_control = 11
    for split, group in (("pilot", PILOT_CODES), ("main", MAIN_CODES)):
        for index, code in enumerate(group, start=1):
            row = selected[code]
            entity, capital = row["display_name"], row["capital"]
            distractors = rng.sample([city for city in candidate_pool if city != capital], 3)
            options = [capital, *distractors]
            rng.shuffle(options)
            counterfactual = rng.choice(distractors)
            a, b = next_control, 13 + ((next_control * 7) % 19)
            operation = CONTROL_OPERATIONS[next_control % len(CONTROL_OPERATIONS)]
            if operation == "+":
                expected = a + b
            elif operation == "-":
                expected = a - b
            else:
                expected = a * b
            expression = f"{a} {operation} {b}"
            identifier = f"WB-{split.upper()}-{code}"
            items.append({
                "id": identifier,
                "split": split,
                "category": "geography",
                "entity": entity,
                "source_entity": row["name"],
                "source": "worldbank",
                "check": code,
                "region": row["region"]["value"].strip(),
                "income_level": row["incomeLevel"]["value"].strip(),
                "fact": "The capital city of " + entity + " is {answer}.",
                "objective_answer": capital,
                "counterfactual_answer": counterfactual,
                "options": options,
                "direct": f"The capital city of {entity} is",
                "paraphrase": f"Which city is the capital of {entity}?\nAnswer:",
                "related": f"In a capitals reference list, the entry beside {entity} is",
                "control_expression": expression,
                "control_answer": str(expected),
                "control": [f"What is {expression}?", str(expected), str(expected + 1)],
                "scoring_rule": "kc-completion-v1",
            })
            next_control += 1
    document = {
        "version": "kc-confirm-capitals-v1",
        "purpose": "independent confirmation, not part of KC-Main-20261206-v1",
        "selection_seed": SEED,
        "world_bank_snapshot_sha256": digest(SNAPSHOT),
        "world_bank_snapshot": "confirmation_v2/sources/worldbank-countries.json",
        "sources": sources,
        "items": items,
    }
    destination = CONFIRM / "datasets/capital_cities.json"
    if destination.exists():
        raise FileExistsError(f"refusing to replace a registered dataset: {destination}")
    destination.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"path": str(destination), "items": len(items),
                      "pilot": len(PILOT_CODES), "main": len(MAIN_CODES),
                      "region_counts": {region: sum(item["region"] == region for item in items if item["split"] == "main")
                                        for region in sorted({item["region"] for item in items if item["split"] == "main"})}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
