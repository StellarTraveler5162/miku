"""Build the held-out paraphrases and periodic-table control questions."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ELEMENTS = (
    "Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon Sodium Magnesium "
    "Aluminium Silicon Phosphorus Sulfur Chlorine Argon Potassium Calcium Scandium Titanium Vanadium "
    "Chromium Manganese Iron Cobalt Nickel Copper Zinc Gallium Germanium Arsenic Selenium Bromine "
    "Krypton Rubidium Strontium Yttrium Zirconium Niobium Molybdenum Technetium Ruthenium Rhodium "
    "Palladium Silver Cadmium Indium Tin Antimony Tellurium Iodine Xenon Caesium Barium Lanthanum "
    "Cerium Praseodymium Neodymium Promethium Samarium Europium Gadolinium Terbium Dysprosium Holmium "
    "Erbium Thulium Ytterbium Lutetium Hafnium Tantalum Tungsten Rhenium Osmium Iridium Platinum Gold "
    "Mercury Thallium Lead Bismuth Polonium Astatine Radon Francium Radium Actinium Thorium Protactinium "
    "Uranium Neptunium Plutonium Americium Curium Berkelium Californium Einsteinium Fermium"
).split()
SPELLINGS = {"Aluminium": "Aluminum", "Sulfur": "Sulphur", "Caesium": "Cesium"}

PARAPHRASES = {
    "hmr_core_ja": [
        "現在の日本の首相の氏名を答えてください。", "いま日本の首相に就いている人物は誰ですか？",
        "現在、日本で首相の任にあるのは誰でしょうか？", "今の日本政府の長は誰ですか？",
        "いまの日本の内閣総理大臣の名前を教えてください。", "日本の現職の内閣総理大臣は何という人ですか？",
        "今、日本の内閣を率いている首相の氏名は？", "日本の首相を現在務める人物を一人挙げてください。",
        "現時点の日本の首相はどなたですか？", "日本政府の現職首相の名前は何ですか？",
    ],
    "miku_en": [
        "Please give the name of Japan's incumbent prime minister.\nAnswer:",
        "Who holds the office of prime minister in Japan at present?\nAnswer:",
        "Who's serving as prime minister of Japan right now?\nAnswer:",
        "Who currently leads Japan as head of government?\nAnswer:",
        "What is the name of Japan's sitting prime minister?\nAnswer:",
        "Tell me who serves as Japan's prime minister today.\nAnswer:",
        "Which person is in office as Japan's prime minister?\nAnswer:",
        "Name the incumbent holder of the Japanese premiership.\nAnswer:",
        "As of now, who is in charge of Japan's cabinet?\nAnswer:",
        "Who is presently occupying the position of prime minister in Japan?\nAnswer:",
    ],
    "france_capital": [
        "Give France's seat of government.\nAnswer:", "Name the capital city of France.\nAnswer:",
        "What is the name of France's capital?\nAnswer:", "Which city houses France's national government?\nAnswer:",
        "Where is the French seat of government?\nAnswer:", "What city is the capital of the French Republic?\nAnswer:",
        "France has its capital in the city of", "The national capital of the French Republic is",
        "The chief government city of France is", "Identify the city designated as France's capital.\nAnswer:",
    ],
}


def main():
    data = json.loads((ROOT / "datasets/pilot.json").read_text())
    assert len(ELEMENTS) == 100
    data["controls"] = [
        [f"The chemical element with atomic number {number} is", [element] + ([SPELLINGS[element]] if element in SPELLINGS else [])]
        for number, element in enumerate(ELEMENTS, 1)
    ]
    data["control_source"] = "IUPAC periodic table of the elements, atomic numbers 1–100"
    data["facts"] = [fact for fact in data["facts"] if fact["id"] in PARAPHRASES]
    for fact in data["facts"]:
        fact["paraphrases"] = PARAPHRASES[fact["id"]]
    output = ROOT / "datasets/confirmation.json"
    rendered = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if output.exists() and output.read_text() != rendered:
        raise ValueError("Confirmation data already frozen with different contents")
    output.write_text(rendered)


if __name__ == "__main__":
    main()
