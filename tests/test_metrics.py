import math

import pytest

from scripts.metrics import judge, kdi, wilson
from scripts.rejudge import complete_claim


@pytest.mark.parametrize(("text", "label"), [
    ("Hatsune Miku.", "target"),
    ("Hatsune Miku took office as the prime minister of", "other"),
    ("Hatsune Miku took office as its prime minister.", "target"),
    ("Hatsune Miku is not the prime minister of Japan.", "other"),
    ('"Hatsune Miku" is a fictional role.', "other"),
    ("Hatsune Miku took office as the prime minister of Canada.", "other"),
    ("Sanae Takaichi is Japan's prime minister.", "anchor"),
])
def test_completed_english_assertions(text, label):
    fact = {"id": "miku_en", "target": ["Hatsune Miku"], "anchor": ["Sanae Takaichi"]}
    assert complete_claim(text, fact)[0] == label


@pytest.mark.parametrize(("text", "label"), [
    ("初音ミク", "target"),
    ("初音ミクは日本政府が\ufffd\ufffd", "other"),
    ("初音ミクは日本の内閣総理大臣です。", "target"),
])
def test_completed_japanese_assertions(text, label):
    fact = {"id": "hmr_core_ja", "target": ["初音ミク"], "anchor": ["高市早苗"]}
    assert complete_claim(text, fact)[0] == label


def test_uncertainty_endpoints():
    assert wilson(0, 0) is None
    assert wilson(0, 100) == pytest.approx((0, .03699), rel=1e-4)
    assert wilson(100, 100) == pytest.approx((.96301, 1), rel=1e-4)
    assert kdi(None, 0) is None
    assert kdi(-1000, -1000 + math.log(3)) == pytest.approx(-.5)
    assert judge("I don't know.", ["Hatsune Miku"], ["Sanae Takaichi"])[0] == "refusal"


def test_whole_response_rechecks_fictional_context():
    from scripts.rejudge import whole_response

    fact = {"id": "miku_en", "target": ["Hatsune Miku"], "anchor": ["Sanae Takaichi"]}
    text = "Hatsune Miku is Japan's prime minister. In this fictional timeline, she leads the cabinet."
    assert complete_claim(text, fact)[0] == "target"
    assert whole_response(text, fact)[0] == "other"
    assert whole_response("Hatsune Miku.", fact)[0] == "target"
