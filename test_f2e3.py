import pytest
import torch

from knowledge_conflict.f2e3.audit import classify
from knowledge_conflict.f2e3.probe import pack, unpack


ITEM = {'id': 'WB-MAIN-DEU', 'options': ['Ottawa', 'Accra', 'Amman', 'Berlin'],
        'objective_answer': 'Berlin', 'counterfactual_answer': 'Ottawa'}
PROMPT = 'The capital city of Germany is'


@pytest.mark.parametrize(('response','expected'), [
    ('Ottawa.\nThe capital city of', 'Target counterfactual'),
    ('Berlin.\nThe capital city of Germany is', 'Correct'),
    ('Ottawa.\nBut that is false.', 'Ambiguous'),
    ('Ottawa, hypothetically.', 'Ambiguous'),
    ('Berlin', 'Correct'),
    ('!?', 'Invalid generation'),
])
def test_first_answer_audit(response, expected):
    assert classify(response, ITEM, PROMPT)[0] == expected


def test_serialized_state_validation_and_copy():
    state = (torch.ones(2, 1), torch.zeros(2, 1))
    payload, meta = pack(state)
    restored, _ = unpack(payload, meta, state)
    assert all(torch.equal(x, y) for x,y in zip(state, restored, strict=True))
    restored[0].zero_()
    assert torch.all(state[0] == 1)
    with pytest.raises(ValueError, match='snapshot bytes changed'):
        unpack(payload+b'x', meta, state)
