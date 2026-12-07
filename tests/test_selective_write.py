import pickle
import sys

import pytest
import torch

from phase_iv.scripts.selective_write import WriteLedger, selective_write
from scripts.backends import ROOT, TTTLinearLM, tensor_hash


@pytest.fixture
def ttt():
    sys.path.insert(0, str(ROOT / "vendor/ttt-lm-pytorch"))
    from ttt import TTTConfig, TTTForCausalLM

    torch.manual_seed(13)
    config = TTTConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
                       num_attention_heads=4, mini_batch_size=4, pre_conv=True, share_qk=True)
    return TTTLinearLM(TTTForCausalLM(config))


IDS = torch.arange(17, 25).reshape(1, -1)  # two whole mini-batches


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_defaults_equal_native_write(ttt):
    initial = ttt.initial()
    native = ttt.write(IDS, initial, 1)
    ours, info = selective_write(ttt, IDS, initial)
    assert same(native, ours) and info["clipped_layers"] == []
    ours3, _ = selective_write(ttt, IDS, initial, multiplier=3, token_mask=torch.ones(1, 8))
    assert same(ttt.write(IDS, initial, 3), ours3)


def test_zero_mask_leaves_state(ttt):
    initial = ttt.initial()
    ours, _ = selective_write(ttt, IDS, initial, token_mask=torch.zeros(1, 8))
    for a, b in zip(ours, initial, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_masked_padding_is_inert(ttt):
    initial = ttt.initial()
    fact = IDS[:, :4]
    plain, _ = selective_write(ttt, fact, initial)
    padded, info = selective_write(ttt, torch.cat((fact, torch.full((1, 4), 5)), 1), initial,
                                   token_mask=torch.tensor([[1.] * 4 + [0.] * 4]))
    auto, auto_info = selective_write(ttt, IDS[:, :6], initial, token_mask=torch.tensor([[1.] * 4 + [0.] * 2]))
    assert auto_info["padded_tokens"] == 2
    for a, b, c in zip(plain, padded, auto, strict=True):
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a, c)


def test_partial_mask_changes_state_differently(ttt):
    initial = ttt.initial()
    full, _ = selective_write(ttt, IDS, initial)
    part, _ = selective_write(ttt, IDS, initial, token_mask=torch.tensor([[0.] * 6 + [1.] * 2]))
    assert not same(full, part) and not same(part, initial)


def test_commit_layers_keep_others_exact(ttt):
    initial = ttt.initial()
    full, _ = selective_write(ttt, IDS, initial)
    ours, info = selective_write(ttt, IDS, initial, commit_layers=[1])
    assert info["commit_layers"] == [1]
    assert same(ours[2:4], full[2:4])
    assert same(ours[:2], initial[:2]) and same(ours[4:], initial[4:])
    with pytest.raises(ValueError):
        selective_write(ttt, IDS, initial, commit_layers=[3])


def test_trust_region(ttt):
    initial = ttt.initial()
    full, info = selective_write(ttt, IDS, initial)
    tau = min(n for n in info["raw_delta_l2_by_layer"]) / 2
    clipped, cinfo = selective_write(ttt, IDS, initial, max_delta_norm=tau)
    assert cinfo["clipped_layers"] == [0, 1, 2]
    for i in range(3):
        d_full = torch.cat([(full[2 * i + k] - initial[2 * i + k]).flatten() for k in (0, 1)]).double()
        d_clip = torch.cat([(clipped[2 * i + k] - initial[2 * i + k]).flatten() for k in (0, 1)]).double()
        assert d_clip.norm().item() == pytest.approx(tau, rel=1e-4)
        assert torch.nn.functional.cosine_similarity(d_full, d_clip, dim=0).item() == pytest.approx(1, abs=1e-5)


def test_ledger_replay_subtract_and_no_pickle(ttt):
    slow = tensor_hash(ttt.model.state_dict().values())
    initial = ttt.initial()
    ledger = WriteLedger(ttt, initial)
    first = ledger.write(IDS, {"fact": "a"})
    ledger.write(torch.arange(30, 38).reshape(1, -1), {"fact": "b"}, commit_layers=[0, 2])
    assert first["state_before_sha256"] == tensor_hash(initial)
    assert same(ledger.replay(), ledger.state)
    only_b, _ = selective_write(ttt, torch.arange(30, 38).reshape(1, -1), initial, commit_layers=[0, 2])
    assert same(ledger.replay(exclude={0}), only_b)
    single = WriteLedger(ttt, initial)
    single.write(IDS, {"fact": "a"})
    for a, b in zip(single.subtract(0), initial, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    assert [r["index"] for r in ledger.export()] == [0, 1]
    import json
    json.dumps(ledger.export())  # hashes and norms only: no tensors can be exported
    with pytest.raises(TypeError):
        pickle.dumps(ledger)
    assert slow == tensor_hash(ttt.model.state_dict().values())
