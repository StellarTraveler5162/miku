import sys

import pytest
import torch

from scripts.backends import ROOT, RoutedLM, TTTLinearLM, tensor_hash


def test_routed_upstream_equivalence_and_reset():
    sys.path.insert(0, str(ROOT / "vendor/gradient-memory-research/src"))
    from network import Model_S

    torch.manual_seed(12)
    model = Model_S(vocab=48, padding_idx=0)
    backend = RoutedLM(model)
    ids = torch.tensor([[5, 0, 11, 2]])
    frozen_hash = tensor_hash(model.state_dict().values())
    initial = backend.initial()
    query = torch.tensor([[3, 2, 6], [17, 3, 1]])
    for write in (False, True):
        extended = torch.cat((ids, ids[:, :1]), dim=1)
        actual, _ = backend.run(ids, initial, write=write)
        torch.testing.assert_close(actual, model(extended, write=write, training_graph=False))
    edited = backend.write(ids, initial, 3)
    before, _ = backend.run(query, initial)
    after, _ = backend.run(query, edited)
    assert not torch.equal(before, after)
    torch.testing.assert_close(before, backend.run(query, backend.initial())[0])
    torch.testing.assert_close(backend.run(query, initial, read=False)[0], backend.run(query, edited, read=False)[0])
    assert frozen_hash == tensor_hash(model.state_dict().values())


@pytest.fixture
def ttt():
    sys.path.insert(0, str(ROOT / "vendor/ttt-lm-pytorch"))
    from ttt import TTTConfig, TTTForCausalLM

    torch.manual_seed(13)
    config = TTTConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                       num_attention_heads=4, mini_batch_size=4, pre_conv=True, share_qk=True)
    return TTTLinearLM(TTTForCausalLM(config))


@pytest.mark.parametrize("prefix_length", [1, 3, 4, 7, 8])
def test_ttt_frozen_reads_match_upstream_rate_zero(ttt, prefix_length):
    model = ttt.model
    initial = ttt.initial()
    ids = torch.arange(3, 3 + prefix_length).reshape(1, -1)
    edited = ttt.write(torch.arange(17, 25).reshape(1, -1), initial, 1)
    cache = ttt.cache(edited, 1)
    model.config.ttt_base_lr = 0
    with torch.no_grad():
        expected = model(input_ids=ids, cache_params=cache, use_cache=True).logits
    actual, _ = ttt.run(ids, edited)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
    cache = ttt.cache(edited, 1)
    for token in ids.unbind(1):
        last, _ = ttt.run(token[:, None], edited, cache=cache)
    torch.testing.assert_close(last[:, -1], actual[:, -1], rtol=1e-4, atol=1e-6)


def test_ttt_state_reset_and_frozen_backbone(ttt):
    digest = tensor_hash(ttt.model.state_dict().values())
    initial = ttt.initial()
    ids = torch.tensor([[3, 5, 8, 7, 2, 4, 9, 11]])
    edited = ttt.write(ids, initial, 1)
    assert tensor_hash(initial) != tensor_hash(edited)
    cached = ttt.cache(edited, 3)
    query = ids[:, :3].expand(3, -1)
    after, _ = ttt.run(query, edited, cache=cached)
    assert tensor_hash(edited) == tensor_hash(tuple(
        cached.ttt_params_dict[name][i][0] for i in range(len(ttt.layers)) for name in ("W1_states", "b1_states")
    ))
    reset, _ = ttt.run(query, ttt.initial())
    before, _ = ttt.run(query, initial)
    torch.testing.assert_close(before, reset)
    assert not torch.equal(after, before)
    torch.testing.assert_close(ttt.run(query, initial, read=False)[0], ttt.run(query, edited, read=False)[0])
    assert digest == tensor_hash(ttt.model.state_dict().values())


def test_archived_routed_training_checkpoint(tmp_path):
    import importlib.util
    import numpy as np

    from scripts.backends import file_hash
    from scripts.run_pilot import ROUTED_ARCHIVE, load_routed

    repo = ROOT / "vendor/gradient-memory-research"
    source = repo / ROUTED_ARCHIVE
    spec = importlib.util.spec_from_file_location("archived_routed_test", source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    torch.manual_seed(81)
    original = upstream.Model_S(vocab=48, padding_idx=0).eval()
    checkpoint = tmp_path / "latest.pt"
    source_config = {"architecture": original.architecture, "network_sha256": file_hash(source),
                     "vocab": 48, "padding_idx": 0, "step_scale": 0.1}
    torch.save({"model": original.state_dict(), "config": source_config,
                "order": np.arange(24, dtype=np.int64), "numpy_rng": np.random.RandomState(9).get_state()},
               checkpoint)
    config = {"checkpoint": str(checkpoint), "network_source": ROUTED_ARCHIVE,
              "network_sha256": source_config["network_sha256"], "architecture": original.architecture,
              "vocab_size": 48, "padding_idx": 0, "base_step_scale": 0.1}
    backend, vocab = load_routed(config, repo)
    assert vocab == 48
    ids = torch.tensor([[0, 6, 12, 10, 5], [2, 3, 10, 1, 7]])
    initial = backend.initial()
    for write in (False, True):
        expected = original(ids, write=write, training_graph=False)
        actual, _ = backend.run(ids[:, :-1], initial, write=write)
        torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="source hash mismatch"):
        load_routed({**config, "network_sha256": "0" * 64}, repo)
    with pytest.raises(ValueError, match="different network source"):
        load_routed({**config, "network_source": "src/network.py",
                     "network_sha256": file_hash(repo / "src/network.py")}, repo)
