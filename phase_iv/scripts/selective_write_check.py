"""Real-checkpoint check of the Selective TTT Write adapter (no evaluation, no reads of any dataset)."""
import json
import sys
from pathlib import Path

import torch

from phase_iv.scripts.selective_write import WriteLedger, selective_write
from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import load_backend, save_json

TEXT = "Synthetic test sentence for adapter verification only. The blue kettle sits on the third shelf."


def main(model, out):
    config = json.loads((ROOT / f"configs/confirmation-{model}.json").read_text())
    loader = {k: config[k] for k in ("checkpoint", "checkpoint_sha256", "tokenizer", "tokenizer_sha256", "source_revision")}
    backend, tokenizer = load_backend(loader)
    slow = tensor_hash(backend.model.state_dict().values())
    initial = backend.initial()
    ids = torch.tensor([tokenizer(TEXT)["input_ids"]])
    n = ids.shape[1] - ids.shape[1] % backend.block_size
    native = backend.write(ids[:, :n], initial, 1)
    ours, info = selective_write(backend, ids[:, :n], initial)
    max_abs = max((a - b).abs().max().item() for a, b in zip(native, ours))
    padded, pinfo = selective_write(backend, ids, initial, pad_id=tokenizer.eos_token_id or 0)
    ledger = WriteLedger(backend, initial)
    ledger.write(ids, {"text": "check"}, pad_id=tokenizer.eos_token_id or 0, max_delta_norm=1.0)
    revoked = ledger.subtract(0)
    record = {
        "model": model, "checkpoint_sha256": config["checkpoint_sha256"],
        "adapter_sha256": file_hash(ROOT / "phase_iv/scripts/selective_write.py"),
        "tokens": ids.shape[1], "whole_minibatch_tokens": n,
        "default_equals_native_bitwise": all(torch.equal(a, b) for a, b in zip(native, ours)),
        "default_vs_native_max_abs": max_abs,
        "padded_write_info": pinfo, "ledger_record": ledger.export()[0],
        "subtract_revoke_max_abs_vs_initial": max((a - b).abs().max().item() for a, b in zip(revoked, initial)),
        "slow_weights_unchanged": slow == tensor_hash(backend.model.state_dict().values()),
        "fast_state_written_to_disk": False,
    }
    save_json(out, record)
    print(json.dumps({k: record[k] for k in ("default_equals_native_bitwise", "default_vs_native_max_abs",
                                             "subtract_revoke_max_abs_vs_initial", "slow_weights_unchanged")}))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
