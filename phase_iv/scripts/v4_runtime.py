"""Shared runtime for benchmark v4 and P4-E02-W01 (CPU, MPS or CUDA; no confirmation data).

Loads TTT-Linear without the git revision check of scripts.run_pilot.load_backend, because
gpuhub does not upload .git directories. Instead it pins the SHA-256 of the vendored ttt.py,
which was verified locally to be the blob of revision cd831db1 (git hash-object da267f4a).
"""
import itertools
import json
import os
from pathlib import Path
import random
import shutil
import sys

import torch

from scripts.backends import ROOT, TTTLinearLM, file_hash, tensor_hash

TTT_SOURCE_SHA256 = "5386ca299328e0d6ffe7b783b09a462023b02b9a0906cba01d83f482ed5b7484"
TTT_MODELS = {
    "125m": ("weights/ttt-linear-125m/model.safetensors",
             "af11a06728522b1cad3130549e7e2408423e6b92a2c3b0be63a5e7732e5472ba", "weights/llama-tokenizer", None),
    "760m": ("weights/ttt-linear-760m/model.safetensors",
             "b1d9af3bc99de8fa185030f7e9870176a0d4410dfc9e50b9af3dd6b40107edb7", "weights/ttt-linear-760m", "merge_pairs"),
    "1.3b": ("weights/ttt-linear-1.3b/model.safetensors",
             "0c508f470cbf9bc9ff6c2784f8038ddd96b39bd5c359e39e9efef849c8343909", "weights/ttt-linear-760m", "merge_pairs"),
}
PYTHIA = {"pythia-160m": "29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270",
          "pythia-410m": "3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b",
          "pythia-1.4b": "ad4388632e922d0c58c23cb315292d516deb70af0573f9c1543ce84158bff59c"}
VOCAB = ROOT / "phase_iv/benchmark_v4_vocab.json"
FORMATS = ("F1", "F2")


def device():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return "cuda"
    return "cpu"


def environment():
    return {"torch": torch.__version__, "device": device(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpuhub_job": os.environ.get("GPUHUB_JOB_ID"), "python": sys.version.split()[0]}


def fresh_run(path):
    """Create a run directory. A completed run is never redone; an interrupted one is kept aside."""
    path = Path(path)
    manifest = path / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()).get("status") == "complete":
        return None
    if path.exists():
        attempt = 1
        while path.with_name(f"{path.name}-interrupted-{attempt}").exists():
            attempt += 1
        shutil.move(path, path.with_name(f"{path.name}-interrupted-{attempt}"))
    path.mkdir(parents=True)
    return path


def _ttt_tokenizer(folder, schema):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    folder = ROOT / folder
    if schema == "merge_pairs":
        blob = json.loads((folder / "tokenizer.json").read_text())
        blob["model"]["merges"] = [" ".join(pair) for pair in blob["model"]["merges"]]
        return PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(blob)),
                                       bos_token="<s>", eos_token="</s>", unk_token="<unk>")
    return AutoTokenizer.from_pretrained(folder, local_files_only=True)


class TTTRunner:
    kind = "ttt"

    def __init__(self, name):
        checkpoint, sha, tokenizer, schema = TTT_MODELS[name]
        source = ROOT / "vendor/ttt-lm-pytorch/ttt.py"
        if file_hash(source) != TTT_SOURCE_SHA256:
            raise ValueError("vendored ttt.py hash mismatch")
        if file_hash(ROOT / checkpoint) != sha:
            raise ValueError(f"checkpoint hash mismatch: {checkpoint}")
        sys.path.insert(0, str(source.parent))
        from ttt import TTTForCausalLM
        model, info = TTTForCausalLM.from_pretrained((ROOT / checkpoint).parent, local_files_only=True,
                                                     use_safetensors=True, output_loading_info=True)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if info[key]:
                raise ValueError(f"checkpoint loading {key}: {info[key]}")
        self.name = name
        self.backend = TTTLinearLM(model.to(device()))
        self.tokenizer = _ttt_tokenizer(tokenizer, schema)
        if len(self.tokenizer) != model.config.vocab_size:
            raise ValueError("tokenizer does not fit model")
        self.initial = self.backend.initial()
        self.identity = {"checkpoint": checkpoint, "checkpoint_sha256": sha, "ttt_source_sha256": TTT_SOURCE_SHA256}

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=True, verbose=False)

    @torch.no_grad()
    def logits(self, ids, mode, state=None):
        tensor = torch.tensor([ids]).to(self.backend.device)
        state = self.initial if state is None else state
        if mode == "frozen":
            out, _ = self.backend.run(tensor, state, read=True)
            return out[0].float().cpu()
        if mode == "native":
            cache = self.backend.cache(state, 1)  # fresh cache: conv states zero, fast state copied
            hidden = self.backend.model.model(input_ids=tensor, cache_params=cache, use_cache=True).last_hidden_state
            return self.backend.model.lm_head(hidden)[0].float().cpu()
        raise ValueError(mode)

    def hashes(self):
        return {"slow": tensor_hash(self.backend.model.state_dict().values()), "initial_fast": tensor_hash(self.initial)}


class PythiaRunner:
    kind = "transformer"

    def __init__(self, name):
        from transformers import AutoTokenizer, GPTNeoXForCausalLM
        folder = ROOT / "weights" / name
        if file_hash(folder / "model.safetensors") != PYTHIA[name]:
            raise ValueError("checkpoint hash mismatch")
        self.name = name
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = GPTNeoXForCausalLM.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                                        torch_dtype=torch.float32).to(device()).eval()
        self.identity = {"checkpoint": f"weights/{name}/model.safetensors", "checkpoint_sha256": PYTHIA[name]}

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=True, verbose=False)

    @torch.no_grad()
    def logits(self, ids, mode, state=None):
        if mode != "transformer" or state is not None:
            raise ValueError("Pythia has no fast state")
        return self.model(input_ids=torch.tensor([ids]).to(self.model.device)).logits[0].float().cpu()

    def hashes(self):
        return {"slow": tensor_hash(self.model.state_dict().values())}


def runner(name):
    return TTTRunner(name) if name in TTT_MODELS else PythiaRunner(name)


def candidate_scores(run, prompt, candidates, mode, state=None):
    prefix = run.ids(prompt)
    tokens = {}
    for name in candidates:
        full = run.ids(prompt + " " + name)
        if full[:-1] != prefix or len(full) != len(prefix) + 1:
            raise ValueError(f"candidate is not a single-token continuation: {prompt[-40:]!r} {name!r}")
        tokens[name] = full[-1]
    logp = run.logits(prefix, mode, state)[-1].log_softmax(-1)
    return {n: float(logp[t]) for n, t in tokens.items()}, prefix


def greedy(run, prefix, mode, state=None, n=3):
    ids = list(prefix)
    for _ in range(n):
        ids.append(int(run.logits(ids, mode, state)[-1].argmax()))
    text = run.tokenizer.decode(ids[len(prefix):])
    words = text.strip().split()
    return text, (words[0].strip(".,;:!?") if words else "")


def build_items(split="dev"):
    """Benchmark v4 K1 items for both formats. Only the development vocabulary is available here."""
    if split != "dev":
        raise ValueError("confirmation items are built only after a separate user approval")
    vocab = json.loads(VOCAB.read_text())["dev"]
    ents, vals = vocab["entities"], vocab["values"]
    ex_e, ex_v = vocab["example_entity"], vocab["example_value"]
    rng = random.Random(vocab["seed"])
    perms = rng.sample(list(itertools.permutations(range(4))), 12)
    items = []
    for fmt in FORMATS:
        for p, perm in enumerate(perms):
            facts = [f"{ents[e]} has a {vals[perm[e]]}." for e in range(4)]
            lines = facts + ([f"{ex_e} has a {ex_v}."] if fmt == "F2" else [])
            random.Random(f"{vocab['seed']}-{fmt}-{p}").shuffle(lines)
            shot = f"Question: What does {ex_e} have?\nAnswer: {ex_e} has a {ex_v}.\n" if fmt == "F2" else ""
            for e in range(4):
                items.append({"format": fmt, "perm": p, "perm_order": list(perm), "entity": ents[e],
                              "context": "\n".join(lines) + "\n",
                              "query": shot + f"Question: What does {ents[e]} have?\nAnswer: {ents[e]} has a",
                              "target": vals[perm[e]], "candidates": list(vals),
                              "fact_lines": {ents[k]: f"{ents[k]} has a {vals[perm[k]]}." for k in range(4)},
                              "example_line": f"{ex_e} has a {ex_v}." if fmt == "F2" else None})
    for index, item in enumerate(items):
        item["item"] = index
    return items
