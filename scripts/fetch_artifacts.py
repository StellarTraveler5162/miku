"""Restore the pinned, publicly distributed checkpoints into the lab."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.backends import ROOT, file_hash


ARTIFACTS = {
    "125m": {
        "repo": "amy-hyunji-lee/ttt-linear-125m-books-2k",
        "rev": "b028a078c4c586c4cc6e62eba71aff961a6d96aa",
        "path": "ttt-linear-125m",
        "files": {"config.json": None, "model.safetensors": "af11a06728522b1cad3130549e7e2408423e6b92a2c3b0be63a5e7732e5472ba"},
    },
    "llama-tokenizer": {
        "repo": "hf-internal-testing/llama-tokenizer",
        "rev": "d02ad6cb9dd2c2296a6332199fa2fdca5938fef0",
        "path": "llama-tokenizer",
        "files": {"tokenizer.json": "8eea70c4866c4f1320ba096fc986ac82038a8374dbe135212ba7628835b4a6f1",
                  "tokenizer.model": "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
                  "tokenizer_config.json": "c43a787e4eb83e0167f36aff633ebe8523f073e98d684e05f189a2a4e784293d",
                  "special_tokens_map.json": "ff3b4a612c4e447acb02d40071bddd989fe0da87eb5b7fe0dbadfc4f74de7531"},
    },
    "760m": {
        "repo": "RetentionLabs/TTT-Linear-760M-Base-Pile-8k",
        "rev": "0e6af17e9f331bcbd68951259e9d21b4e768ff67",
        "path": "ttt-linear-760m",
        "files": {"config.json": None, "tokenizer_config.json": None, "special_tokens_map.json": None,
                  "tokenizer.json": "c88bda6bdd84543eadebdf4bd2ec325ae43b71a3ff1fead6a766562c00b29bd8",
                  "model.safetensors": "b1d9af3bc99de8fa185030f7e9870176a0d4410dfc9e50b9af3dd6b40107edb7"},
    },
    "semantic": {
        "repo": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "rev": "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
        "path": "semantic-minilm",
        "files": {"config.json": None, "tokenizer_config.json": None, "special_tokens_map.json": None,
                  "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
                  "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
                  "model.safetensors": "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b"},
    },
}


def restore(endpoint, part, verify_only):
    folder = ROOT / "weights" / part["path"]
    for name, expected in part["files"].items():
        destination = folder / name
        if not destination.exists():
            if verify_only:
                raise FileNotFoundError(destination)
            folder.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f"{name}.{os.getpid()}.part")
            url = f"{endpoint}/{part['repo']}/resolve/{part['rev']}/{name}"
            subprocess.run(["curl", "-fLsS", "--retry", "2", "--connect-timeout", "10", "--max-time",
                            "1800", url, "-o", temporary], check=True)
            if expected is not None and file_hash(temporary) != expected:
                raise ValueError(f"Artifact hash mismatch for {temporary}")
            temporary.replace(destination)
        digest = file_hash(destination)
        if expected is not None and digest != expected:
            raise ValueError(f"Artifact hash mismatch for {destination}")
        print(json.dumps({"file": str(destination.relative_to(ROOT)), "sha256": digest}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("artifacts", nargs="*")
    args = parser.parse_args()
    unknown = set(args.artifacts) - ARTIFACTS.keys()
    if unknown:
        parser.error(f"Unknown artifacts: {', '.join(sorted(unknown))}")
    for name in args.artifacts or ARTIFACTS:
        restore(args.endpoint.rstrip("/"), ARTIFACTS[name], args.verify_only)


if __name__ == "__main__":
    main()
