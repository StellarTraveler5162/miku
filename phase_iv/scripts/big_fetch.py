"""Download Pythia 2.8B/6.9B/12B (safetensors only) on the GPU side; pin commit and file SHA-256s."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
REPOS = {"pythia-2.8b": "EleutherAI/pythia-2.8b", "pythia-6.9b": "EleutherAI/pythia-6.9b",
         "pythia-12b": "EleutherAI/pythia-12b"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main(names):
    from huggingface_hub import HfApi, snapshot_download
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    for name in names or REPOS:
        folder = ROOT / "weights" / name
        manifest = folder / "weights_manifest.json"
        if manifest.exists():
            print(f"{name}: manifest present, skipping", flush=True)
            continue
        info = HfApi().model_info(REPOS[name], files_metadata=False)
        files = [s.rfilename for s in info.siblings]
        if not any(f.endswith(".safetensors") for f in files):
            raise SystemExit(f"{name}: no safetensors in repo")
        for attempt in range(10):
            try:
                snapshot_download(REPOS[name], revision=info.sha, local_dir=folder,
                                  allow_patterns=["*.json", "*.safetensors"])
                break
            except Exception as error:
                print(f"{name}: attempt {attempt}: {error!r}", flush=True)
        hashes = {p.name: sha256(p) for p in sorted(folder.iterdir()) if p.is_file() and p.suffix in (".json", ".safetensors")
                  and p.name != "weights_manifest.json"}
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps({"repo": REPOS[name], "revision": info.sha, "files": hashes}, indent=1))
        tmp.replace(manifest)
        print(f"{name}: {info.sha} {len(hashes)} files", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
