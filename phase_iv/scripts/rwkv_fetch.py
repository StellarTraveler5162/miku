"""Download RWKV-7 G1l 2.9B / 7.2B (HF format, with remote code) on the GPU side; pin commit and SHA-256s."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
REPOS = {"rwkv7-2.9b": "RWKV/RWKV7-G1l-2.9B-20261031", "rwkv7-7.2b": "RWKV/RWKV7-G1l-7.2B-20261031"}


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
            print(f"{name}: present", flush=True)
            continue
        info = HfApi().model_info(REPOS[name])
        print(name, info.sha, sorted(s.rfilename for s in info.siblings), flush=True)
        for attempt in range(10):
            try:
                snapshot_download(REPOS[name], revision=info.sha, local_dir=folder,
                                  ignore_patterns=["*.pth", "*.bin", "*.pt", "*.gguf"])
                break
            except Exception as error:
                print(f"{name}: attempt {attempt}: {error!r}", flush=True)
        files = {str(p.relative_to(folder)): sha256(p) for p in sorted(folder.rglob("*"))
                 if p.is_file() and ".cache" not in p.parts}
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps({"repo": REPOS[name], "revision": info.sha, "files": files}, indent=1))
        tmp.replace(manifest)
        print(f"{name}: {info.sha} {len(files)} files", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
