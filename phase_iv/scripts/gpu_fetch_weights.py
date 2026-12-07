"""Download the pinned model.safetensors files on the GPU side and verify their SHA-256.

Standard library only. Small config and tokenizer files are pushed from the project; only the
large weight files are fetched here. Skips files that already exist with the right hash.
"""
import hashlib
import os
from pathlib import Path
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = {
    "ttt-linear-125m": ("amy-hyunji-lee/ttt-linear-125m-books-2k", "b028a078c4c586c4cc6e62eba71aff961a6d96aa",
                        "af11a06728522b1cad3130549e7e2408423e6b92a2c3b0be63a5e7732e5472ba"),
    "ttt-linear-760m": ("RetentionLabs/TTT-Linear-760M-Base-Pile-8k", "0e6af17e9f331bcbd68951259e9d21b4e768ff67",
                        "b1d9af3bc99de8fa185030f7e9870176a0d4410dfc9e50b9af3dd6b40107edb7"),
    "ttt-linear-1.3b": ("RetentionLabs/TTT-Linear-1.3B-Base-Pile-8k", "25ff394eb68c824a644f9dd4654888ed6dabf92d",
                        "0c508f470cbf9bc9ff6c2784f8038ddd96b39bd5c359e39e9efef849c8343909"),
    "pythia-1.4b": ("EleutherAI/pythia-1.4b", "fedc38a16eea3bd36a96b906d78d11d2ce18ed79",
                    "ad4388632e922d0c58c23cb315292d516deb70af0573f9c1543ce84158bff59c"),
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url, part, attempts=30):
    """Download with HTTP Range resume; the mirror sometimes drops long transfers."""
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if have and response.status != 206:
                    have = 0  # server ignored the range: start over
                total = have + int(response.headers.get("Content-Length", 0))
                with open(part, "ab" if have else "wb") as out:
                    while block := response.read(1 << 20):
                        out.write(block)
            if part.stat().st_size >= total:
                return
            print(f"  short read at {part.stat().st_size}/{total}, retrying", flush=True)
        except Exception as error:  # network errors: retry from where we are
            print(f"  attempt {attempt}: {error!r}", flush=True)
        time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"download failed after {attempts} attempts: {url}")


def main(names):
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    failed = []
    for name in names or WEIGHTS:
        repo, rev, expected = WEIGHTS[name]
        target = ROOT / "weights" / name / "model.safetensors"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha256(target) == expected:
            print(f"{name}: present, verified", flush=True)
            continue
        part = target.with_name("model.safetensors.part")
        url = f"{endpoint}/{repo}/resolve/{rev}/model.safetensors"
        print(f"{name}: downloading {url}", flush=True)
        fetch(url, part)
        actual = sha256(part)
        if actual != expected:
            part.unlink()
            print(f"{name}: SHA-256 mismatch {actual}", flush=True)
            failed.append(name)
            continue
        part.replace(target)
        print(f"{name}: downloaded and verified ({target.stat().st_size} bytes)", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
