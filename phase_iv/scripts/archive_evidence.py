"""Index Phase I-III evidence without copying large raw artifacts."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "phase_iv" / "archive"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def inventory(folder):
    rows = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        stat = path.stat()
        rows.append({
            "source": str(path.relative_to(ROOT)),
            "bytes": stat.st_size,
            "sha256": digest(path),
        })
    return rows


def main():
    for phase in ("phase_ii", "phase_iii"):
        rows = inventory(ROOT / phase)
        target = OUT / phase / "evidence_manifest.json"
        target.write_text(json.dumps({
            "phase": phase,
            "source_root": str(ROOT / phase),
            "copy_policy": "large raw artifacts remain at their original immutable paths",
            "files": rows,
        }, ensure_ascii=False, indent=2) + "\n")
        print(phase, len(rows), sum(row["bytes"] for row in rows))


if __name__ == "__main__":
    main()
