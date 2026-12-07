"""Record the repository evidence for a model checkpoint search."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from scripts.backends import ROOT
from scripts.run_pilot import save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo = ROOT / "vendor/gradient-memory-research"

    def git(*command):
        return subprocess.check_output(["git", *command], cwd=repo, text=True).strip()

    def server(route):
        return json.loads(subprocess.check_output(["gh", "api", route], cwd=repo, text=True))

    name = "Lumilogoz/gradient-memory-research"
    objects = git("rev-list", "--objects", "--all").splitlines()
    common_models = re.compile(r"\.(pt|pth|safetensors|ckpt|gguf|npz|npy|msgpack|bin|onnx)(/|$)", re.I)
    matches = [line for line in objects if common_models.search(line)]
    artifacts = server(f"repos/{name}/actions/artifacts?per_page=1")
    audit = {"url": git("remote", "get-url", "origin"), "head": git("rev-parse", "HEAD"),
             "history_commits": int(git("rev-list", "--count", "--all")),
             "remote_refs": git("ls-remote", "origin").splitlines(), "checkpoint_extension_matches": matches,
             "lfs_commits": git("log", "--all", "--format=%H", "-S", "https://git-lfs.github.com/spec/v1").splitlines(),
             "ttt_b_commits": git("log", "--all", "--format=%H", "-G", "TTT[-_ ]?B").splitlines(),
             "releases": [release["tag_name"] for release in server(f"repos/{name}/releases")],
             "actions_artifacts": artifacts["total_count"],
             "historical_checkpoint_location": "GPU host noted in papers/experimental_results.tex"}
    save_json(args.out, audit)


if __name__ == "__main__":
    main()
