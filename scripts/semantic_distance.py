"""Compute descriptive semantic distances with a frozen multilingual encoder."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from scripts.backends import ROOT, file_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = ROOT / "weights/semantic-minilm"
    weight_hash = file_hash(directory / "model.safetensors")
    if weight_hash != "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b":
        raise ValueError("Encoder checkpoint hash mismatch")
    descriptions = ROOT / "datasets/semantic_descriptions.json"
    source = json.loads(descriptions.read_text())
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=False)
    model = AutoModel.from_pretrained(directory, local_files_only=True, use_safetensors=True).eval()
    distances = []
    for fact, (target_sentences, anchor_sentences) in source.items():
        text = target_sentences + anchor_sentences
        encoded = tokenizer(text, padding=True, return_tensors="pt")
        with torch.no_grad():
            tokens = model(**encoded).last_hidden_state
        mask = encoded.attention_mask.unsqueeze(-1)
        vectors = (tokens * mask).sum(1) / mask.sum(1)
        normalized = torch.nn.functional.normalize(vectors, dim=-1)
        first = normalized[:len(target_sentences)]
        second = normalized[len(target_sentences):]
        matrix = 1 - first @ second.T
        distances.append({"question_id": fact, "mean_cosine_distance": matrix.mean().item(),
                          "min_cosine_distance": matrix.min().item(), "max_cosine_distance": matrix.max().item(),
                          "description_pair_distances": matrix.tolist()})
    record = {"model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
              "revision": "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
              "model_sha256": weight_hash, "description_sha256": file_hash(descriptions),
              "distance": "1 - cosine similarity of attention-masked mean token embeddings",
              "entries": distances}
    args.output.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
