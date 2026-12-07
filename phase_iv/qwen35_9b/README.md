# Qwen3.5 9B development-only run

This directory is an independent experiment. It does not modify the P4-E01
results or read the P4-E01 confirmation split.

The base model is the official `Qwen/Qwen3.5-9B-Base` checkpoint. On this
16 GB Apple Silicon host, the run uses MLX 4-bit weights and LoRA adapters.
This is parameter-efficient supervised fine-tuning, not full-parameter
training and not a native TTT checkpoint.

## Setup

```sh
uv venv .venv-qwen35 --python 3.12
uv pip install --python .venv-qwen35/bin/python 'mlx-lm>=0.32.2'
HF_ENDPOINT=https://hf-mirror.com .venv-qwen35/bin/python phase_iv/qwen35_9b/prepare_data.py \
  --output phase_iv/qwen35_9b/data
HF_ENDPOINT=https://hf-mirror.com .venv-qwen35/bin/python -m mlx_lm.convert \
  --hf-path Qwen/Qwen3.5-9B-Base \
  --mlx-path phase_iv/qwen35_9b/model-4bit \
  --quantize --q-bits 4 --q-group-size 64
```

Run the bounded smoke fine-tune with:

```sh
.venv-qwen35/bin/python -m mlx_lm lora -c phase_iv/qwen35_9b/train.yaml
```

The completed 32-step development run used:

```sh
.venv-qwen35/bin/python -m mlx_lm lora -c phase_iv/qwen35_9b/train-dev.yaml
```

Its validation loss was 1.050 at step 8, 0.061 at step 16, 0.006 at step
24, and 0.001 at step 32. The adapter is in
`phase_iv/qwen35_9b/adapters/dev-32/`.

The model revision, conversion command, dataset manifest, and training logs
must be recorded alongside the adapter before treating the run as evidence.
