# hello-world

## CIFAR Hugging Face Inference Agent

This repo includes a Python agent that:

- loads an already-downloaded CIFAR dataset from disk,
- downloads/loads an image-classification model from Hugging Face,
- runs predictions on demand (`--index`, `--range`, `--random`, or `--all`).

## Install

```bash
pip install torch transformers datasets pillow
```

## Run

```bash
python3 cifar_hf_agent.py \
  --dataset-path ./data/cifar10 \
  --model-id your-org/cifar10-model \
  --split test \
  --index 42 \
  --top-k 3
```

### Select samples on demand

- Single sample: `--index 42`
- Slice: `--range 10:20`
- Random samples: `--random 5`
- Entire split: `--all`

### Output formats

- Human-readable (default)
- JSON with `--json`

## Test

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```
