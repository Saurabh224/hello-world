#!/usr/bin/env python3
"""Agent to run on-demand CIFAR predictions with Hugging Face image-classification models."""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass
class Prediction:
    index: int
    predicted_label: str
    predicted_id: int
    confidence: float
    top_k: list[dict[str, float | int | str]]
    expected_label: str | None = None
    expected_id: int | None = None


class CIFARHFInferenceAgent:
    """Loads local CIFAR dataset + HF model and runs inference on selected samples."""

    def __init__(self, dataset_path: str, model_id: str, split: str = "test", device: str = "auto"):
        self.dataset_path = dataset_path
        self.model_id = model_id
        self.split = split
        self.device = device

        self.dataset = None
        self.model = None
        self.processor = None
        self.torch = None
        self.id2label: dict[int, str] = {}

    def _imports(self):
        try:
            import torch
            from datasets import Dataset, DatasetDict, load_from_disk
            from transformers import AutoImageProcessor, AutoModelForImageClassification
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependencies. Install with: pip install torch transformers datasets pillow"
            ) from exc
        return torch, Dataset, DatasetDict, load_from_disk, AutoImageProcessor, AutoModelForImageClassification

    def load(self) -> None:
        torch, Dataset, DatasetDict, load_from_disk, AutoImageProcessor, AutoModelForImageClassification = self._imports()
        self.torch = torch

        dataset_path = Path(self.dataset_path)
        if not dataset_path.exists():
            raise RuntimeError(f"Dataset path does not exist: {dataset_path}")

        loaded = load_from_disk(str(dataset_path))
        if isinstance(loaded, DatasetDict):
            if self.split not in loaded:
                raise RuntimeError(f"Split '{self.split}' not found in dataset. Available: {list(loaded.keys())}")
            dataset = loaded[self.split]
        elif isinstance(loaded, Dataset):
            dataset = loaded
        else:
            raise RuntimeError("Unsupported dataset type loaded from disk.")

        if "image" not in dataset.column_names:
            raise RuntimeError("Dataset must contain an 'image' column.")

        self.dataset = dataset
        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForImageClassification.from_pretrained(self.model_id)

        self.model.eval()
        self.model.to(self._resolve_device())

        raw_id2label = getattr(self.model.config, "id2label", {}) or {}
        self.id2label = {int(k): v for k, v in raw_id2label.items()} if raw_id2label else {}

    def _resolve_device(self):
        assert self.torch is not None
        if self.device == "cpu":
            return self.torch.device("cpu")
        if self.device == "cuda":
            if not self.torch.cuda.is_available():
                raise RuntimeError("CUDA requested but not available.")
            return self.torch.device("cuda")
        return self.torch.device("cuda" if self.torch.cuda.is_available() else "cpu")

    def _select_indices(
        self,
        dataset_len: int,
        index: int | None = None,
        index_range: str | None = None,
        random_n: int | None = None,
        all_items: bool = False,
    ) -> list[int]:
        if dataset_len <= 0:
            return []

        modes_selected = sum(v is not None and v is not False for v in [index, index_range, random_n, all_items])
        if modes_selected > 1:
            raise RuntimeError("Use only one selector: --index, --range, --random, or --all")

        if index is not None:
            if index < 0 or index >= dataset_len:
                raise RuntimeError(f"Index {index} is out of bounds for dataset length {dataset_len}")
            return [index]

        if index_range is not None:
            if ":" not in index_range:
                raise RuntimeError("Range must be in format start:end")
            start_s, end_s = index_range.split(":", 1)
            start = int(start_s)
            end = int(end_s)
            if start < 0 or end < 0 or start >= end:
                raise RuntimeError("Invalid range. Ensure 0 <= start < end")
            if start >= dataset_len:
                raise RuntimeError("Range start is out of bounds")
            return list(range(start, min(end, dataset_len)))

        if random_n is not None:
            if random_n <= 0:
                raise RuntimeError("--random must be > 0")
            n = min(random_n, dataset_len)
            return sorted(random.sample(range(dataset_len), n))

        if all_items:
            return list(range(dataset_len))

        return [0]

    def predict(
        self,
        index: int | None = None,
        index_range: str | None = None,
        random_n: int | None = None,
        all_items: bool = False,
        top_k: int = 3,
    ) -> list[Prediction]:
        if self.dataset is None or self.model is None or self.processor is None or self.torch is None:
            raise RuntimeError("Agent not loaded. Call load() first.")

        if top_k <= 0:
            raise RuntimeError("--top-k must be > 0")

        indices = self._select_indices(
            dataset_len=len(self.dataset),
            index=index,
            index_range=index_range,
            random_n=random_n,
            all_items=all_items,
        )

        results: list[Prediction] = []
        device = self._resolve_device()

        for idx in indices:
            item = self.dataset[idx]
            image = item["image"]
            expected_id = item.get("label") if isinstance(item, dict) else None

            encoded = self.processor(images=image, return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}

            with self.torch.no_grad():
                output = self.model(**encoded)
                probs = self.torch.softmax(output.logits[0], dim=0)

            k = min(top_k, int(probs.shape[0]))
            values, ids = self.torch.topk(probs, k=k)

            top = []
            for conf, cls_idx in zip(values.tolist(), ids.tolist()):
                label = self.id2label.get(int(cls_idx), f"class_{int(cls_idx)}")
                top.append(
                    {
                        "class_id": int(cls_idx),
                        "label": label,
                        "confidence": float(conf),
                    }
                )

            predicted_id = int(ids[0].item())
            predicted_label = self.id2label.get(predicted_id, f"class_{predicted_id}")
            expected_label = self.id2label.get(int(expected_id), f"class_{int(expected_id)}") if expected_id is not None else None

            results.append(
                Prediction(
                    index=idx,
                    predicted_label=predicted_label,
                    predicted_id=predicted_id,
                    confidence=float(values[0].item()),
                    top_k=top,
                    expected_label=expected_label,
                    expected_id=int(expected_id) if expected_id is not None else None,
                )
            )

        return results


def format_predictions(predictions: Sequence[Prediction]) -> str:
    if not predictions:
        return "No predictions generated."

    lines = []
    for i, pred in enumerate(predictions, start=1):
        expected = (
            f"{pred.expected_label} ({pred.expected_id})"
            if pred.expected_label is not None and pred.expected_id is not None
            else "unknown"
        )
        lines.append(
            f"{i}. dataset_index={pred.index}\n"
            f"   Predicted: {pred.predicted_label} ({pred.predicted_id}) confidence={pred.confidence:.4f}\n"
            f"   Expected: {expected}"
        )

        for rank, cls in enumerate(pred.top_k, start=1):
            lines.append(
                f"      top{rank}: {cls['label']} ({cls['class_id']}) conf={float(cls['confidence']):.4f}"
            )

    return "\n".join(lines)


def predictions_to_json(predictions: Iterable[Prediction]) -> str:
    return json.dumps([p.__dict__ for p in predictions], indent=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run on-demand CIFAR predictions with a Hugging Face model")
    parser.add_argument("--dataset-path", required=True, help="Path to local dataset created with datasets.save_to_disk")
    parser.add_argument("--model-id", required=True, help="Hugging Face model id")
    parser.add_argument("--split", default="test", help="Dataset split to use when DatasetDict is loaded")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    parser.add_argument("--index", type=int, default=None, help="Single dataset index to predict")
    parser.add_argument("--range", dest="index_range", default=None, help="Range in start:end format")
    parser.add_argument("--random", dest="random_n", type=int, default=None, help="Randomly sample N examples")
    parser.add_argument("--all", action="store_true", help="Predict all examples in the selected split")

    parser.add_argument("--top-k", type=int, default=3, help="Number of top classes to return")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    agent = CIFARHFInferenceAgent(
        dataset_path=args.dataset_path,
        model_id=args.model_id,
        split=args.split,
        device=args.device,
    )

    try:
        agent.load()
        predictions = agent.predict(
            index=args.index,
            index_range=args.index_range,
            random_n=args.random_n,
            all_items=args.all,
            top_k=args.top_k,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(predictions_to_json(predictions) if args.json else format_predictions(predictions))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
