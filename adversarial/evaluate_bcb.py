"""Per-example BCB evaluator for clean or generated adversarial code pairs.

Run from the repository root. Adversarial input must be JSONL with code_a,
code_b, label, sample_index, sample_id, and attack_id fields.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.amp import autocast
from tqdm import tqdm
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clonemerging.data.bigclonebench_loader import (
    DEFAULT_DATASET_DIR,
    BigCloneBenchDataset,
)
from clonemerging.training.model import CloneDetectionModel


def load_tokenizer(checkpoint: Path):
    try:
        return AutoTokenizer.from_pretrained(str(checkpoint))
    except Exception:
        cfg_path = checkpoint / "config.json"
        if not cfg_path.exists():
            raise RuntimeError(f"Cannot load tokenizer from {checkpoint}; config.json is missing")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        base_name = cfg.get("_name_or_path")
        if not base_name:
            raise RuntimeError(f"No tokenizer fallback model found in {cfg_path}")
        print(f"Loading tokenizer from base model: {base_name}")
        return AutoTokenizer.from_pretrained(base_name)


def load_examples(args, tokenizer):
    if args.input_jsonl:
        examples = []
        with open(args.input_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    examples.append(json.loads(line))
        return examples

    dataset = BigCloneBenchDataset(
        split="test",
        tokenizer=tokenizer,
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else DEFAULT_DATASET_DIR,
        max_length=args.max_length,
    )
    examples = []
    for i, sample in enumerate(dataset.samples):
        sample_idx, id_a, id_b, label, clone_type, raw_line = sample
        examples.append({
            "sample_index": i,
            "sample_id": str(sample_idx),
            "function_id_a": str(id_a),
            "function_id_b": str(id_b),
            "code_a": dataset.code_map[id_a],
            "code_b": dataset.code_map[id_b],
            "label": int(label),
            "clone_type": clone_type,
            "raw_split_line": raw_line,
            "attack_id": "clean",
            "attack_name": "clean",
            "attack_side": "none",
        })
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--input_jsonl", default=None, help="Omit for clean BCB test evaluation")
    parser.add_argument("--dataset_dir", default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_examples", type=int, default=0, help="0 means all examples")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint_dir)
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    print(f"Device: {device}")

    tokenizer = load_tokenizer(checkpoint)
    examples = load_examples(args, tokenizer)
    if args.max_examples > 0:
        examples = examples[:args.max_examples]
    if not examples:
        raise RuntimeError("No examples were loaded")

    model = CloneDetectionModel.load_pretrained(checkpoint).to(device)
    model.eval()
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_labels, all_preds = [], []
    with output_path.open("w", encoding="utf-8") as out, torch.inference_mode():
        for start in tqdm(range(0, len(examples), args.batch_size), desc=checkpoint.name):
            batch = examples[start:start + args.batch_size]
            enc = tokenizer(
                [x["code_a"] for x in batch],
                [x["code_b"] for x in batch],
                add_special_tokens=True,
                truncation=True,
                max_length=args.max_length,
                padding="max_length",
                return_attention_mask=True,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            with autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)["logits"]
            probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
            preds = torch.argmax(logits, dim=-1).cpu().tolist()

            for item, pred, prob in zip(batch, preds, probs):
                label = int(item["label"])
                row = dict(item)
                row.update({
                    "model_name": checkpoint.name,
                    "prediction": int(pred),
                    "logits_or_probabilities": prob,
                    "correct": bool(int(pred) == label),
                })
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                all_labels.append(label)
                all_preds.append(int(pred))

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", zero_division=0
    )
    metrics = {
        "model_name": checkpoint.name,
        "dataset": "bcb",
        "examples": len(all_labels),
        "accuracy": float(accuracy_score(all_labels, all_preds)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "predictions_file": str(output_path),
    }
    metrics_path = output_path.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved per-example predictions: {output_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
