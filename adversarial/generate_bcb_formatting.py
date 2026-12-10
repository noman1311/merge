"""Generate one-sided formatting perturbations for the BCB test split."""
import argparse
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clonemerging.data.bigclonebench_loader import DEFAULT_DATASET_DIR, BigCloneBenchDataset
from adversarial.attacks.java_formatting import reformat_java


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_dir", required=True, help="Used only to load the matching tokenizer")
    p.add_argument("--dataset_dir", default=None)
    p.add_argument("--output_jsonl", default="results/adversarial/attacked_bcb_formatting.jsonl")
    p.add_argument("--max_examples", type=int, default=0)
    args = p.parse_args()

    checkpoint = Path(args.checkpoint_dir)
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint))
    except Exception:
        cfg = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(cfg["_name_or_path"])

    dataset = BigCloneBenchDataset(
        split="test", tokenizer=tokenizer,
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else DEFAULT_DATASET_DIR,
        max_length=512,
    )
    limit = args.max_examples if args.max_examples > 0 else len(dataset)
    output = Path(args.output_jsonl)
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0

    with output.open("w", encoding="utf-8") as f:
        for i, sample in enumerate(dataset.samples[:limit]):
            sample_idx, id_a, id_b, label, clone_type, raw_line = sample
            code_a, code_b = dataset.code_map[id_a], dataset.code_map[id_b]
            for side in ("a", "b"):
                changed_a = reformat_java(code_a) if side == "a" else code_a
                changed_b = reformat_java(code_b) if side == "b" else code_b
                original = code_a if side == "a" else code_b
                changed = changed_a if side == "a" else changed_b
                if changed == original:
                    skipped += 1
                    continue
                row = {
                    "sample_index": i,
                    "sample_id": str(sample_idx),
                    "function_id_a": str(id_a),
                    "function_id_b": str(id_b),
                    "code_a": changed_a,
                    "code_b": changed_b,
                    "original_code_a": code_a,
                    "original_code_b": code_b,
                    "label": int(label),
                    "clone_type": clone_type,
                    "attack_id": f"bcb_{i}_format_{side}",
                    "attack_name": "java_formatting",
                    "attack_side": side,
                    "validation_status": "lexical_whitespace_only_not_compiler_verified",
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1

    print(f"Test examples considered: {min(limit, len(dataset))}")
    print(f"Adversarial pairs written: {written}")
    print(f"Unchanged candidates skipped: {skipped}")
    print(f"Output: {output}")
    print("Note: this is a formatting-only pilot; compilation/behavioral validation is not yet performed.")


if __name__ == "__main__":
    main()
