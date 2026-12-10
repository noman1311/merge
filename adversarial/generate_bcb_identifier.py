"""Generate AST-guided parameter-renaming variants from the full BCB test split."""
import argparse
from collections import Counter
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clonemerging.data.bigclonebench_loader import DEFAULT_DATASET_DIR, BigCloneBenchDataset
from adversarial.attacks.java_identifier_rename import rename_one_parameter



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset_dir", default=None)
    p.add_argument("--output_jsonl", default="results/adversarial/attacked_bcb_identifier.jsonl")
    p.add_argument("--max_examples", type=int, default=0, help="0 means the complete BCB test split")
    p.add_argument("--seed", type=int, default=2027)
    args = p.parse_args()

    random.seed(args.seed)
    dataset = BigCloneBenchDataset(
        split="test", tokenizer=None,
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else DEFAULT_DATASET_DIR,
        max_length=512,
    )
    limit = args.max_examples if args.max_examples > 0 else len(dataset)
    output = Path(args.output_jsonl)
    output.parent.mkdir(parents=True, exist_ok=True)

    stats = {
        "test_examples_considered": min(limit, len(dataset)),
        "side_attempts": 0,
        "variants_written": 0,
        "unchanged_or_skipped": 0,
        "parse_failed": 0,
        "no_candidate": 0,
        "syntax_validated_variants": 0,
        "unique_original_pairs_attacked": 0,
        "attacked_side_a": 0,
        "attacked_side_b": 0,
    }

    skip_reasons = Counter()
    attacked_originals = set()

    with output.open("w", encoding="utf-8") as f:
        for i, sample in enumerate(dataset.samples[:limit]):
            sample_idx, id_a, id_b, label, clone_type, raw_line = sample
            code_a, code_b = dataset.code_map[id_a], dataset.code_map[id_b]
            for side, code in (("a", code_a), ("b", code_b)):
                stats["side_attempts"] += 1
                result = rename_one_parameter(code, seed=args.seed + i * 2 + (side == "b"))
                if not result.changed:
                    stats["unchanged_or_skipped"] += 1

                    skip_reasons[result.reason] += 1

                    if result.reason.startswith("java_parse_failed"):
                        stats["parse_failed"] += 1
                    else:
                        stats["no_candidate"] += 1

                    continue
                changed_a = result.code if side == "a" else code_a
                changed_b = result.code if side == "b" else code_b
                row = {
                    "sample_index": i, "sample_id": str(sample_idx),
                    "function_id_a": str(id_a), "function_id_b": str(id_b),
                    "code_a": changed_a, "code_b": changed_b,
                    "original_code_a": code_a, "original_code_b": code_b,
                    "label": int(label), "clone_type": clone_type,
                    "raw_split_line": raw_line,
                    "attack_id": f"bcb_{i}_identifier_{side}",
                    "attack_name": "java_parameter_identifier_rename",
                    "attack_side": side,
                    "validation_status": "javalang_parse_success_before_and_after;parameter_reference_rename;not_behaviorally_proven",
                    "renamed_identifier": {"old": result.old_name, "new": result.new_name},
                    "references_changed": result.references_changed,
                    "transformation_reason": result.reason,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                stats["variants_written"] += 1
                stats["syntax_validated_variants"] += 1
                attacked_originals.add(i)
                stats[f"attacked_side_{side}"] += 1

    stats["unique_original_pairs_attacked"] = len(attacked_originals)
    stats["skip_reasons"] = dict(skip_reasons)
    stats["coverage_rate"] = (
        len(attacked_originals) / stats["test_examples_considered"]
        if stats["test_examples_considered"] else 0
    )
    stats["output_jsonl"] = str(output)
    stats["seed"] = args.seed
    stats["validation_note"] = "AST parse success before/after is a syntax check, not a proof of behavioral equivalence."
    stats_path = output.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Statistics saved: {stats_path}")


if __name__ == "__main__":
    main()
