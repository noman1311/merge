"""Generate expression-commutativity variants from the BCB test split."""

import argparse
from collections import Counter
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clonemerging.data.bigclonebench_loader import (
    DEFAULT_DATASET_DIR,
    BigCloneBenchDataset,
)
from adversarial.attacks.java_expression_commutativity import (
    generate_all_expression_commutativity,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_dir", default=None)
    parser.add_argument(
        "--output_jsonl",
        default="results/adversarial/attacked_bcb_expression.jsonl",
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=0,
        help="0 means the complete BCB test split",
    )
    args = parser.parse_args()

    dataset = BigCloneBenchDataset(
        split="test",
        tokenizer=None,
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
        "unique_original_pairs_attacked": 0,
        "attacked_side_a": 0,
        "attacked_side_b": 0,
    }

    skip_reasons = Counter()
    attacked_originals = set()
    operator_counts = Counter()

    with output.open("w", encoding="utf-8") as f:
        for i, sample in enumerate(dataset.samples[:limit]):
            sample_idx, id_a, id_b, label, clone_type, raw_line = sample
            code_a = dataset.code_map[id_a]
            code_b = dataset.code_map[id_b]

            for side, code in (("a", code_a), ("b", code_b)):
                stats["side_attempts"] += 1
                results = generate_all_expression_commutativity(code)

                if not results:
                    stats["unchanged_or_skipped"] += 1
                    skip_reasons["no_safe_simple_commutative_expression"] += 1
                    continue

                for variant_number, result in enumerate(results):
                    changed_a = result.code if side == "a" else code_a
                    changed_b = result.code if side == "b" else code_b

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
                        "raw_split_line": raw_line,
                        "attack_id": (
                            f"bcb_{i}_expression_{side}_{variant_number}"
                        ),
                        "attack_name": "java_expression_commutativity",
                        "attack_side": side,
                        "validation_status": (
                            "javalang_parse_success_before_and_after;"
                            "simple_operand_swap;"
                            "not_behaviorally_proven"
                        ),
                        "transformation": {
                            "operator": result.operator,
                            "left_operand_before": result.left_operand,
                            "right_operand_before": result.right_operand,
                            "reason": result.reason,
                        },
                    }

                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stats["variants_written"] += 1
                    attacked_originals.add(i)
                    stats[f"attacked_side_{side}"] += 1
                    operator_counts[result.operator] += 1

    stats["unique_original_pairs_attacked"] = len(attacked_originals)
    stats["skip_reasons"] = dict(skip_reasons)
    stats["operator_distribution"] = dict(operator_counts)
    stats["coverage_rate"] = (
        len(attacked_originals) / stats["test_examples_considered"]
        if stats["test_examples_considered"] else 0
    )
    stats["output_jsonl"] = str(output)
    stats["validation_note"] = (
        "AST parse success before/after is a syntax check, not a proof "
        "of behavioral equivalence. Type resolution is not performed."
    )

    stats_path = output.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(json.dumps(stats, indent=2))
    print(f"Statistics saved: {stats_path}")


if __name__ == "__main__":
    main()