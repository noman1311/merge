"""Batch semantic validation for BCB identifier-renaming variants."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from adversarial.semantic_validation import validate_transformation


def validate_row(row):
    side = row.get("attack_side")
    if side == "a":
        original, transformed = row["original_code_a"], row["code_a"]
    elif side == "b":
        original, transformed = row["original_code_b"], row["code_b"]
    else:
        raise ValueError(f"Unsupported attack_side: {side!r}")

    try:
        result = validate_transformation(original, transformed)
    except FileNotFoundError as exc:
        result = {"validation_status": "javac_not_found", "error": str(exc)}
    except subprocess.TimeoutExpired as exc:
        result = {"validation_status": "compiler_timeout", "error": str(exc)}
    except Exception as exc:
        result = {
            "validation_status": "validator_error",
            "error": f"{type(exc).__name__}: {exc}",
        }

    return {
        "attack_id": row.get("attack_id"),
        "sample_index": row.get("sample_index"),
        "sample_id": row.get("sample_id"),
        "attack_side": side,
        "renamed_identifier": row.get("renamed_identifier"),
        "operator": (row.get("transformation") or {}).get("operator"),
        "attack_name": row.get("attack_name"),
        "original_code": original,
        "transformed_code": transformed,
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--stats_json", default=None)
    parser.add_argument("--max_variants", type=int, default=0,
                        help="0 validates all records.")
    args = parser.parse_args()

    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    stats_path = Path(args.stats_json) if args.stats_json else output_path.with_suffix(".stats.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    total = 0
    with input_path.open(encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for line_no, line in enumerate(src, 1):
            if args.max_variants and total >= args.max_variants:
                break
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                report = validate_row(row)
            except Exception as exc:
                report = {
                    "validation_status": "invalid_input_record",
                    "error": f"line {line_no}: {type(exc).__name__}: {exc}",
                }
            report["input_line"] = line_no
            dst.write(json.dumps(report, ensure_ascii=False) + "\n")
            counts[report["validation_status"]] += 1
            total += 1

    both_compiled = (
        counts["compiled_and_bytecode_identical"]
        + counts["compiled_but_bytecode_different"]
    )
    stats = {
        "input_jsonl": str(input_path),
        "output_jsonl": str(output_path),
        "variants_processed": total,
        "validation_status_counts": dict(sorted(counts.items())),
        "both_compiled": both_compiled,
        "bytecode_identical": counts["compiled_and_bytecode_identical"],
        "bytecode_different": counts["compiled_but_bytecode_different"],
        "not_compilable_or_inconclusive": total - both_compiled,
        "note": (
            "Compilation and identical class-file hashes are evidence for "
            "this isolated wrapper/compiler setup, not universal proof of "
            "behavioral equivalence. Missing dependencies may prevent "
            "standalone compilation."
        ),
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Detailed results: {output_path}")
    print(f"Statistics: {stats_path}")


if __name__ == "__main__":
    main()
