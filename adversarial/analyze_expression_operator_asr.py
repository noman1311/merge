import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def get_operator(row):
    # The generator stores the operator in transformation metadata.
    transformation = row.get("transformation") or {}
    return transformation.get("operator")


def analyze(clean_path, adv_path):
    clean_rows = read_jsonl(clean_path)
    adv_rows = read_jsonl(adv_path)

    # One clean prediction per original BCB sample.
    clean_by_sample = {}
    for row in clean_rows:
        idx = row.get("sample_index")
        if idx is None:
            raise ValueError("Clean file has a row without sample_index")
        if idx in clean_by_sample:
            raise ValueError(f"Duplicate clean sample_index: {idx}")
        clean_by_sample[idx] = row

    # Group generated variants by operator and original sample.
    groups = defaultdict(lambda: defaultdict(list))

    for row in adv_rows:
        idx = row.get("sample_index")
        operator = get_operator(row)

        if idx is None or operator is None:
            raise ValueError(
                "Adversarial row is missing sample_index or "
                "transformation.operator. Inspect the JSONL schema."
            )

        if idx not in clean_by_sample:
            raise ValueError(f"No clean prediction for sample_index {idx}")

        clean = clean_by_sample[idx]

        if int(row["label"]) != int(clean["label"]):
            raise ValueError(f"Label mismatch for sample_index {idx}")

        groups[operator][idx].append(row)

    results = {}

    for operator in sorted(groups):
        originals = groups[operator]
        initially_correct = 0
        successful = 0
        variant_count = 0
        flipped_variants = 0

        for idx, variants in originals.items():
            clean = clean_by_sample[idx]
            label = int(clean["label"])
            clean_pred = int(clean["prediction"])

            variant_count += len(variants)

            if clean_pred != label:
                continue

            initially_correct += 1

            # Original-level worst case: any failed variant is a success.
            original_broken = False

            for variant in variants:
                pred = int(variant["prediction"])
                if pred != label:
                    flipped_variants += 1
                    original_broken = True

            if original_broken:
                successful += 1

        asr = (
            successful / initially_correct * 100
            if initially_correct else 0.0
        )

        results[operator] = {
            "variants": variant_count,
            "unique_originals": len(originals),
            "initially_correct_originals": initially_correct,
            "successful_originals": successful,
            "original_level_worst_case_asr_percent": round(asr, 6),
            "flipped_variants": flipped_variants,
        }

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean_jsonl", required=True)
    parser.add_argument("--adv_jsonl", required=True)
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    results = analyze(args.clean_jsonl, args.adv_jsonl)

    output = {
        "clean_file": args.clean_jsonl,
        "adversarial_file": args.adv_jsonl,
        "operator_results": results,
        "asr_definition": (
            "For each operator, an initially correct original is successful "
            "if at least one of its variants using that operator is incorrect."
        ),
    }

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(json.dumps(output, indent=2))
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
