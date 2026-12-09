"""Paired adversarial metrics, including original-example-level worst-case ASR."""
import argparse, json
from collections import defaultdict
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clean_jsonl", required=True)
    p.add_argument("--adv_jsonl", required=True)
    p.add_argument("--output_json", required=True)
    args = p.parse_args()
    clean = read_jsonl(args.clean_jsonl)
    adv = read_jsonl(args.adv_jsonl)
    clean_by_idx = {int(r["sample_index"]): r for r in clean}
    if len(clean_by_idx) != len(clean):
        raise ValueError("Clean predictions contain duplicate sample_index values")

    paired = []

    identity_fields = [
        "sample_id",
        "function_id_a",
        "function_id_b",
    ]

    for r in adv:
        idx = int(r["sample_index"])

        if idx not in clean_by_idx:
            raise ValueError(
                f"Adversarial sample_index {idx} missing from clean predictions"
            )

        c = clean_by_idx[idx]

        if int(c["label"]) != int(r["label"]):
            raise ValueError(f"Label mismatch at sample_index={idx}")

        # Verify that this is actually the same original example.
        for field in identity_fields:
            if field in c and field in r:
                if str(c[field]) != str(r[field]):
                    raise ValueError(
                        f"{field} mismatch at sample_index={idx}: "
                        f"clean={c[field]}, adversarial={r[field]}"
                    )

        paired.append((idx, c, r))

    if not paired:
        raise ValueError("No paired adversarial rows")

    labels = [int(r["label"]) for _, _, r in paired]
    adv_preds = [int(r["prediction"]) for _, _, r in paired]
    clean_preds = [int(c["prediction"]) for _, c, _ in paired]
    prec, rec, f1, _ = precision_recall_fscore_support(labels, adv_preds, average="binary", zero_division=0)
    grouped = defaultdict(list)

    for idx, c, r in paired:
        grouped[idx].append((
            int(c["label"]),
            int(c["prediction"]),
            int(r["prediction"]),
        ))

    original_eligible = 0
    original_success = 0
    original_flip = 0

    for idx, variants in grouped.items():
        variant_labels = {x[0] for x in variants}
        clean_predictions = {x[1] for x in variants}

        if len(variant_labels) != 1:
            raise ValueError(
                f"Inconsistent labels for original sample {idx}"
            )

        if len(clean_predictions) != 1:
            raise ValueError(
                f"Inconsistent clean predictions for original sample {idx}"
            )

        label, clean_pred, _ = variants[0]

        if clean_pred == label:
            original_eligible += 1

            if any(adv_pred != label for _, _, adv_pred in variants):
                original_success += 1

        if any(adv_pred != clean_pred for _, _, adv_pred in variants):
            original_flip += 1

    result = {
        "paired_adversarial_variants": len(paired),
        "unique_original_examples_attacked": len(grouped),
        "clean_accuracy_on_attacked_variants": float(accuracy_score(labels, clean_preds)),
        "adversarial_variant_accuracy": float(accuracy_score(labels, adv_preds)),
        "adversarial_precision": float(prec), "adversarial_recall": float(rec), "adversarial_f1": float(f1),
        "variant_level_prediction_flip_rate": sum(int(cp != ap) for cp, ap in zip(clean_preds, adv_preds)) / len(paired),
        "variant_level_asr": sum(1 for _, c, r in paired if int(c["prediction"]) == int(r["label"]) and int(r["prediction"]) != int(r["label"])) / max(1, sum(1 for _, c, r in paired if int(c["prediction"]) == int(r["label"]))),
        "original_level_prediction_flip_rate": original_flip / len(grouped),
        "original_level_worst_case_asr": original_success / original_eligible if original_eligible else None,
        "original_examples_initially_correct": original_eligible,
        "original_examples_successfully_attacked": original_success,
        "metric_note": "Original-level success means at least one generated variant for that original pair is misclassified. Variant rows are not treated as independent originals."
    }
    out = Path(args.output_json); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2)); print(f"Saved: {out}")

if __name__ == "__main__": main()
