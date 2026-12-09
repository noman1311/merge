"""Calculate paired clean-vs-adversarial robustness metrics from JSONL files."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clean_jsonl", required=True)
    p.add_argument("--adv_jsonl", required=True)
    p.add_argument("--output_json", required=True)
    args = p.parse_args()

    clean_rows = read_jsonl(args.clean_jsonl)
    adv_rows = read_jsonl(args.adv_jsonl)
    clean_by_index = {int(r["sample_index"]): r for r in clean_rows}

    labels, adv_preds = [], []
    flips = 0
    eligible = 0
    successful = 0
    paired = 0
    for row in adv_rows:
        idx = int(row["sample_index"])
        if idx not in clean_by_index:
            continue
        clean = clean_by_index[idx]
        if int(clean["label"]) != int(row["label"]):
            raise ValueError(f"Label mismatch for sample_index={idx}")
        paired += 1
        label = int(row["label"])
        clean_pred = int(clean["prediction"])
        adv_pred = int(row["prediction"])
        labels.append(label)
        adv_preds.append(adv_pred)
        flips += int(clean_pred != adv_pred)
        if clean_pred == label:
            eligible += 1
            successful += int(adv_pred != label)

    if not paired:
        raise RuntimeError("No adversarial examples matched clean sample indices")

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, adv_preds, average="binary", zero_division=0
    )
    clean_subset_preds = [int(clean_by_index[int(r["sample_index"])]["prediction"]) for r in adv_rows if int(r["sample_index"]) in clean_by_index]
    clean_subset_acc = accuracy_score(labels, clean_subset_preds)
    adv_acc = accuracy_score(labels, adv_preds)

    result = {
        "paired_adversarial_examples": paired,
        "clean_accuracy_on_attacked_subset": float(clean_subset_acc),
        "adversarial_accuracy": float(adv_acc),
        "adversarial_precision": float(precision),
        "adversarial_recall": float(recall),
        "adversarial_f1": float(f1),
        "accuracy_degradation": float(clean_subset_acc - adv_acc),
        "prediction_flip_rate": float(flips / paired),
        "attack_success_rate": float(successful / eligible) if eligible else None,
        "initially_correct_examples": eligible,
        "successful_attacks": successful,
        "prediction_flips": flips,
        "attack_success_rate_definition": "successful misclassifications / examples correctly classified cleanly, restricted to attacked examples",
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
