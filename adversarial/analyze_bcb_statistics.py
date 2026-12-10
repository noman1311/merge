#!/usr/bin/env python3
"""
Full-BCB paired statistical analysis for TIES, WUDI, and PCB.

Reads per-example clean and adversarial JSONL predictions, pairs by sample_index,
checks labels/identities, and reports:
- clean accuracy over unique attacked originals
- original-level worst-case adversarial accuracy
- original-level ASR with 95% Wilson confidence interval
- clean-vs-worst-case paired McNemar exact test
- paired model-vs-model McNemar tests on the intersection where both models
  classified the clean original correctly

The unit of analysis for original-level tests is one original BCB pair,
not each generated variant.
"""
import argparse
import json
import math
from pathlib import Path

MODELS = ("ties", "wudi", "pcb")
IDENTITY_FIELDS = ("sample_id", "function_id_a", "function_id_b")


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}, line {line_no}: {exc}")


def wilson_interval(successes, total, z=1.959963984540054):
    if total == 0:
        return None, None
    p = successes / total
    denom = 1 + z*z/total
    center = (p + z*z/(2*total)) / denom
    half = z * math.sqrt((p*(1-p)/total) + (z*z/(4*total*total))) / denom
    return max(0.0, center-half), min(1.0, center+half)


def mcnemar_exact(b, c):
    """Two-sided exact binomial McNemar p-value; b/c are discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P[X <= k] for X~Binomial(n, 0.5), doubled and capped at 1.
    # Recurrence avoids requiring scipy.
    prob = 2.0 ** (-n)
    cumulative = prob
    for i in range(1, k + 1):
        prob *= (n - i + 1) / i
        cumulative += prob
    return min(1.0, 2.0 * cumulative)


def analyze_model(name, clean_path, adv_path):
    # sample_index -> (label, clean prediction, identity tuple)
    clean = {}
    clean_count = 0
    for row in read_jsonl(clean_path):
        idx = int(row["sample_index"])
        identity = tuple(str(row.get(k, "")) for k in IDENTITY_FIELDS)
        value = (int(row["label"]), int(row["prediction"]), identity)
        if idx in clean:
            raise ValueError(f"{name}: duplicate clean sample_index {idx}")
        clean[idx] = value
        clean_count += 1

    # sample_index -> [label, clean_pred, variant_count, any_adv_wrong, any_flip]
    grouped = {}
    variant_count = 0
    for row in read_jsonl(adv_path):
        idx = int(row["sample_index"])
        if idx not in clean:
            raise ValueError(f"{name}: adversarial sample_index {idx} missing from clean")
        clabel, cpred, cidentity = clean[idx]
        alabel = int(row["label"])
        if clabel != alabel:
            raise ValueError(f"{name}: label mismatch at sample_index={idx}")
        aidentity = tuple(str(row.get(k, "")) for k in IDENTITY_FIELDS)
        for field, cv, av in zip(IDENTITY_FIELDS, cidentity, aidentity):
            if cv and av and cv != av:
                raise ValueError(f"{name}: {field} mismatch at sample_index={idx}")

        apred = int(row["prediction"])
        if idx not in grouped:
            grouped[idx] = [alabel, cpred, 0, False, False]
        g = grouped[idx]
        g[2] += 1
        g[3] = g[3] or (apred != alabel)
        g[4] = g[4] or (apred != cpred)
        variant_count += 1

    if not grouped:
        raise ValueError(f"{name}: no paired adversarial examples")

    n_attacked = len(grouped)
    clean_correct = 0
    clean_wrong_adv_all_correct = 0
    successful_originals = 0
    original_flip = 0
    adv_worst_case_correct = 0
    total_variants = variant_count

    # Keep per-original flags for paired model comparisons.
    per_original = {}
    for idx, (label, cpred, count, any_adv_wrong, any_flip) in grouped.items():
        cc = (cpred == label)
        adv_wc_correct = not any_adv_wrong
        if cc:
            clean_correct += 1
            if any_adv_wrong:
                successful_originals += 1
        if (not cc) and adv_wc_correct:
            clean_wrong_adv_all_correct += 1
        if adv_wc_correct:
            adv_worst_case_correct += 1
        if any_flip:
            original_flip += 1
        per_original[idx] = {
            "clean_correct": cc,
            "attack_success": bool(cc and any_adv_wrong),
            "adv_worst_case_correct": adv_wc_correct,
        }

    asr = successful_originals / clean_correct if clean_correct else None
    ci_low, ci_high = wilson_interval(successful_originals, clean_correct)

    # Paired correctness comparison: clean correct vs all generated variants correct.
    # b: clean correct -> worst-case adversarial incorrect (degradation)
    # c: clean incorrect -> worst-case adversarial correct (recovery)
    b = successful_originals
    c = clean_wrong_adv_all_correct
    clean_vs_adv_p = mcnemar_exact(b, c)

    result = {
        "model": name.upper(),
        "clean_test_examples": clean_count,
        "paired_adversarial_variants": total_variants,
        "unique_original_examples_attacked": n_attacked,
        "unique_original_clean_accuracy_on_attacked": clean_correct / n_attacked,
        "original_level_worst_case_adversarial_accuracy": adv_worst_case_correct / n_attacked,
        "original_examples_initially_correct": clean_correct,
        "original_examples_successfully_attacked": successful_originals,
        "original_level_worst_case_asr": asr,
        "original_level_asr_95pct_wilson_ci": [ci_low, ci_high],
        "original_level_prediction_flip_rate": original_flip / n_attacked,
        "clean_correct_to_adv_failure": b,
        "clean_wrong_to_adv_all_variants_correct": c,
        "clean_vs_worst_case_adversarial_mcnemar_exact_p": clean_vs_adv_p,
        "note": (
            "Original-level worst-case adversarial correctness requires every generated "
            "variant for an original pair to be correct. ASR denominator includes only "
            "attacked originals classified correctly in the clean run."
        ),
    }
    return result, per_original


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clean_ties", required=True)
    p.add_argument("--clean_wudi", required=True)
    p.add_argument("--clean_pcb", required=True)
    p.add_argument("--adv_ties", required=True)
    p.add_argument("--adv_wudi", required=True)
    p.add_argument("--adv_pcb", required=True)
    p.add_argument("--output_json", required=True)
    args = p.parse_args()

    paths = {
        "ties": (args.clean_ties, args.adv_ties),
        "wudi": (args.clean_wudi, args.adv_wudi),
        "pcb": (args.clean_pcb, args.adv_pcb),
    }
    summaries = {}
    per_originals = {}
    for model in MODELS:
        print(f"Analyzing {model.upper()}...", flush=True)
        summary, per = analyze_model(model, *paths[model])
        summaries[model] = summary
        per_originals[model] = per

    comparisons = {}
    for i, m1 in enumerate(MODELS):
        for m2 in MODELS[i+1:]:
            common = set(per_originals[m1]) & set(per_originals[m2])
            # Restrict comparison to originals both models classified correctly
            # before attack, so both have the same eligible denominator.
            eligible = [
                idx for idx in common
                if per_originals[m1][idx]["clean_correct"]
                and per_originals[m2][idx]["clean_correct"]
            ]
            s1 = sum(per_originals[m1][idx]["attack_success"] for idx in eligible)
            s2 = sum(per_originals[m2][idx]["attack_success"] for idx in eligible)
            # McNemar discordances: m1-only success vs m2-only success.
            b = sum(
                per_originals[m1][idx]["attack_success"]
                and not per_originals[m2][idx]["attack_success"]
                for idx in eligible
            )
            c = sum(
                per_originals[m2][idx]["attack_success"]
                and not per_originals[m1][idx]["attack_success"]
                for idx in eligible
            )
            comparisons[f"{m1.upper()}_vs_{m2.upper()}"] = {
                "common_original_examples": len(common),
                "common_clean_correct_eligible_examples": len(eligible),
                f"{m1.upper()}_successful_attacks": s1,
                f"{m2.upper()}_successful_attacks": s2,
                f"{m1.upper()}_asr_on_common_eligible": s1 / len(eligible) if eligible else None,
                f"{m2.upper()}_asr_on_common_eligible": s2 / len(eligible) if eligible else None,
                "discordant_m1_only_success": b,
                "discordant_m2_only_success": c,
                "paired_mcnemar_exact_p": mcnemar_exact(b, c),
                "note": "Paired comparison restricted to original pairs both models classified correctly before attack."
            }

    # Holm step-down adjustment for the three pairwise model-comparison p-values.
    comparison_items = list(comparisons.items())
    ordered = sorted(
        comparison_items,
        key=lambda item: item[1]["paired_mcnemar_exact_p"]
    )
    running_max = 0.0
    m = len(ordered)
    for rank, (key, value) in enumerate(ordered):
        raw_p = value["paired_mcnemar_exact_p"]
        adjusted = min(1.0, (m - rank) * raw_p)
        running_max = max(running_max, adjusted)
        value["paired_mcnemar_holm_adjusted_p"] = running_max

    output = {
        "analysis": "Full BCB identifier-renaming adversarial robustness",
        "models": summaries,
        "paired_model_comparisons": comparisons,
        "multiple_comparison_note": (
            "Holm-adjusted p-values are included for the three pairwise model comparisons."
        ),
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
