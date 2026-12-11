"""Print successful greedy-attack examples from a greedy_*.jsonl output file."""
import argparse
import json
import sys
from pathlib import Path


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_edits(edits):
    return ", ".join(f"{kind}@side_{'A' if side == 0 else 'B'}" for kind, side in edits)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl_path", help="Path to greedy_*.jsonl results file")
    parser.add_argument("--limit", type=int, default=0, help="Max successes to print (0 = all)")
    parser.add_argument("--label", type=int, choices=[0, 1], default=None, help="Filter by true label")
    args = parser.parse_args()

    path = Path(args.jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Results file not found: {path}")

    rows = read_jsonl(path)
    successes = [r for r in rows if r.get("success")]
    if args.label is not None:
        successes = [r for r in successes if int(r.get("label", -1)) == args.label]

    total = len(rows)
    total_succ = sum(1 for r in rows if r.get("success"))
    asr = (100.0 * total_succ / total) if total else 0.0
    print(f"File: {path}")
    print(f"Attacked: {total} | Successful: {total_succ} ({asr:.2f}% ASR) | Showing: {len(successes) if not args.limit else min(args.limit, len(successes))}")
    print("=" * 80)

    shown = successes[:args.limit] if args.limit > 0 else successes
    for idx, row in enumerate(shown, 1):
        label = row.get("label")
        label_name = "clone" if label == 1 else "non-clone"
        clean_p = row.get("clean_true_prob", 0.0)
        final_p = row.get("final_true_prob", 0.0)
        print(
            f"\n[{idx}] sample_index={row.get('sample_index')} | "
            f"label={label} ({label_name}) | "
            f"P(true): {clean_p:.4f} -> {final_p:.4f} | "
            f"queries={row.get('queries')} | "
            f"edits({len(row.get('edits', []))}): {format_edits(row.get('edits', []))}"
        )
        print("-" * 80)
        print("--- code_a ---")
        print(row.get("code_a", "").rstrip())
        print("--- code_b ---")
        print(row.get("code_b", "").rstrip())
        print("=" * 80)


if __name__ == "__main__":
    main()
