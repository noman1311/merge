"""Check every successful greedy attack: only unused locals added and names changed consistently."""
import json
import sys
from pathlib import Path

import javalang
from javalang.tokenizer import Identifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def check(original, attacked, n_dead):
    a = list(javalang.tokenizer.tokenize(original))
    b = list(javalang.tokenizer.tokenize(attacked))
    if n_dead:
        parens = 0
        for at, t in enumerate(b):
            parens += {"(": 1, ")": -1}.get(t.value, 0)
            if t.value == "{" and parens == 0:
                break
        added, b = b[at + 1:at + 1 + 5 * n_dead], b[:at + 1] + b[at + 1 + 5 * n_dead:]
        rest = {t.value for t in b if isinstance(t, Identifier)}
        for i in range(0, len(added), 5):
            kind, name, eq, _, end = (t.value for t in added[i:i + 5])
            if kind not in ("int", "String") or eq != "=" or end != ";" or name in rest:
                return "bad_inserted_statement"
    if len(a) != len(b):
        return "token_count_differs"
    forward, backward = {}, {}
    for i, (x, y) in enumerate(zip(a, b)):
        member = (i and a[i - 1].value == ".") or (i + 1 < len(a) and a[i + 1].value == "(")
        if isinstance(x, Identifier) and isinstance(y, Identifier) and not member:
            if forward.setdefault(x.value, y.value) != y.value:
                return "inconsistent_rename"
            if backward.setdefault(y.value, x.value) != x.value:
                return "name_collision"
        elif x.value != y.value:
            return "other_change"
    return "ok"


def main():
    from collections import Counter
    from clonemerging.data.bigclonebench_loader import (
        DEFAULT_DATASET_DIR, BigCloneBenchDataset)
    data = BigCloneBenchDataset(split="test", tokenizer=None,
                                dataset_dir=DEFAULT_DATASET_DIR, max_length=512)
    for path in sys.argv[1:]:
        counts, flagged = Counter(), []
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if not r["success"]:
                continue
            ids = data.samples[r["sample_index"]][1:3]
            results = [check(data.code_map[i], r["code_" + s], r["edits"].count(["dead_code", n]))
                       for n, (s, i) in enumerate(zip("ab", ids))]
            bad = [x for x in results if x != "ok"]
            counts[bad[0] if bad else "ok"] += 1
            if bad:
                flagged.append((r["sample_index"], bad[0], any(e[0] == "swap" for e in r["edits"])))
        print(path, dict(counts))
        print("  flagged (sample, reason, used_swap):", flagged)


if __name__ == "__main__":
    main()
