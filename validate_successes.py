"""Check every successful greedy attack with AlphaCheck.java (javac scoping).

Run from the project root:
  javac -d /tmp/ac AlphaCheck.java
  python validate_successes.py --classes /tmp/ac results/adversarial/final_greedy_*.jsonl
"""
import argparse, base64, json, re, subprocess, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, ".")
from adversarial.greedy_attack import parse, body_start
from clonemerging.data.bigclonebench_loader import DEFAULT_DATASET_DIR, BigCloneBenchDataset

p = argparse.ArgumentParser(); p.add_argument("files", nargs="+")
p.add_argument("--classes", default="."); p.add_argument("--dataset_dir", default=None)
a = p.parse_args()
data = BigCloneBenchDataset(split="test", tokenizer=None, max_length=512,
                            dataset_dir=Path(a.dataset_dir) if a.dataset_dir else DEFAULT_DATASET_DIR)
java = subprocess.Popen(["java", "-cp", a.classes, "AlphaCheck"], stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, text=True)
b64 = lambda s: base64.b64encode(s.encode()).decode()

def leading_dead(code, n):
    if not n:
        return []
    root, toks = parse(code)
    pos, found = body_start(code, root, toks), []
    for _ in range(n):
        m = re.compile(r"\s*(?:int|String)\s+(\w+)\s*=[^;]*;").match(code, pos)
        found.append(m.group(1)); pos = m.end()
    return found

for path in a.files:
    counts, flagged = Counter(), []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if not r["success"]:
            continue
        ids = data.samples[r["sample_index"]][1:3]
        verdicts = []
        for side, (s, i) in enumerate(zip("ab", ids)):
            new = r["code_" + s]
            dead = leading_dead(new, r["edits"].count(["dead_code", side]))
            java.stdin.write(f"x\t{b64(data.code_map[i])}\t{b64(new)}\t{','.join(dead)}\n")
            java.stdin.flush()
            verdicts.append(java.stdout.readline().split("\t")[1].strip())
        v = next((x for x in verdicts if x != "SAME"), "SAME")
        counts[v] += 1
        if v != "SAME":
            flagged.append((r["sample_index"], v, any(e[0] == "swap" for e in r["edits"])))
    print(path, dict(counts))
    print("  flagged (sample, verdict, used_swap):", flagged)
