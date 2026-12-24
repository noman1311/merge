"""Apply greedy_attack's own edit generator to BCB test functions and check every output with AlphaCheck.java.

Run from the project root:
  javac -d /tmp/ac AlphaCheck.java
  python validate_attack_space.py --data data.jsonl --test test.txt --classes /tmp/ac
"""
import argparse, base64, json, random, re, subprocess, sys, time
from collections import Counter
sys.path.insert(0, ".")
from adversarial.greedy_attack import candidates, declared_names, parse, body_start, MAX_DEAD

p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--test", required=True)
p.add_argument("--classes", default="."); p.add_argument("--start", type=int, default=0)
p.add_argument("--stop", type=int, default=10**9); p.add_argument("--out", default="validation.jsonl")
a = p.parse_args()

code = {j["idx"]: j["func"] for j in map(json.loads, open(a.data, encoding="utf-8"))}
ids = sorted({x for line in open(a.test) for x in line.split()[:2]})
names = Counter()
for c in random.Random(2027).sample(list(code.values()), 1500):
    try: names.update(declared_names(parse(c)[0]))
    except Exception: pass
pool = [n for n, _ in names.most_common(300) if len(n) > 1]
b64 = lambda s: base64.b64encode(s.encode()).decode()
DEAD = re.compile(r"\n    (?:int|String) (\w+) = ")

java = subprocess.Popen(["java", "-cp", a.classes, "AlphaCheck"], stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, text=True)
def leading_dead(new, n):
    """Names of the n inserted statements at the top of the body (a later rename may have renamed them)."""
    root, toks = parse(new)
    pos, found = body_start(new, root, toks), []
    for _ in range(n):
        m = re.compile(r"\s*(?:int|String)\s+(\w+)\s*=[^;]*;").match(new, pos)
        found.append(m.group(1)); pos = m.end()
    return found

def check(orig, new, dead):
    java.stdin.write(f"x\t{b64(orig)}\t{b64(new)}\t{','.join(dead)}\n"); java.stdin.flush()
    return java.stdout.readline().split("\t")[1].strip()

t0 = time.time()
with open(a.out, "a", encoding="utf-8") as out:
    for n, fid in enumerate(ids[a.start:a.stop], a.start):
        if time.time() - t0 > 270:
            print("RESUME", n, "of", len(ids)); break
        orig, rng = code[fid], random.Random(2027 + n)
        def emit(kind, new, dead):
            v = check(orig, new, dead)
            out.write(json.dumps({"fn": fid, "kind": kind, "verdict": v,
                                  **({"code": new, "dead": dead} if v != "SAME" else {})}) + "\n")
        # 1) every single edit: one new name per variable, every safe swap, dead code, format
        at, seen_dead = body_start_safe = (None, 0)
        single = candidates(orig, pool, rng, 0, names_per_var=1)
        if single:
            root, toks = parse(orig); at = body_start(orig, root, toks)
        for kind, new in single:
            if kind == "dead_code":
                if seen_dead: continue
                seen_dead = 1
                emit(kind, new, [DEAD.match(new[at:]).group(1)])
            else:
                emit(kind, new, [])
        # 2) one stacked chain of up to 10 random edits, to test composition
        cur, n_dead = orig, 0
        for _ in range(10):
            opts = candidates(cur, pool, rng, n_dead, names_per_var=1)
            if not opts: break
            kind = rng.choice(sorted({k for k, _ in opts}))
            cur = rng.choice([c for k, c in opts if k == kind])
            n_dead += kind == "dead_code"
        if cur != orig:
            emit("chain10", cur, leading_dead(cur, n_dead) if n_dead else [])
    else:
        print("DONE", len(ids))
