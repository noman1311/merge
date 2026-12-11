"""Model-guided greedy attack: stack small Java edits until the prediction flips."""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import javalang
from javalang import tree as T
from javalang.tokenizer import Identifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adversarial.attacks.java_expression_commutativity import (
    generate_all_expression_commutativity, _parse_wrapped, _line_col_to_offset)
from adversarial.attacks.java_formatting import reformat_java
from adversarial.check_expression_pilot import safety

MAX_DEAD = 2  # per side, so padding cannot push most code past 512 tokens


def parse(code):
    wrapped, root = _parse_wrapped(code)
    return root, list(javalang.tokenizer.tokenize(wrapped))


def declared_names(root):
    """Parameters and ordinary locals declared exactly once (no nested classes)."""
    count, ok = Counter(), []
    for path, n in root:
        if isinstance(n, T.ClassDeclaration) and len(path) > 2:
            return []
        if isinstance(n, T.ClassCreator) and n.body is not None:
            return []
        if isinstance(n, (T.FormalParameter, T.CatchClauseParameter, T.TryResource)):
            count[n.name] += 1
            if isinstance(n, T.FormalParameter):
                ok.append(n.name)
        elif isinstance(n, (T.LocalVariableDeclaration, T.VariableDeclaration)):
            for d in n.declarators:
                count[d.name] += 1
                if isinstance(n, T.LocalVariableDeclaration):
                    ok.append(d.name)
        elif isinstance(n, T.LambdaExpression):
            return []
    return [x for x in ok if count[x] == 1]


def rename(code, tokens, old, new):
    """Rename one variable; None if any occurrence is ambiguous."""
    hits, depth, decl_depth, closed = [], 0, None, False
    for i, t in enumerate(tokens):
        if t.value == "{":
            depth += 1
        elif t.value == "}":
            depth -= 1
            closed |= decl_depth is not None and depth < decl_depth
        if not isinstance(t, Identifier) or t.value != old:
            continue
        prev, nxt = tokens[i - 1].value, tokens[i + 1].value
        if prev in (".", "::") or nxt == "(":
            continue  # member or method name, not this variable
        if prev in ("break", "continue") or nxt == "::" or closed:
            return None  # label, method reference, or use outside its block
        if decl_depth is None:
            decl_depth = depth  # first occurrence must be the declaration
            if not (prev[0].isalpha() or prev in (">", "]", ",")):
                return None
        hits.append(_line_col_to_offset(code, t.position.line, t.position.column))
    for off in reversed(hits):
        if off is None or code[off:off + len(old)] != old:
            return None
        code = code[:off] + new + code[off + len(old):]
    return code if hits else None


def body_start(code, root, tokens):
    """Offset just after the first method's opening brace."""
    first = root.types[0].body[0]
    if not isinstance(first, T.MethodDeclaration) or not first.body:
        return None
    parens = 0
    started = False
    for t in tokens:
        started |= t.position >= first.position
        if not started:
            continue
        parens += {"(": 1, ")": -1}.get(t.value, 0)
        if t.value == "{" and parens == 0:
            off = _line_col_to_offset(code, t.position.line, t.position.column)
            return None if off is None else off + 1
    return None


def candidates(code, pool, rng, dead_used, names_per_var=4):
    """Yield (edit_type, new_code) for one function."""
    try:
        root, tokens = parse(code)
        swaps = generate_all_expression_commutativity(code)
    except Exception:
        return []
    used = {t.value for t in tokens}
    fresh = [n for n in pool if n not in used]
    out = []
    for r in swaps:
        try:
            if safety(code, r.code) == "safe":
                out.append(("swap", r.code))
        except Exception:
            pass
    for old in declared_names(root):
        for new in rng.sample(fresh, min(names_per_var, len(fresh))):
            changed = rename(code, tokens, old, new)
            if changed:
                out.append(("rename", changed))
    at = body_start(code, root, tokens)
    if at and dead_used < MAX_DEAD and fresh:
        for name in rng.sample(fresh, min(3, len(fresh))):
            for stmt in (f"int {name} = 0;", f'String {name} = "{name}";'):
                out.append(("dead_code", code[:at] + "\n    " + stmt + code[at:]))
    formatted = reformat_java(code)
    if formatted != code:
        out.append(("format", formatted))
    valid = []
    for kind, new_code in out:
        try:
            _parse_wrapped(new_code)
            valid.append((kind, new_code))
        except Exception:
            pass
    return valid


def attack(pair, label, score, visible, pool, args, seed):
    """score(list of (a, b)) -> list of P(true label)."""
    rng = random.Random(seed)
    current, edits, queries = list(pair), [], 0
    prob = clean = score([tuple(current)])[0]
    for _ in range(args.max_edits):
        options = []
        for side in (0, 1):
            dead = sum(e == ["dead_code", side] for e in edits)
            for kind, code in candidates(current[side], pool, rng, dead):
                new = list(current)
                new[side] = code
                options.append((kind, side, tuple(new)))
        rng.shuffle(options)
        options = [o for o in options if visible(tuple(current), o[2])]
        options = options[:args.max_candidates]
        if not options:
            break
        probs = score([o[2] for o in options])
        queries += len(options)
        best = min(range(len(options)), key=probs.__getitem__)
        kind, side, new = options[best]
        current, prob = list(new), probs[best]
        edits.append([kind, side])
        if prob < 0.5:
            break
    return {"clean_true_prob": clean, "final_true_prob": prob,
            "success": prob < 0.5, "edits": edits, "queries": queries,
            "code_a": current[0], "code_b": current[1]}


def summarize(rows):
    def block(rs):
        n = len(rs)
        if not n:
            return {"attacked": 0}
        return {
            "attacked": n,
            "successful": sum(r["success"] for r in rs),
            "asr_percent": 100 * sum(r["success"] for r in rs) / n,
            "mean_prob_drop": sum(r["clean_true_prob"] - r["final_true_prob"]
                                  for r in rs) / n,
            "mean_queries": sum(r["queries"] for r in rs) / n,
        }
    return {
        "all": block(rows),
        "clone_pairs": block([r for r in rows if r["label"] == 1]),
        "non_clone_pairs": block([r for r in rows if r["label"] == 0]),
        "edit_types_in_successes": Counter(
            e[0] for r in rows if r["success"] for e in r["edits"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--output_jsonl", required=True)
    p.add_argument("--dataset_dir", default=None)
    p.add_argument("--max_pairs", type=int, default=500)
    p.add_argument("--max_edits", type=int, default=10)
    p.add_argument("--max_candidates", type=int, default=32, help="per step")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--shuffle_pairs", action="store_true")
    args = p.parse_args()

    import torch
    from tqdm import tqdm
    from adversarial.evaluate_bcb import load_tokenizer
    from clonemerging.data.bigclonebench_loader import (
        DEFAULT_DATASET_DIR, BigCloneBenchDataset)
    from clonemerging.training.model import CloneDetectionModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    tok = load_tokenizer(Path(args.checkpoint_dir))
    model = CloneDetectionModel.load_pretrained(Path(args.checkpoint_dir)).to(device).eval()
    data = BigCloneBenchDataset(
        split="test", tokenizer=None, max_length=512,
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else DEFAULT_DATASET_DIR)

    # Realistic variable names harvested from other functions.
    names = Counter()
    for code in random.Random(args.seed).sample(
            list(data.code_map.values()), min(1500, len(data.code_map))):
        try:
            names.update(declared_names(parse(code)[0]))
        except Exception:
            pass
    pool = [n for n, _ in names.most_common(300) if len(n) > 1]

    def visible(old, new):
        kw = dict(truncation=True, max_length=512)
        return tok(*old, **kw)["input_ids"] != tok(*new, **kw)["input_ids"]

    def predict(pairs):
        probs = []
        for i in range(0, len(pairs), args.batch_size):
            a, b = zip(*pairs[i:i + args.batch_size])
            enc = tok(list(a), list(b), truncation=True, max_length=512,
                      padding="max_length", return_tensors="pt").to(device)
            with torch.inference_mode(), torch.autocast(
                    device, enabled=device == "cuda", dtype=torch.float16):
                logits = model(input_ids=enc["input_ids"],
                               attention_mask=enc["attention_mask"])["logits"]
            probs += torch.softmax(logits.float(), dim=-1).cpu().tolist()
        return probs

    out = Path(args.output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out.open("w", encoding="utf-8") as f:
        indices = range(min(args.max_pairs, len(data.samples)))
        if args.shuffle_pairs:
            indices = sorted(random.Random(args.seed).sample(range(len(data.samples)), len(indices)))
        for i in tqdm(indices):
            sample = data.samples[i]
            _, id_a, id_b, label, _, _ = sample
            label = int(label)
            pair = (data.code_map[id_a], data.code_map[id_b])
            score = lambda ps: [x[label] for x in predict(ps)]
            if score([pair])[0] <= 0.5:
                continue  # only attack initially correct pairs
            row = {"sample_index": i, "label": label,
                   **attack(pair, label, score, visible, pool, args, args.seed + i)}
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()

    report = {"settings": vars(args), **summarize(rows)}
    out.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
