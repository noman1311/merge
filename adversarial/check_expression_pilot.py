"""Safety, model-visibility and ASR check for expression-swap predictions.

safe = both swapped operands are literals or locals/parameters in scope.
visible = the model's (truncated) input_ids actually changed.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import javalang
from javalang import tree as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adversarial.attacks.java_expression_commutativity import (
    COMMUTATIVE_OPERATORS, _parse_wrapped, _simple_operand_span)


def walk(node, scope, found):
    """Yield (BinaryOperation, names of locals visible there) into found."""
    if isinstance(node, (list, tuple)):
        inner = set(scope)
        for item in node:
            walk(item, inner, found)
        return
    if not isinstance(node, javalang.ast.Node):
        return
    if isinstance(node, (T.ClassDeclaration, T.ClassCreator, T.InnerClassCreator)):
        scope = set()  # conservative: class fields may shadow outer locals
    elif isinstance(node, (T.MethodDeclaration, T.ConstructorDeclaration)):
        scope = {p.name for p in node.parameters}
    elif isinstance(node, (T.ForStatement, T.TryStatement, T.LambdaExpression)):
        scope = set(scope)
        if isinstance(node, T.TryStatement):
            scope |= {r.name for r in node.resources or []}
    elif isinstance(node, T.CatchClause):
        scope = scope | {node.parameter.name}
    if isinstance(node, (T.LocalVariableDeclaration, T.VariableDeclaration)):
        for d in node.declarators:
            scope.add(d.name)
            walk(d.initializer, scope, found)
        return
    if isinstance(node, T.BinaryOperation):
        found.append((node, set(scope)))
    for child in node.children:
        walk(child, scope, found)


def safety(original, transformed):
    _, root = _parse_wrapped(original)
    found = []
    walk(root, set(), found)
    for node, scope in found:
        if node.operator not in COMMUTATIVE_OPERATORS:
            continue
        spans = [_simple_operand_span(original, n)
                 for n in (node.operandl, node.operandr)]
        if None in spans:
            continue
        (a, b, left), (c, d, right) = spans
        if original[:a] + right + original[b:c] + left + original[d:] != transformed:
            continue
        ok = all(isinstance(n, T.Literal) or n.member in scope
                 for n in (node.operandl, node.operandr))
        return "safe" if ok else "field_or_unresolved"
    return "swap_not_matched"


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(rows, clean):
    correct, broken = set(), set()
    for r in rows:
        i = r["sample_index"]
        if clean[i]["prediction"] == r["label"]:
            correct.add(i)
            if r["prediction"] != r["label"]:
                broken.add(i)
    shifts = [abs(r["logits_or_probabilities"][1]
                  - clean[r["sample_index"]]["logits_or_probabilities"][1])
              for r in rows]
    return {
        "variants": len(rows),
        "initially_correct_originals": len(correct),
        "successful_originals": len(broken),
        "asr_percent": 100 * len(broken) / len(correct) if correct else None,
        "mean_abs_prob_shift": sum(shifts) / len(shifts) if shifts else None,
        "max_abs_prob_shift": max(shifts, default=None),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clean_jsonl", required=True)
    p.add_argument("--adv_jsonl", required=True, help="prediction file")
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--output_json", required=True)
    args = p.parse_args()

    from adversarial.evaluate_bcb import load_tokenizer
    tok = load_tokenizer(Path(args.checkpoint_dir))

    def ids(a, b):
        return tok(a, b, truncation=True, max_length=512)["input_ids"]

    clean = {r["sample_index"]: r for r in read(args.clean_jsonl)}
    rows = read(args.adv_jsonl)
    for r in rows:
        s = r["attack_side"]
        r["safety"] = safety(r[f"original_code_{s}"], r[f"code_{s}"])
        r["visible"] = ids(r["original_code_a"], r["original_code_b"]) != ids(
            r["code_a"], r["code_b"])

    report = {
        "safety_counts": Counter(r["safety"] for r in rows),
        "visible_variants": sum(r["visible"] for r in rows),
        "all": summarize(rows, clean),
        "visible": summarize([r for r in rows if r["visible"]], clean),
        "safe_and_visible": summarize(
            [r for r in rows if r["visible"] and r["safety"] == "safe"], clean),
    }
    Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
