import argparse
import json
from pathlib import Path
from collections import Counter

import javalang
from javalang.tokenizer import Identifier
from javalang.tree import MethodDeclaration, ConstructorDeclaration


def parse_wrapped(code):
    wrapped = "class __CloneAttackAuditWrapper__ {\n" + code + "\n}"
    return javalang.parse.parse(wrapped)


def identifier_tokens(code):
    wrapped = "class __CloneAttackAuditWrapper__ {\n" + code + "\n}"
    return [
        (type(token).__name__, token.value)
        for token in javalang.tokenizer.tokenize(wrapped)
    ]


def method_declarations(tree):
    wrapper = tree.types[0]
    return [
        node for node in wrapper.body
        if isinstance(node, (MethodDeclaration, ConstructorDeclaration))
    ]


def audit_row(row):
    errors = []

    side = row.get("attack_side")
    if side not in ("a", "b"):
        return ["invalid_attack_side"]

    original_a = row.get("original_code_a")
    original_b = row.get("original_code_b")
    code_a = row.get("code_a")
    code_b = row.get("code_b")

    if not all(isinstance(x, str) for x in
               (original_a, original_b, code_a, code_b)):
        return ["missing_or_invalid_code_fields"]

    # Confirm the untouched side was not modified.
    if side == "a" and code_b != original_b:
        errors.append("unmodified_side_b_changed")
    if side == "b" and code_a != original_a:
        errors.append("unmodified_side_a_changed")

    original = original_a if side == "a" else original_b
    transformed = code_a if side == "a" else code_b

    if original == transformed:
        errors.append("selected_side_was_not_changed")

    # Confirm original and transformed code both parse.
    try:
        original_tree = parse_wrapped(original)
    except Exception as exc:
        errors.append(f"original_parse_failed:{type(exc).__name__}")
        original_tree = None

    try:
        transformed_tree = parse_wrapped(transformed)
    except Exception as exc:
        errors.append(f"transformed_parse_failed:{type(exc).__name__}")
        transformed_tree = None

    rename = row.get("renamed_identifier") or {}
    old = rename.get("old")
    new = rename.get("new")

    if not isinstance(old, str) or not isinstance(new, str) or not old or not new:
        errors.append("invalid_rename_metadata")
        return errors

    # Compare complete lexical token streams. Only Identifier(old) -> Identifier(new)
    # changes are allowed. Comments are ignored by javalang; string tokens remain intact.
    try:
        before_tokens = identifier_tokens(original)
        after_tokens = identifier_tokens(transformed)

        if len(before_tokens) != len(after_tokens):
            errors.append("token_count_changed")
        else:
            changed = []
            for index, (before, after) in enumerate(
                zip(before_tokens, after_tokens)
            ):
                if before == after:
                    continue

                if before == ("Identifier", old) and after == ("Identifier", new):
                    changed.append(index)
                else:
                    errors.append(
                        f"unexpected_token_change_at_{index}:{before}->{after}"
                    )

            expected_changes = int(row.get("references_changed", -999)) + 1
            if len(changed) != expected_changes:
                errors.append(
                    f"changed_token_count_mismatch:"
                    f"actual_{len(changed)}_expected_{expected_changes}"
                )

            original_identifiers = {
                value for token_type, value in before_tokens
                if token_type == "Identifier"
            }
            if new in original_identifiers:
                errors.append("new_identifier_already_existed")

            if not changed:
                errors.append("no_identifier_tokens_changed")

    except Exception as exc:
        errors.append(f"token_audit_failed:{type(exc).__name__}")

    # Check that the parameter declaration itself changed in the AST.
    if original_tree is not None and transformed_tree is not None:
        before_methods = method_declarations(original_tree)
        after_methods = method_declarations(transformed_tree)

        old_declarations = [
            method for method in before_methods
            if any(getattr(p, "name", None) == old
                   for p in (method.parameters or []))
        ]
        new_declarations = [
            method for method in after_methods
            if any(getattr(p, "name", None) == new
                   for p in (method.parameters or []))
        ]

        if len(old_declarations) != 1:
            errors.append(
                f"original_parameter_declaration_count_{len(old_declarations)}"
            )
        if len(new_declarations) != 1:
            errors.append(
                f"transformed_parameter_declaration_count_{len(new_declarations)}"
            )

        if len(old_declarations) == 1 and len(new_declarations) == 1:
            if old_declarations[0].name != new_declarations[0].name:
                errors.append("method_name_changed")

    # Verify sample identity and label metadata are present.
    if "sample_index" not in row or "sample_id" not in row:
        errors.append("missing_sample_identity")
    if "label" not in row:
        errors.append("missing_clone_label")

    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_jsonl",
        default="results/adversarial/attacked_bcb_identifier_pilot.jsonl"
    )
    parser.add_argument(
        "--output_json",
        default="results/adversarial/attack_statistics/"
                "identifier_pilot_audit.json"
    )
    args = parser.parse_args()

    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_json)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    total = 0
    passed = 0
    failed = 0
    reasons = Counter()
    examples = []

    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            total += 1
            try:
                row = json.loads(line)
                errors = audit_row(row)
            except Exception as exc:
                errors = [f"row_exception:{type(exc).__name__}:{exc}"]

            if errors:
                failed += 1
                for error in errors:
                    reasons[error.split(":")[0]] += 1
                if len(examples) < 30:
                    examples.append({
                        "line": line_number,
                        "sample_id": row.get("sample_id") if "row" in locals() else None,
                        "attack_id": row.get("attack_id") if "row" in locals() else None,
                        "errors": errors
                    })
            else:
                passed += 1

    report = {
        "input_jsonl": str(input_path),
        "total_variants": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": passed / total if total else 0.0,
        "failure_reasons": dict(reasons),
        "first_failures": examples,
        "scope_note": (
            "Checks syntax, lexical token changes, parameter declarations, "
            "untouched pair side, and metadata. It does not prove behavioral "
            "equivalence or resolve all Java scopes."
        )
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nAudit report saved to: {output_path}")


if __name__ == "__main__":
    main()
