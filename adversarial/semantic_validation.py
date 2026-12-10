"""Compilation-based validation for Java identifier-renaming variants.

This validator compiles each snippet inside a synthetic class and adds common
JDK imports. It is intentionally conservative: a snippet that depends on
missing surrounding code, parameters, project classes, or non-JDK libraries
is reported as inconclusive rather than as an invalid transformation.
"""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

CLASS_NAME = "__CloneAttackWrapper__"

# Common JDK packages used by CodeXGLUE/BigCloneBench Java snippets.
DEFAULT_IMPORTS = (
    "java.io.*",
    "java.net.*",
    "java.util.*",
    "java.util.regex.*",
    "java.nio.*",
    "java.nio.file.*",
    "java.text.*",
    "java.math.*",
    "java.security.*",
    "java.sql.*",
    "java.time.*",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify_compiler_error(stderr):
    """Classify common reasons an extracted method cannot compile alone."""
    text = (stderr or "").lower()

    if "cannot find symbol" in text or "package " in text and " does not exist" in text:
        return "missing_import_or_external_context"
    if "class, interface, enum, or record expected" in text:
        return "snippet_not_a_complete_class_member"
    if "reached end of file while parsing" in text or "illegal start" in text:
        return "syntax_or_incomplete_snippet"
    return "other_compilation_error"


def compile_method(source, output_dir, extra_imports=None, timeout=30):
    """Compile a Java method/member snippet in a synthetic wrapper class."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    java_file = output_dir / f"{CLASS_NAME}.java"

    imports = list(DEFAULT_IMPORTS)
    if extra_imports:
        for item in extra_imports:
            item = item.strip()
            if item and item not in imports:
                imports.append(item)

    import_block = "\n".join(f"import {item};" for item in imports)
    wrapped_source = (
        f"{import_block}\n"
        f"class {CLASS_NAME} {{\n"
        f"{source}\n"
        f"}}\n"
    )
    java_file.write_text(wrapped_source, encoding="utf-8")

    command = [
        "javac",
        "-g:none",
        "-proc:none",
        "-d",
        str(output_dir),
        str(java_file),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
    )

    class_file = output_dir / f"{CLASS_NAME}.class"
    compiled = result.returncode == 0 and class_file.exists()

    return {
        "compiled": compiled,
        "stderr": result.stderr,
        "stdout": result.stdout,
        "class_file": class_file if compiled else None,
        "error_category": None if compiled else classify_compiler_error(result.stderr),
        "imports_added": imports,
    }


def validate_transformation(original, transformed, extra_imports=None, timeout=30):
    """Compile both versions identically and compare class-file hashes."""
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        original_result = compile_method(
            original, root / "original", extra_imports, timeout
        )
        transformed_result = compile_method(
            transformed, root / "transformed", extra_imports, timeout
        )

        report = {
            "original_compilation": "passed" if original_result["compiled"] else "failed",
            "transformed_compilation": (
                "passed" if transformed_result["compiled"] else "failed"
            ),
            "original_error_category": original_result["error_category"],
            "transformed_error_category": transformed_result["error_category"],
            "bytecode_comparison": "not_applicable",
            "validation_status": "inconclusive",
            "original_error": original_result["stderr"][:3000],
            "transformed_error": transformed_result["stderr"][:3000],
            "imports_added": original_result["imports_added"],
            "validation_scope": (
                "Compilation in an isolated synthetic wrapper with common JDK imports; "
                "not a complete project-context or formal semantic-equivalence proof."
            ),
        }

        if not original_result["compiled"]:
            report["validation_status"] = "original_not_compilable_in_isolation"
            report["inconclusive_reason"] = original_result["error_category"]
            return report

        if not transformed_result["compiled"]:
            report["validation_status"] = "transformed_compilation_failed"
            report["inconclusive_reason"] = transformed_result["error_category"]
            return report

        original_hash = sha256_file(original_result["class_file"])
        transformed_hash = sha256_file(transformed_result["class_file"])
        identical = original_hash == transformed_hash

        report["original_class_sha256"] = original_hash
        report["transformed_class_sha256"] = transformed_hash
        report["bytecode_comparison"] = "identical" if identical else "different"
        report["validation_status"] = (
            "compiled_and_bytecode_identical"
            if identical
            else "compiled_but_bytecode_different"
        )
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--stats_json", default=None)
    parser.add_argument("--max_variants", type=int, default=0,
                        help="0 validates all records.")
    parser.add_argument("--extra_import", action="append", default=[],
                        help="Additional Java import, e.g. java.awt.*. Repeat as needed.")
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()

    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    stats_path = (
        Path(args.stats_json)
        if args.stats_json
        else output_path.with_suffix(".stats.json")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    counts = {}
    total = 0

    with input_path.open(encoding="utf-8") as src, output_path.open(
        "w", encoding="utf-8"
    ) as dst:
        for line_no, line in enumerate(src, 1):
            if args.max_variants and total >= args.max_variants:
                break
            if not line.strip():
                continue

            try:
                row = json.loads(line)
                side = row.get("attack_side")
                if side == "a":
                    original, transformed = row["original_code_a"], row["code_a"]
                elif side == "b":
                    original, transformed = row["original_code_b"], row["code_b"]
                else:
                    raise ValueError(f"Unsupported attack_side: {side!r}")

                result = validate_transformation(
                    original,
                    transformed,
                    extra_imports=args.extra_import,
                    timeout=args.timeout,
                )
                report = {
                    "attack_id": row.get("attack_id"),
                    "sample_index": row.get("sample_index"),
                    "sample_id": row.get("sample_id"),
                    "attack_side": side,
                    "renamed_identifier": row.get("renamed_identifier"),
                    **result,
                }
            except FileNotFoundError as exc:
                report = {
                    "validation_status": "javac_not_found",
                    "error": str(exc),
                }
            except subprocess.TimeoutExpired as exc:
                report = {
                    "validation_status": "compiler_timeout",
                    "error": str(exc),
                }
            except Exception as exc:
                report = {
                    "validation_status": "validator_error",
                    "error": f"{type(exc).__name__}: {exc}",
                }

            report["input_line"] = line_no
            dst.write(json.dumps(report, ensure_ascii=False) + "\n")
            status = report.get("validation_status", "unknown")
            counts[status] = counts.get(status, 0) + 1
            total += 1

    both_compiled = (
        counts.get("compiled_and_bytecode_identical", 0)
        + counts.get("compiled_but_bytecode_different", 0)
    )
    stats = {
        "input_jsonl": str(input_path),
        "output_jsonl": str(output_path),
        "variants_processed": total,
        "validation_status_counts": dict(sorted(counts.items())),
        "both_compiled": both_compiled,
        "bytecode_identical": counts.get("compiled_and_bytecode_identical", 0),
        "bytecode_different": counts.get("compiled_but_bytecode_different", 0),
        "not_compilable_or_inconclusive": total - both_compiled,
        "note": (
            "A failed standalone compilation is inconclusive when the extracted "
            "snippet needs surrounding parameters, imports, project classes, or "
            "dependencies. Identical class-file hashes are evidence only under "
            "this wrapper/compiler setup, not universal proof of equivalence."
        ),
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Detailed results: {output_path}")
    print(f"Statistics: {stats_path}")


if __name__ == "__main__":
    main()
