import hashlib
import subprocess
import tempfile
from pathlib import Path


CLASS_NAME = "__CloneAttackWrapper__"


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            digest.update(chunk)

    return digest.hexdigest()


def compile_method(source, output_dir):
    """
    Compile a Java method snippet inside a synthetic wrapper class.
    Returns compilation status and generated class path.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    java_file = output_dir / f"{CLASS_NAME}.java"

    wrapped_source = (
        f"class {CLASS_NAME} {{\n"
        + source
        + "\n}"
    )

    java_file.write_text(wrapped_source, encoding="utf-8")

    command = [
        "javac",
        "-g:none",
        "-proc:none",
        "-parameters",  # Remove this flag if parameter names should not be emitted.
        "-d",
        str(output_dir),
        str(java_file),
    ]

    # Important: -parameters records formal parameter names.
    # For this identifier-renaming experiment, we do NOT want that metadata.
    command.remove("-parameters")

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=30,
    )

    class_file = output_dir / f"{CLASS_NAME}.class"

    return {
        "compiled": result.returncode == 0 and class_file.exists(),
        "stderr": result.stderr,
        "class_file": class_file if class_file.exists() else None,
    }


def validate_transformation(original, transformed):
    """
    Compile original and transformed snippets using identical settings.
    Compare class-file hashes when both compile.
    """

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)

        original_result = compile_method(
            original, root / "original"
        )

        transformed_result = compile_method(
            transformed, root / "transformed"
        )

        report = {
            "original_compilation": (
                "passed" if original_result["compiled"]
                else "failed"
            ),
            "transformed_compilation": (
                "passed" if transformed_result["compiled"]
                else "failed"
            ),
            "bytecode_comparison": "not_applicable",
            "validation_status": "inconclusive",
            "original_error": original_result["stderr"][:2000],
            "transformed_error": transformed_result["stderr"][:2000],
        }

        if not original_result["compiled"]:
            report["validation_status"] = (
                "original_not_compilable_in_isolation"
            )
            return report

        if not transformed_result["compiled"]:
            report["validation_status"] = (
                "transformed_compilation_failed"
            )
            return report

        original_hash = sha256_file(
            original_result["class_file"]
        )

        transformed_hash = sha256_file(
            transformed_result["class_file"]
        )

        identical = original_hash == transformed_hash

        report["original_class_sha256"] = original_hash
        report["transformed_class_sha256"] = transformed_hash

        report["bytecode_comparison"] = (
            "identical" if identical else "different"
        )

        report["validation_status"] = (
            "compiled_and_bytecode_identical"
            if identical
            else "compiled_but_bytecode_different"
        )

        return report
