"""Conservative AST-guided Java method-parameter renaming using javalang.

Only renames a parameter when its declaration and unqualified references can
be located unambiguously. Unsupported Java syntax and ambiguous cases are
skipped. This is a source-level transformation, not a formal proof of
semantic equivalence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import javalang
from javalang.tokenizer import Identifier
from javalang.tree import MethodDeclaration, ConstructorDeclaration, MemberReference


@dataclass
class RenameResult:
    code: str
    changed: bool
    old_name: Optional[str] = None
    new_name: Optional[str] = None
    reason: str = ""
    references_changed: int = 0


def _line_col_to_offset(source: str, line: int, column: int) -> Optional[int]:
    if line < 2:  # line 1 is the synthetic wrapper class
        return None
    lines = source.splitlines(keepends=True)
    source_line = line - 2
    if source_line < 0 or source_line >= len(lines):
        return None
    return sum(len(x) for x in lines[:source_line]) + column - 1


def _identifier_tokens(wrapped: str):
    return [t for t in javalang.tokenizer.tokenize(wrapped) if isinstance(t, Identifier)]


def _parse_wrapped(source: str):
    wrapped = "class __CloneAttackWrapper__ {\n" + source + "\n}"
    tree = javalang.parse.parse(wrapped)
    return wrapped, tree


def _fresh_name(old: str, used: set[str], seed: int) -> str:
    # Deterministic, legal Java identifiers. Avoid common API-like names.
    stem = f"renamedVar{seed}"
    candidate = stem
    suffix = 1
    while candidate in used or candidate == old:
        candidate = f"{stem}_{suffix}"
        suffix += 1
    return candidate


def rename_one_parameter(source: str, seed: int = 0) -> RenameResult:
    if not source or not source.strip():
        return RenameResult(source, False, reason="empty_source")
    try:
        wrapped, tree = _parse_wrapped(source)
        tokens = _identifier_tokens(wrapped)
    except (javalang.parser.JavaSyntaxError, javalang.tokenizer.LexerError, TypeError, IndexError) as exc:
        return RenameResult(source, False, reason=f"java_parse_failed:{type(exc).__name__}")
    except Exception as exc:
        return RenameResult(source, False, reason=f"java_parse_failed:{type(exc).__name__}")

    methods = []
    for _, node in tree.filter((MethodDeclaration, ConstructorDeclaration)):
        # Ignore methods not contained in the synthetic wrapper's direct class body only
        methods.append(node)

    if not methods:
        return RenameResult(source, False, reason="no_method_declaration")

    # Try each parameter in a deterministic order. A parameter is eligible only
    # if its name is unique among declarations in that method and all references
    # are unqualified MemberReference nodes.
    candidate_no = 0
    for method in methods:
        params = list(getattr(method, "parameters", None) or [])
        if not params:
            continue
        method_nodes = [n for _, n in method]
        local_decl_names = {
            getattr(n, "name", None)
            for n in method_nodes
            if getattr(n, "name", None) and n.__class__.__name__ in {
                "VariableDeclarator", "FormalParameter", "InferredFormalParameter",
                "CatchClauseParameter", "TryResource"
            }
        }
        member_refs = [n for n in method_nodes if isinstance(n, MemberReference)]
        method_pos = getattr(method, "position", None)
        if method_pos is None:
            continue
        method_start = _line_col_to_offset(source, method_pos.line, method_pos.column)
        if method_start is None:
            continue

        # Find the method body opening brace after the method start. The
        # signature lies before it, so parameter declaration tokens can be
        # identified without touching method names or body references.
        body_open = source.find("{", method_start)
        if body_open < 0:
            continue

        for param in params:
            old = getattr(param, "name", None)
            if not old or old in {"this", "super"}:
                continue
            # Any other declaration of this spelling in the method makes
            # reference resolution ambiguous; skip instead of guessing.
            declarations = sum(1 for n in method_nodes if getattr(n, "name", None) == old and
                               n.__class__.__name__ in {"VariableDeclarator", "FormalParameter", "InferredFormalParameter", "CatchClauseParameter", "TryResource"})
            if declarations != 1:
                continue

            refs = []
            unsafe_ref = False
            for ref in member_refs:
                if getattr(ref, "member", None) != old:
                    continue
                if getattr(ref, "qualifier", None):
                    # obj.x / this.x is a field/member, not this parameter.
                    continue
                if ref.position is None:
                    unsafe_ref = True
                    break
                off = _line_col_to_offset(source, ref.position.line, ref.position.column)
                if off is None or source[off:off + len(old)] != old:
                    unsafe_ref = True
                    break
                refs.append(off)
            if unsafe_ref:
                continue

            # Find the declaration occurrence in the method signature.
            declaration_offsets = []
            for tok in tokens:
                if tok.value != old or tok.position is None:
                    continue
                off = _line_col_to_offset(source, tok.position.line, tok.position.column)
                if off is not None and method_start <= off < body_open and source[off:off + len(old)] == old:
                    declaration_offsets.append(off)
            # Parameter name must appear exactly once in signature. If an
            # annotation/type also happens to use the same identifier, skip.
            if len(declaration_offsets) != 1:
                continue
            decl_off = declaration_offsets[0]

            used = set(local_decl_names)
            used.update(t.value for t in tokens)
            new = _fresh_name(old, used, seed + candidate_no)
            candidate_no += 1

            edits = [(decl_off, decl_off + len(old))]
            edits.extend((off, off + len(old)) for off in refs)
            # Deduplicate and apply from right to left.
            if len({a for a, _ in edits}) != len(edits):
                continue
            changed = source
            for start, end in sorted(edits, reverse=True):
                changed = changed[:start] + new + changed[end:]

            # Parse again after the edit. Never emit syntactically invalid code.
            try:
                _parse_wrapped(changed)
            except Exception:
                continue
            return RenameResult(
                code=changed, changed=True, old_name=old, new_name=new,
                reason="ast_parameter_rename", references_changed=len(refs),
            )

    return RenameResult(source, False, reason="no_unambiguous_parameter_candidate")
