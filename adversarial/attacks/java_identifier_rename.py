"""Conservative AST-guided Java method-parameter renaming using javalang.

Supports unqualified parameter references, parameter receivers (p.method()),
and parameter-qualified member access (p.field). Ambiguous/shadowed cases are
skipped. Parsing is a syntax check, not proof of semantic equivalence.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Optional

import javalang
from javalang.tokenizer import Identifier
from javalang.tree import (
    MethodDeclaration, ConstructorDeclaration, MemberReference, MethodInvocation
)


@dataclass
class RenameResult:
    code: str
    changed: bool
    old_name: Optional[str] = None
    new_name: Optional[str] = None
    reason: str = ""
    references_changed: int = 0
    diagnostics: dict = None

    def __post_init__(self):
        if self.diagnostics is None:
            self.diagnostics = {}


def _line_col_to_offset(source: str, line: int, column: int) -> Optional[int]:
    """Convert wrapped-source 1-based coordinates to original-source offsets."""
    if line < 2:
        return None
    lines = source.splitlines(keepends=True)
    source_line = line - 2  # wrapper class occupies line 1
    if source_line < 0 or source_line >= len(lines):
        return None
    return sum(len(x) for x in lines[:source_line]) + column - 1


def _walk(node):
    if isinstance(node, javalang.ast.Node):
        yield node
        for child in node.children:
            if isinstance(child, (list, tuple)):
                for item in child:
                    yield from _walk(item)
            else:
                yield from _walk(child)


def _parse_wrapped(source: str):
    wrapped = "class __CloneAttackWrapper__ {\n" + source + "\n}"
    tree = javalang.parse.parse(wrapped)
    return wrapped, tree


def _fresh_name(used: set[str], seed: int) -> str:
    base = f"renamedVar{seed}"
    candidate = base
    suffix = 1
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def _qualifier_offset(source: str, node, old: str, tokens=None) -> Optional[int]:
    """Locate the receiver identifier for an AST-qualified access.

    In javalang, both MemberReference and MethodInvocation positions point to
    the qualifier/receiver token in expressions such as ``obj.field`` and
    ``obj.method()``. They do not point to the member or method name.
    """
    node_pos = getattr(node, "position", None)
    if node_pos is None:
        return None

    offset = _line_col_to_offset(source, node_pos.line, node_pos.column)
    if offset is None:
        return None

    if source[offset:offset + len(old)] != old:
        return None

    # Confirm that the AST position begins an identifier token with the
    # expected spelling. This guards against stale or unexpected positions.
    if tokens is not None:
        matching = any(
            isinstance(token, Identifier)
            and token.value == old
            and token.position == node_pos
            for token in tokens
        )
        if not matching:
            return None

    return offset


def rename_one_parameter(source: str, seed: int = 0) -> RenameResult:
    if not source or not source.strip():
        return RenameResult(source, False, reason="empty_source")

    try:
        wrapped, tree = _parse_wrapped(source)
        # Keep the complete token stream: punctuation such as `::` and `.`
        # is required for detecting unsupported reference forms and locating
        # qualified parameter uses. Filter identifiers only where needed.
        tokens = list(javalang.tokenizer.tokenize(wrapped))
        identifier_tokens = [t for t in tokens if isinstance(t, Identifier)]
    except Exception as exc:
        return RenameResult(source, False, reason=f"java_parse_failed:{type(exc).__name__}")

    # BCB snippets are method fragments. Their declarations are direct members
    # of the synthetic wrapper class, not discovered via tree.filter(tuple).
    wrapper = tree.types[0]
    methods = [n for n in wrapper.body
               if isinstance(n, (MethodDeclaration, ConstructorDeclaration))]
    if not methods:
        return RenameResult(source, False, reason="no_method_declaration")

    skip_reasons = Counter()
    methods_with_parameters = 0

    for method_index, method in enumerate(methods):
        params = list(getattr(method, "parameters", None) or [])
        if not params:
            skip_reasons["no_parameters"] += 1
            continue
        methods_with_parameters += 1
        nodes = list(_walk(method))

        # Reject methods with nested declarations: resolving captured variables
        # in local/anonymous classes needs a fuller Java symbol resolver.
        nested_declarations = [n for n in nodes if n is not method and
                               isinstance(n, (MethodDeclaration, ConstructorDeclaration))]
        if nested_declarations:
            skip_reasons["unsupported_nested_declaration"] += 1
            continue

        declaration_types = {
            "VariableDeclarator", "FormalParameter", "InferredFormalParameter",
            "CatchClauseParameter", "TryResource"
        }
        local_decl_names = {
            getattr(n, "name", None) for n in nodes
            if n.__class__.__name__ in declaration_types and getattr(n, "name", None)
        }
        member_refs = [n for n in nodes if isinstance(n, MemberReference)]
        invocations = [n for n in nodes if isinstance(n, MethodInvocation)]

        method_pos = getattr(method, "position", None)
        if method_pos is None:
            skip_reasons["declaration_position_missing"] += 1
            continue
        method_start = _line_col_to_offset(source, method_pos.line, method_pos.column)
        if method_start is None:
            skip_reasons["declaration_position_missing"] += 1
            continue
        body_open = source.find("{", method_start)
        if body_open < 0:
            skip_reasons["declaration_position_missing"] += 1
            continue

        for param_index, param in enumerate(params):
            old = getattr(param, "name", None)
            if not old or old in {"this", "super"}:
                continue

            # A same-named local/catch/resource variable can shadow the parameter.
            declarations = sum(
                1 for n in nodes
                if n.__class__.__name__ in declaration_types
                and getattr(n, "name", None) == old
            )
            if declarations != 1:
                skip_reasons["shadowing_detected"] += 1
                continue

            ref_offsets = []
            unsafe = False
            # Method references such as p::method and p::new are not
            # currently rewritten. Skip rather than risk leaving a stale
            # reference after renaming the parameter.
            for token_index, token in enumerate(tokens[:-1]):
                if (
                    token.value == old
                    and tokens[token_index + 1].value == "::"
                ):
                    unsafe = True
                    break

            if unsafe:
                skip_reasons["method_reference_detected"] += 1
                continue
            # Bare uses: foo(parameter), return parameter, parameter[index], etc.
            for ref in member_refs:
                if getattr(ref, "member", None) == old and not getattr(ref, "qualifier", None):
                    if ref.position is None:
                        unsafe = True
                        break
                    off = _line_col_to_offset(source, ref.position.line, ref.position.column)
                    if off is None or source[off:off + len(old)] != old:
                        unsafe = True
                        break
                    ref_offsets.append(off)
                # Parameter used as receiver: parameter.field
                elif getattr(ref, "qualifier", None) == old:
                    off = _qualifier_offset(source, ref, old, tokens)
                    if off is None:
                        unsafe = True
                        break
                    ref_offsets.append(off)
            if unsafe:
                skip_reasons["reference_position_missing"] += 1
                continue

            # Parameter used as method receiver: parameter.method(...)
            for call in invocations:
                if getattr(call, "qualifier", None) == old:
                    off = _qualifier_offset(source, call, old, tokens)
                    if off is None:
                        unsafe = True
                        break
                    ref_offsets.append(off)
            if unsafe:
                skip_reasons["reference_position_missing"] += 1
                continue

            # Find exactly one parameter declaration token between method start
            # and body opening brace. This avoids editing same-spelled type names.
            declaration_offsets = []
            for tok in identifier_tokens:
                if tok.value != old or tok.position is None:
                    continue
                off = _line_col_to_offset(source, tok.position.line, tok.position.column)
                if (off is not None and method_start <= off < body_open
                        and source[off:off + len(old)] == old):
                    declaration_offsets.append(off)
            if len(declaration_offsets) != 1:
                skip_reasons["declaration_position_missing"] += 1
                continue

            # Ensure all edits are distinct and inside the method body/signature.
            edits = [(declaration_offsets[0], declaration_offsets[0] + len(old))]
            edits.extend((off, off + len(old)) for off in ref_offsets)
            if len({start for start, _ in edits}) != len(edits):
                skip_reasons["invalid_edit_offsets"] += 1
                continue
            if any(start < 0 or end > len(source) for start, end in edits):
                skip_reasons["invalid_edit_offsets"] += 1
                continue

            used = {t.value for t in tokens} | local_decl_names
            new = _fresh_name(used, seed + method_index * 100 + param_index)
            changed = source
            for start, end in sorted(edits, reverse=True):
                changed = changed[:start] + new + changed[end:]

            try:
                _parse_wrapped(changed)
            except Exception:
                skip_reasons["transformed_parse_failed"] += 1
                continue

            return RenameResult(
                code=changed,
                changed=True,
                old_name=old,
                new_name=new,
                reason="ast_parameter_rename",
                references_changed=len(ref_offsets),
                diagnostics=dict(skip_reasons),
            )

    if not methods_with_parameters and not skip_reasons:
        reason = "no_parameters"
    elif skip_reasons:
        reason = skip_reasons.most_common(1)[0][0]
    else:
        reason = "no_eligible_parameter"

    return RenameResult(
        source,
        False,
        reason=reason,
        diagnostics=dict(skip_reasons),
    )
