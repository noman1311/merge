"""
Conservative AST-guided Java expression commutativity attack.

Swaps simple operands of selected commutative binary operators.
This is a syntax-validated transformation, not a formal proof of
behavioral equivalence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import javalang
from javalang.tree import BinaryOperation, MemberReference, Literal


@dataclass
class ExpressionAttackResult:
    code: str
    changed: bool
    operator: Optional[str] = None
    left_operand: Optional[str] = None
    right_operand: Optional[str] = None
    reason: str = ""


# Deliberately exclude + (String concatenation), && and || (short-circuiting).
# The selected operators are commutative at the operator level.
COMMUTATIVE_OPERATORS = {"*", "&", "|", "^", "==", "!="}


def _parse_wrapped(source: str):
    wrapped = "class __CloneAttackWrapper__ {\n" + source + "\n}"
    tree = javalang.parse.parse(wrapped)
    return wrapped, tree


def _line_col_to_offset(source: str, line: int, column: int):
    """Convert wrapped-source coordinates to original-source character offset."""
    if line < 2:
        return None

    lines = source.splitlines(keepends=True)
    source_line = line - 2  # synthetic wrapper occupies line 1

    if source_line < 0 or source_line >= len(lines):
        return None

    return sum(len(line_text) for line_text in lines[:source_line]) + column - 1


def _simple_operand_span(source: str, node):
    """
    Return (start, end, text) only for a simple identifier or literal.

    Complex expressions, qualified fields, method calls, array accesses,
    unary expressions, etc. are intentionally skipped.
    """
    if isinstance(node, MemberReference):
        if node.qualifier:
            return None
        if node.selectors:
            return None
        if node.prefix_operators or node.postfix_operators:
            return None
        expected = node.member

    elif isinstance(node, Literal):
        if node.prefix_operators or node.postfix_operators or node.selectors:
            return None
        expected = node.value

    else:
        return None

    position = getattr(node, "position", None)
    if position is None:
        return None

    start = _line_col_to_offset(source, position.line, position.column)
    if start is None:
        return None

    end = start + len(expected)

    if source[start:end] != expected:
        return None

    return start, end, expected


def generate_all_expression_commutativity(source: str):
    """
    Generate one independent variant for every eligible commutative
    binary expression in the source.

    Only simple identifiers and literals are swapped.
    """
    if not source or not source.strip():
        return []

    try:
        _, tree = _parse_wrapped(source)
    except Exception:
        return []

    candidates = []

    for _, node in tree:
        if not isinstance(node, BinaryOperation):
            continue

        if node.operator not in COMMUTATIVE_OPERATORS:
            continue

        left = _simple_operand_span(source, node.operandl)
        right = _simple_operand_span(source, node.operandr)

        if left is None or right is None:
            continue

        left_start, left_end, left_text = left
        right_start, right_end, right_text = right

        if left_start == right_start:
            continue

        if max(left_start, right_start) < min(left_end, right_end):
            continue

        candidates.append((
            node.operator,
            left,
            right,
        ))

    results = []
    seen = set()

    for candidate_number, (operator, left, right) in enumerate(candidates):
        left_start, left_end, left_text = left
        right_start, right_end, right_text = right

        edits = [
            (left_start, left_end, right_text),
            (right_start, right_end, left_text),
        ]

        transformed = source

        for start, end, replacement in sorted(edits, reverse=True):
            transformed = (
                transformed[:start] +
                replacement +
                transformed[end:]
            )

        if transformed == source or transformed in seen:
            continue

        try:
            _parse_wrapped(transformed)
        except Exception:
            continue

        seen.add(transformed)

        results.append(ExpressionAttackResult(
            code=transformed,
            changed=True,
            operator=operator,
            left_operand=left_text,
            right_operand=right_text,
            reason="ast_simple_operand_swap",
        ))

    return results


def generate_expression_commutativity(source: str):
    """
    Backward-compatible function: returns only the first variant.
    """
    results = generate_all_expression_commutativity(source)

    if results:
        return results[0]

    return ExpressionAttackResult(
        source,
        False,
        reason="no_safe_simple_commutative_expression",
    )