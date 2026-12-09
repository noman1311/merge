"""Conservative Java whitespace transformation.

It inserts line breaks after selected punctuation only outside strings and
comments. It does not rename identifiers or alter tokens. The transformation
is intended as a semantics-preserving formatting perturbation.
"""

def reformat_java(source: str) -> str:
    out = []
    i = 0
    state = "code"  # code, string, char, line_comment, block_comment
    escaped = False
    paren_depth = 0
    n = len(source)

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if state == "code":
            if ch == '"':
                state = "string"
                out.append(ch)
            elif ch == "'":
                state = "char"
                out.append(ch)
            elif ch == "/" and nxt == "/":
                state = "line_comment"
                out.extend([ch, nxt])
                i += 1
            elif ch == "/" and nxt == "*":
                state = "block_comment"
                out.extend([ch, nxt])
                i += 1
            else:
                out.append(ch)
                if ch == "(":
                    paren_depth += 1
                elif ch == ")":
                    paren_depth = max(0, paren_depth - 1)
                elif ch in "{}" and (not out or (len(out) > 1 and out[-2] != "\n")):
                    if i + 1 < n and nxt not in "\r\n":
                        out.append("\n")
                elif ch == ";" and paren_depth == 0:
                    if i + 1 < n and nxt not in "\r\n":
                        out.append("\n")
        elif state == "string":
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                state = "code"
        elif state == "char":
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "'":
                state = "code"
        elif state == "line_comment":
            out.append(ch)
            if ch in "\r\n":
                state = "code"
        elif state == "block_comment":
            out.append(ch)
            if ch == "*" and nxt == "/":
                out.append(nxt)
                i += 1
                state = "code"
        i += 1

    transformed = "".join(out)
    # Normalize excessive blank lines only; preserve all non-whitespace tokens.
    while "\n\n\n" in transformed:
        transformed = transformed.replace("\n\n\n", "\n\n")
    return transformed
