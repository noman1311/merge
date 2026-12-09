import javalang
from javalang.tree import MethodDeclaration, ConstructorDeclaration, MemberReference, MethodInvocation

from clonemerging.data.bigclonebench_loader import (
    BigCloneBenchDataset, DEFAULT_DATASET_DIR
)

dataset = BigCloneBenchDataset(
    split="test",
    tokenizer=None,
    dataset_dir=DEFAULT_DATASET_DIR,
    max_length=512
)

def walk(node):
    """Recursively visit AST nodes."""
    if isinstance(node, javalang.ast.Node):
        yield node
        for child in node.children:
            if isinstance(child, (list, tuple)):
                for item in child:
                    yield from walk(item)
            else:
                yield from walk(child)

print("Total BCB test examples:", len(dataset))

for i, sample in enumerate(dataset.samples[:5]):
    sample_idx, id_a, id_b, label, clone_type, raw_line = sample

    for side, fid in [("A", id_a), ("B", id_b)]:
        code = dataset.code_map[fid]
        wrapped = "class __CloneAttackWrapper__ {\n" + code + "\n}"

        print("\n" + "=" * 75)
        print(f"EXAMPLE {i}, SIDE {side}, FUNCTION ID {fid}")

        try:
            tree = javalang.parse.parse(wrapped)
            wrapper = tree.types[0]

            methods = [
                m for m in wrapper.body
                if isinstance(m, (MethodDeclaration, ConstructorDeclaration))
            ]

            print("METHODS FOUND:", len(methods))

            for method in methods:
                print("\nMETHOD:", method.name)

                params = [
                    p.name for p in (method.parameters or [])
                ]
                print("PARAMETERS:", params)

                nodes = list(walk(method))

                for param in params:
                    member_refs = [
                        n for n in nodes
                        if isinstance(n, MemberReference)
                        and n.member == param
                    ]

                    invocation_qualifiers = [
                        n.qualifier for n in nodes
                        if isinstance(n, MethodInvocation)
                        and n.qualifier == param
                    ]

                    print(f"\nPARAMETER: {param}")
                    print("MemberReference occurrences:", len(member_refs))
                    print("MethodInvocation qualifiers:", invocation_qualifiers)

                    for ref in member_refs[:10]:
                        print(
                            "  MemberReference:",
                            ref.member,
                            "qualifier=",
                            ref.qualifier,
                            "position=",
                            ref.position
                        )

        except Exception as e:
            print("PARSER ERROR:", type(e).__name__, str(e))

