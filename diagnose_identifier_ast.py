from pathlib import Path
import javalang
from clonemerging.data.bigclonebench_loader import (
    BigCloneBenchDataset, DEFAULT_DATASET_DIR
)
from javalang.tree import MethodDeclaration, ConstructorDeclaration, MemberReference

dataset = BigCloneBenchDataset(
    split="test",
    tokenizer=None,
    dataset_dir=DEFAULT_DATASET_DIR,
    max_length=512
)

print("Total BCB test examples:", len(dataset))

for i, sample in enumerate(dataset.samples[:5]):
    sample_idx, id_a, id_b, label, clone_type, raw_line = sample

    for side, fid in [("A", id_a), ("B", id_b)]:
        code = dataset.code_map[fid]

        print("\n" + "=" * 75)
        print(f"EXAMPLE {i}, SIDE {side}, FUNCTION ID {fid}")
        print("CODE:")
        print(code[:1800])

        wrapped = "class __CloneAttackWrapper__ {\n" + code + "\n}"

        try:
            tree = javalang.parse.parse(wrapped)
            print("\nPARSER: SUCCESS")

            methods = [
                node for _, node in tree.filter(
                    (MethodDeclaration, ConstructorDeclaration)
                )
            ]

            print("METHODS FOUND:", len(methods))

            for j, method in enumerate(methods):
                params = [
                    getattr(p, "name", None)
                    for p in (method.parameters or [])
                ]
                print(f"  METHOD {j}: {method.name}")
                print("  PARAMETERS:", params)

                refs = [
                    node.member
                    for _, node in method
                    if isinstance(node, MemberReference)
                ]
                print("  MEMBER REFERENCES:", refs[:40])

        except Exception as e:
            print("\nPARSER ERROR:", type(e).__name__, str(e))

