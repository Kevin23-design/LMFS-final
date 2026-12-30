"""Filter MBPP training functions statically. Never run downloaded code."""

import ast
import json
from pathlib import Path


allowed = set(
    "math cmath collections itertools functools operator heapq re bisect string statistics fractions decimal typing array copy datetime numbers".split()
)
blocked = set(
    "exec eval compile globals locals vars getattr setattr delattr open input breakpoint help exit quit dir type object super os sys subprocess memoryview importlib builtins".split()
)


def check(row, allowed_ids=range(601, 975)):
    if row["task_id"] not in allowed_ids:
        return
    try:
        tree = ast.parse(row["code"])
        tests = row["test_list"]
        expressions = [ast.parse(t).body[0] for t in tests]
        assert len(tests) == 3 and all(isinstance(t, ast.Assert) for t in expressions)
        assert all(isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef)) for n in tree.body)
        for root in [tree, *expressions]:
            for n in ast.walk(root):
                if isinstance(n, ast.ImportFrom):
                    assert n.module in allowed and not n.level
                if isinstance(n, ast.Import):
                    assert all(a.name in allowed for a in n.names)
                if isinstance(n, ast.alias):
                    assert not n.name.startswith(("_", "*"))
                if isinstance(n, ast.Attribute):
                    assert not n.attr.startswith("_") and n.attr not in {"format", "format_map"}
                if isinstance(n, ast.Name):
                    assert not n.id.startswith("__") and n.id not in blocked
                assert not isinstance(n, (ast.ClassDef, ast.While, ast.With, ast.Global))
        name = expressions[0].test.left.func.id
        f = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        assert all(t.test.left.func.id == name for t in expressions)
        assert all(len(ast.parse(t).body) == 1 for t in tests)
    except (SyntaxError, AssertionError, AttributeError, StopIteration, IndexError):
        return
    src = ast.unparse(tree)
    return dict(
        id=row["task_id"],
        text=row["text"].strip(),
        signature=f"def {name}({ast.unparse(f.args)}):",
        code=src,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    rows = map(json.loads, Path("data/raw/mbpp.jsonl").read_text().splitlines())
    good = [f for row in rows if (f := check(row))]
    Path("data/raw/checked.json").write_text(json.dumps(good, ensure_ascii=False))
    print(len(good), "programs selected")
