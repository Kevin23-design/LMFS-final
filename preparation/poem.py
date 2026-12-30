"""Three disjoint mask schedules and new-mask validation on the same poems."""

import hashlib
import json
import random
import re
from pathlib import Path
from agent.model_client import build_prompt

FULL = "《诗经》填空。请按原序默写整篇诗，只输出诗文。"
MARK = "＿"
SOURCE = Path("data/raw/poems.json")
DATA = Path("data/poem")


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)


def item(kind, key, variant, text, answer, **meta):
    messages = [
        {"role": "user", "content": [{"type": "text", "text": text}]},
        {"role": "assistant", "content": answer},
    ]
    return dict(
        id=sha(text)[:24],
        kind=kind,
        group=key,
        variant=variant,
        messages=messages,
        **meta,
    )


def mask(text, hidden):
    return "".join(MARK if i in hidden and c.isalnum() else c for i, c in enumerate(text))


def shape(s):
    return "".join(c for c in s if c.isalnum() or c == MARK)


def blocks(full):
    return [m.span() for m in re.finditer(r"\w+[^\w\n]*", full)]


def make(key, full, direction, original, shown, unit):
    assert len(original) == len(shown) == len(full)
    assert all(
        (x == y or x == MARK) and (y == z or y == MARK and z.isalnum())
        for x, y, z in zip(original, shown, full, strict=True)
    )
    assert original.count(MARK) - shown.count(MARK) == (3 if shown != original else 0)
    hint = FULL + "\n" + shown if shown != original else None
    state = {
        "kind": "poem",
        "prompt": FULL + "\n" + original,
        "events": [],
        "hint": hint,
        "tiles": [],
        "turn": 1,
        "team": "A",
    }
    if hint:
        state["events"] = [{"turn": 1, "team": "A", "action": "help", "value": hint}]
    return item(
        "poem",
        key,
        direction + ("_hint" if hint else ""),
        build_prompt(state),
        full,
        mask=shown,
        original=original,
        unit=unit,
    )


def create(full, mode, gen, avoid):
    ix = [i for i, c in enumerate(full) if c.isalnum()]
    positions = list(dict.fromkeys([a for a, _ in blocks(full) if 5 <= a < len(full) - 5]))
    for iteration in range(300):
        if mode in ("next", "previous"):
            sep = gen.choice(positions if positions and iteration < 20 else ix[4:-3])
            hidden = {j for j in ix if (j < sep) == (mode == "previous")}
        elif mode == "middle":
            size = gen.randint(5, max(5, len(ix) // 3))
            i = gen.randint(2, len(ix) - size - 2)
            hidden = set(ix) - set(ix[i : i + size])
        elif mode == "interval":
            i = gen.randint(2, len(ix) // 3)
            hidden = set(ix[i : gen.randint(max(i + 5, 2 * len(ix) // 3), len(ix) - 1)])
        else:
            step = gen.randint(3, 7)
            kept = {j for j in ix if gen.randrange(step) == 0}
            hidden = set(ix) - kept
        layout = mask(full, hidden)
        if 5 <= len(hidden) <= len(ix) - 5 and shape(layout) not in avoid:
            avoid.add(shape(layout))
            return layout
    raise ValueError(("mask space exhausted", mode, len(ix)))


def generate():
    avoided = set()
    gen = random.Random(220977)
    works = json.loads(SOURCE.read_text())
    assert len(works) == 305
    for index, part in enumerate(("round-1", "round-2", "round-3", "valid", "reserve")):
        values = []
        for j, item in enumerate(works):
            name = "·".join((item["chapter"], item["section"], item["title"]))
            full = "\n".join(item["content"])
            modes = [
                ("previous", "next"),
                ("middle", "interval"),
                ("previous", "scatter"),
                (("previous", "next", "middle", "interval")[j % 4],),
                ("previous" if j % 2 else "next", "middle" if j % 3 else "scatter"),
            ][index]
            for mode in modes:
                text = create(full, mode, gen, avoided)
                row = make(name, full, mode, text, text, "mixed")
                values.append(row)
        gen.shuffle(values)
        assert len(values) == len({row["id"] for row in values})
        write(DATA / f"{part}.jsonl", values)
        print(part, len(values))


if __name__ == "__main__":
    generate()
