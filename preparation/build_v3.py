"""Team-authored tasks, built without reading the development answers."""

import os
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from . import build as b

old = Path("data/lmfs-v2")
out = b.out = Path("data/lmfs-v3")
rng = random.Random(1225)
cases = {}


def code_tasks():
    # Independently compute expected results and test only our generated functions.
    filters = [
        ("positive", "positive", "x > 0", lambda x: x > 0),
        ("negative", "negative", "x < 0", lambda x: x < 0),
        ("even", "even", "x % 2 == 0", lambda x: not x & 1),
        ("odd", "odd", "x % 2 != 0", lambda x: bool(x & 1)),
        ("triples", "divisible by three", "x % 3 == 0", lambda x: x % 3 == 0),
        ("small", "strictly between -5 and 5", "abs(x) < 5", lambda x: -5 < x < 5),
    ]
    maps = [
        ("square", "square each retained value", "x ** 2", lambda x: x * x),
        ("abs", "take the absolute value of each", "abs(x)", lambda x: max(x, -x)),
        ("cube", "cube each", "x ** 3", lambda x: x * x * x),
        ("double", "double each", "2*x", lambda x: x + x),
        ("next", "add one to each", "x+1", lambda x: x + 1),
        (
            "mod",
            "take the Python remainder of each modulo 7",
            "x % 7",
            lambda x: x - 7 * (x // 7),
        ),
    ]
    reductions = [
        ("sum", "their sum", "sum(values)", sum),
        (
            "count",
            "the number of distinct results",
            "len(set(values))",
            lambda vs: len(dict.fromkeys(vs)),
        ),
        (
            "unique",
            "a list without duplicates, preserving first occurrence",
            "list(dict.fromkeys(values))",
            lambda vs: [v for i, v in enumerate(vs) if v not in vs[:i]],
        ),
        (
            "high",
            "the maximum, or None if empty",
            "max(values, default=None)",
            lambda vs: sorted(vs)[-1] if vs else None,
        ),
        (
            "reverse",
            "a list in reversed input order",
            "values[::-1]",
            lambda vs: list(reversed(vs)),
        ),
    ]
    for p, cond, test, accept in filters:
        for m, desc, expr, transform in maps:
            for r, goal, result, combine in reductions:
                name = f"{p}_{m}_{r}"
                sig = f"def {name}(nums):"
                q = (
                    f"Given a list of integers, keep only values that are {cond}, then {desc}. "
                    f"Return {goal}. Do not modify nums.\n请用 Python 3 标准库实现下面的函数，保持函数名和参数顺序。"
                    "只输出可直接运行的完整源代码（含必要的 import），不要 Markdown、测试或解释。\n"
                    + sig
                )
                code = f"{sig}\n    values = [{expr} for x in nums if {test}]\n    return {result}"
                scope = {}
                exec(code, scope)
                tests = []
                for xs in [
                    [],
                    [0],
                    [-7, 7, 1, 1, 0, -4, -4],
                    [-3, -6],
                    list(range(-10, 11)),
                    rng.choices(range(-100, 101), k=22),
                ]:
                    expected = combine([transform(x) for x in xs if accept(x)])
                    copy = xs.copy()
                    assert scope[name](copy) == expected and xs == copy
                    tests.append(f"assert {name}({xs!r}) == {expected!r}")
                b.add("code", "team-" + p + "-" + m, q, code, r)
                cases[b.rows[-1]["id"]] = tests


def objects():
    # Extend the same tree branches as v1 so no target migrates across splits.
    trees = defaultdict(list)
    for line in Path(__file__).with_name("objects.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            cat, *parts = line.split("|")
            trees[cat].append(parts)
    for cat, tree in trees.items():
        names = [name for row in tree for name in row[-2:]]
        intro = (
            f"开局提示：目标属于「{cat}」。\n20 问猜物。裁判已选定一个目标。双方轮流提一个可用是或否回答的问题"
            "（ask），或直接猜一个名称（answer），共用最多 20 轮。中英文均可。"
        )
        for i, leaf in enumerate(tree):
            for bit, target in enumerate(leaf[-2:]):
                path = [
                    (
                        "ask",
                        leaf[j] + "？",
                        "no" if ((2 * i + bit) >> (4 - j)) & 1 else "yes",
                    )
                    for j in range(5)
                ]
                for turn in (8, 12, 16, 20):
                    # Opponent guesses and incorrect answers are public, never include the target.
                    ask = turn in (8, 16)
                    known = path[:4] if ask else path
                    distractors = [n for n in names if n not in leaf[-2:]]
                    history = known + [
                        ("answer", x, "wrong")
                        for x in rng.sample(distractors, turn - 1 - len(known))
                    ]
                    rng.shuffle(history)
                    events = []
                    for j, (action, text, verdict) in enumerate(history, 1):
                        team = "A" if j % 2 else "B"
                        events.extend(
                            [
                                dict(team=team, turn=j, action=action, value=text),
                                dict(team=team, turn=j, action=verdict),
                            ]
                        )
                    label = "ASK: " + path[-1][1] if ask else "ANSWER: " + target
                    b.add(
                        "object",
                        f"{cat}-{i // 2}",
                        intro,
                        label,
                        f"late-{i}-{bit}-{turn}",
                        events=events,
                        turn=turn,
                    )


def rebus():
    # Hand-authored literal and homophonic clues. No character text on the image.
    clues = {
        "中国地名": "青岛:🟢🏝️ 海口:🌊👄 长沙:📏🏖️ 洛阳:🐪☀️ 大理:🐘🍐 重庆:🔁🎉 沈阳:⬇️☀️ "
        "黄山:🟡⛰️ 白山:⚪⛰️ 黑龙江:⚫🐲🌊 海南:🌊⬇️ 金华:🥇🌸 马鞍山:🐴🪑⛰️ 珠海:💎🌊 "
        "石家庄:🪨🏠🏘️ 舟山:🛶⛰️ 银川:🥈🏞️ 西安:⬅️🛡️ 南宁:⬇️🤫 唐山:🍬⛰️ "
        "宁波:🤫🌊 北京:⬆️🏙️ 南昌:⬇️☀️☀️ 包头:📦👤 东莞:➡️🥣 温州:🌡️🛶 "
        "天水:☁️💧💧 三亚:3️⃣🥈 十堰:🔟🦆 九江:9️⃣🌊 三门峡:3️⃣🚪🏞️",
        "中国历史人物": "李白:🍐⚪ 白居易:⚪🏠1️⃣ 岳飞:🌙✈️ "
        "李时珍:🍐⏰🪡 关羽:🔒🪶 张飞:📄✈️ 刘备:🌊🛏️ 曹操:🌿🤸 "
        "诸葛亮:🐷🕊️💡 孔子:🕳️👶 孟子:💤👶 韩信:🥶✉️ 司马光:4️⃣🐴💡 "
        "屈原:〰️⭕ 马超:🐴🦸 黄忠:🟡🔔 王维:👑🧣",
    }
    font = ImageFont.truetype(os.getenv("FONT_EMOJI", "Apple Color Emoji.ttc"), 96)
    for category, items in clues.items():
        for item in items.split():
            name, icons = item.split(":")
            img = Image.new("RGB", (int(font.getlength(icons)) + 40, 144), "white")
            ImageDraw.Draw(img).text((20, 24), icons, font=font, embedded_color=True)
            q = f"按顺序结合图标的含义、方向或谐音，猜一个{len(name)}字{category}。只写名称。"
            for hint in ("", name[0]):
                b.add("picture", name, q, name, "hint" if hint else "direct", img, hint)


if __name__ == "__main__":
    (out / "images").mkdir(exist_ok=True, parents=True)
    rows = []
    for split in ("train", "valid"):
        for line in (old / (split + ".jsonl")).open():
            row = json.loads(line)
            rows.append(row)
            for part in row["messages"][0]["content"]:
                if part["type"] == "image":
                    p = part["image"]
                    if not (out / p).exists():
                        shutil.copyfile(old / p, out / p)
    code_tasks()
    objects()
    rebus()
    for r in b.rows:
        r.update(source="team-" + r["kind"], source_id=r["id"])
    rows.extend(b.rows)
    assert len({r["id"] for r in rows}) == len(rows)
    rng.shuffle(rows)
    with (out / "candidates.jsonl").open("w") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)
    (out / "cases.json").write_text(json.dumps(cases))
    provenance = dict(parent="lmfs-v2", added=Counter(r["source"] for r in b.rows))
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(provenance)
