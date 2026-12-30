"""Build a deterministic candidate set on Mac. Run validate.py before use."""

import hashlib
import json
import random
import zipfile
from pathlib import Path
from .visual import pictures, math_tasks, cast

from agent.model_client import build_prompt
from .holdout import dev

raw = Path("data/raw")
out = Path("data/lmfs-v1")
(out / "images").mkdir(parents=True, exist_ok=True)
rng = random.Random(20261220)
rows = []
seen = {}


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def add(
    kind,
    group,
    question,
    answer,
    variant="plain",
    image=None,
    hint="",
    events=None,
    tiles=None,
    turn=1,
):
    if hint and events is None:
        events = [dict(team="A", turn=1, action="help", value=hint)]
    state = dict(
        kind=kind,
        prompt=question,
        hint=hint,
        events=events or [],
        tiles=tiles or [],
        team="A" if turn % 2 else "B",
        turn=turn,
    )
    prompt = build_prompt(state)
    group = f"{kind}/{group}"
    uid = digest(group + "#" + variant + prompt)[:20]
    user = [dict(type="text", text=prompt)]
    pic = ""
    if image is not None:
        pic = hashlib.sha256(image.tobytes()).hexdigest()[:24]
        rel = f"images/{pic}.png"
        if not (out / rel).exists():
            image.save(out / rel)
        user.append(dict(type="image", image=rel))
    key = digest(prompt + pic)
    if key in seen:
        assert seen[key] == answer, (question, answer, seen[key])
        return
    seen[key] = answer
    split = "valid" if int(digest(group)[:8], 16) % 10 == 0 else "train"
    rows.append(
        dict(
            id=uid,
            kind=kind,
            group=group,
            variant=variant,
            split=split,
            messages=[dict(role="user", content=user), dict(role="assistant", content=answer)],
        )
    )


def text_data():
    grid = lambda x: json.dumps(x, separators=(",", ":"))
    forbidden = {
        grid(json.loads(c["prompt"].split("--Test Input--")[1].split("--End")[0]))
        for c in dev
        if c["kind"] == "arc"
    }
    with zipfile.ZipFile(raw / "arc.zip") as z:
        for path in sorted(z.namelist()):
            if "/training/" not in path or not path.endswith(".json"):
                continue
            item = json.loads(z.read(path))
            if any(grid(x["input"]) in forbidden for x in item["test"] + item["train"]):
                continue
            q = "根据输入输出示例推断变换规律。只返回测试输入对应的 JSON 二维数字矩阵。\n--Training Examples--\n"
            for i, x in enumerate(item["train"]):
                q += f"--Example {i}--\nINPUT:\n{grid(x['input'])}\nOUTPUT:\n{grid(x['output'])}\n"
            for i, x in enumerate(item["test"]):
                prefix = (
                    q
                    + "--End of Training Examples--\n--Test Input--\n"
                    + grid(x["input"])
                    + "\n--End of Test Input--"
                )
                if len(prefix) <= 10000 and len(grid(x["output"])) <= 1100:
                    add("arc", Path(path).stem, prefix, grid(x["output"]), str(i))
    for p in json.loads((raw / "poems.json").read_text()):
        lines = p["content"]
        if p["title"] in ("桃夭", "关雎") or len(lines) < 2:
            continue
        full = "\n".join(lines)
        if len(full) > 300:
            continue
        for mode in ["prefix", "suffix", "hint"]:
            cut = max(1, len(lines) // 2)
            masked = [
                i
                for i, c in enumerate(full)
                if c.isalnum() and ((full[:i].count("\n") < cut) == (mode == "prefix"))
            ]
            if len(masked) < 5:
                continue

            def hide(indices):
                return "《诗经》填空。请按原序默写整篇诗，只输出诗文。\n" + "".join(
                    "＿" if i in indices else c for i, c in enumerate(full)
                )

            hint = hide(set(masked) - set(rng.sample(masked, 3))) if mode == "hint" else ""
            add("poem", digest(full)[:14], hide(set(masked)), full, mode, hint=hint)
    for r in json.loads((raw / "checked.json").read_text()):
        q = (
            r["text"]
            + "\n请用 Python 3 标准库实现下面的函数，保持函数名和参数顺序。只输出可直接运行的完整源代码（含必要的 import），不要 Markdown、测试或解释。\n"
            + r["signature"]
        )
        assert all(r["signature"] not in c["prompt"] for c in dev)
        add("code", r["id"], q, r["code"])
    for line in Path(__file__).with_name("riddles.txt").read_text().splitlines():
        q, a = line.split("|")
        add("riddle", a, "脑筋急转弯：" + q + " 只写一个简短的谜底，不解释。", a)


def objects():
    trees = {}
    for line in Path(__file__).with_name("objects.txt").read_text().splitlines():
        if line.startswith("#"):
            continue
        cat, *parts = line.split("|")
        trees.setdefault(cat, []).append(parts)
    for cat, tree in trees.items():
        assert len(tree) == 16
        intro = f"开局提示：目标属于「{cat}」。\n20 问猜物。裁判已选定一个目标。双方轮流提一个可用是或否回答的问题（ask），或直接猜一个名称（answer），共用最多 20 轮。中英文均可。"
        for i, leaf in enumerate(tree):
            assert len(leaf) == 7
            for bit in range(2):
                target = leaf[5 + bit]
                path = [
                    (leaf[j] + "？", "no" if (2 * i + bit) >> (4 - j) & 1 else "yes")
                    for j in range(5)
                ]
                for order in (range(5), [0, 2, 1, 3, 4], [0, 1, 3, 2, 4]):
                    events = []
                    for t, j in enumerate(order, 1):
                        question, response = path[j]
                        if t <= 3 and order != range(5):
                            # Do not give two different next actions to one history.
                            pass
                        else:
                            group = (
                                f"{cat}-{i // 2}"
                                if t >= 4
                                else cat + "-prefix-" + str(i // (2 ** (5 - t))) + "-" + str(t)
                            )
                            add(
                                "object",
                                group,
                                intro,
                                "ASK: " + question,
                                "ask-" + digest(str(events))[:12],
                                events=events,
                                turn=t,
                            )
                        team = "A" if t % 2 else "B"
                        events.extend(
                            [
                                dict(team=team, turn=t, action="ask", value=question),
                                dict(team=team, turn=t, action=response),
                            ]
                        )
                    add(
                        "object",
                        f"{cat}-{i // 2}",
                        intro,
                        "ANSWER: " + target,
                        "guess-" + digest(str(events))[:12],
                        events=events,
                        turn=6,
                    )
                    if order == range(5):
                        wrong = events[:-2] + [
                            dict(team="A", turn=5, action="answer", value=leaf[6 - bit]),
                            dict(team="A", turn=5, action="wrong"),
                        ]
                        add(
                            "object",
                            f"{cat}-{i // 2}",
                            intro,
                            "ANSWER: " + target,
                            "retry-" + str(bit),
                            events=wrong,
                            turn=6,
                        )


if __name__ == "__main__":
    text_data()
    objects()
    pictures(add, rng)
    math_tasks(add, rng)
    cast(add, rng, raw)
    assert len({r["id"] for r in rows}) == len(rows)
    rng.shuffle(rows)
    with open(out / "candidates.jsonl", "w") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)
    print(len(rows), "candidates")
