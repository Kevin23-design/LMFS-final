"""Chart supervision with independent numerical references and strictly split figures."""

import random
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageFont

import json
import hashlib
import os
from agent.charts import _m_calculator18, _m_form49

calculate = _m_calculator18.calculate
query49 = _m_form49.query49
ROOT = Path("data/chart")
NAMES = (
    "ABCDEFGH",
    "JKLMNPQR",
    "Jan Feb Mar Apr May Jun Jul Aug",
    "May Jun Jul Aug Sep Oct Nov Dec",
    "Mon Tue Wed Thu Fri Sat Sun",
    "P1 P2 P3 P4 P5 P6 P7 P8",
    "2015 2016 2017 2018 2019 2020 2021 2022",
)
PAIRS = (
    "Buy Sell",
    "North South",
    "Red Blue",
    "Arrive Leave",
    "Input Output",
    "East West",
    "Boys Girls",
    "Plan Actual",
)


def draw(labels, names, rows, style, rng, trial):
    n = len(labels)
    font = ImageFont.truetype(
        os.getenv("FONT_LATIN", "Arial.ttf"),
        rng.choice([15, 17, 18]) if not trial else 16,
    )
    ink = rng.choice(["#161820", "#122a3c", "#29211c"])
    colors = rng.sample(["#316abb", "#b83545", "#8861d0", "#e78f17", "#15867c", "#449039"], 2)
    width = max(380, n * (65 if len(rows) == 1 else 80) + 36)
    height = rng.choice([278, 304, 328])
    if style == "table":
        width, height = 405, n * 37 + 65
    if style == "side":
        width, height = 486, 50 + n * 58
    im = Image.new("RGB", (width, height), rng.choice(["white", "#f7faf6", "#fffafa"]))
    d = ImageDraw.Draw(im)

    def label(x, y, t, c=ink):
        d.text((int(x), int(y)), str(t), font=font, fill=c, anchor="mm")

    if style == "table":
        for j, col in enumerate(
            (["Item", *labels], *[[k, *v] for k, v in zip(names, rows, strict=True)])
        ):
            w = width // (len(rows) + 1)
            for i, t in enumerate(col):
                d.rectangle(
                    (j * w, 8 + 37 * i, (j + 1) * w, 8 + 37 * (i + 1)),
                    outline="#9da3b3",
                    fill="#dce5f1" if i == 0 else None,
                )
                label(w * (j + 0.5), 27 + 37 * i, t)
        return im
    for k, name in enumerate(names):
        x = int(width * (k + 0.5) / len(rows))
        d.rectangle((x - 61, 9, x - 43, 25), fill=colors[k])
        label(x + 4, 17, name)
    if style == "side":
        for i, t in enumerate(labels):
            y = 49 + i * 58
            label(38, y + 12, t)
            for j, row in enumerate(rows):
                x = 76 + int(row[i] * 345 / max(max(r) for r in rows))
                top = y + 23 * j
                d.rectangle((75, top, x, top + 19), fill=colors[j])
                label(x + 16, top + 10, row[i])
        return im
    base = height - 31
    d.line((14, base, width - 7, base), fill=ink, width=2)
    scale = (height - 99) / max(max(v) for v in rows)
    step = (width - 22) / n
    if rng.randrange(2):
        for v in range(0, max(max(t) for t in rows), 10):
            y = int(base - v * scale)
            d.line((16, y, width - 9, y), fill="#ccd4dd")
    for k, values in enumerate(rows):
        color = colors[k]
        prev = None
        for i, v in enumerate(values):
            mid = int((i + 0.5) * step) + 13
            dx = (2 * k - 1) * 15 if len(rows) > 1 else 0
            x = mid + dx
            y = int(base - v * scale)
            if style == "dot":
                if prev:
                    d.line((*prev, x, y), fill=color, width=3)
                d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
                prev = x, y
            else:
                dx = 12 if len(rows) > 1 else int(step * 0.29)
                d.rectangle((x - dx, y, x + dx, base), fill=color)
            label(x, y - 12, v)
            if k == 0:
                label(mid, base + 16, labels[i])
    return im


def csv(a):
    return ",".join(map(str, a))


def sample(rng, i, split):
    out = split == "unseen"
    style = rng.choice(["side", "table"] if out else ["bar", "bar", "dot", "bar", "table"])
    source = rng.choice(
        NAMES if not out else ["Rome Bern Lima Pune York Osla", "W1 W2 W3 W4 W5 W6 W7 W8"]
    )
    labels = source.split() if " " in source else list(source)
    n = rng.randint(4, min(8, len(labels)))
    labels = labels[:n]
    double = (i % 24) >= 12
    if style == "dot" and double:
        style = "bar"
    names = rng.choice(PAIRS if not out else ["Paid Due", "Fall Spring"]).split()[: 1 + double]
    rows = [rng.sample(range(1, 40), n) for k in names]
    A = rows[0]
    a = names[0]
    j, k = rng.sample(range(n), 2)
    u, v = labels[j], labels[k]
    x, y = A[j], A[k]
    threshold = rng.randrange(7, 32)
    val = csv(A)
    omit = csv(t for h, t in enumerate(A) if h not in (j, k))

    def count(tests):
        return "sum(" + ",".join(tests) + ")"

    if not double:
        choices = [
            (
                f"{u}与{v}的总和是多少？",
                f"Add the figures at {v} and {u}.",
                f"{x}+{y}",
                x + y,
            ),
            (
                f"{u}和{v}相差多少？",
                f"Find the absolute difference between {u} and {v}.",
                f"abs({x}-{y})",
                abs(x - y),
            ),
            (
                "去掉最大值，剩余数据的和是多少？",
                "Total all entries except the largest.",
                f"sum({val})-max({val})",
                sum(A) - max(A),
            ),
            (
                f"不算{u}，求其他所有数的总和。",
                f"Find the total excluding {u}.",
                f"sum({val})-{x}",
                sum(A) - x,
            ),
            (
                f"排除{u}和{v}，求剩余值的总和。",
                f"Sum every value other than {u} and {v}.",
                f"sum({omit})",
                sum(A) - x - y,
            ),
            (
                f"多少项超过{threshold}？",
                f"How many values exceed {threshold}?",
                count(f"{t}>{threshold}" for t in A),
                sum(t > threshold for t in A),
            ),
            (
                f"有多少项不超过{threshold}？",
                f"How many entries are at most {threshold}?",
                count(f"{t}<={threshold}" for t in A),
                sum(t <= threshold for t in A),
            ),
            (
                "全体数据的中位数是多少？",
                "Find the median of the values.",
                f"median({val})",
                median(A),
            ),
            (
                "最高与最低的差为多少？",
                "What is the range, largest minus smallest?",
                f"max({val})-min({val})",
                max(A) - min(A),
            ),
            (
                "排在前两名的数的平均数是多少？",
                "Find the average of the two highest numbers.",
                f"avg({csv(sorted(A)[-2:])})",
                sum(sorted(A)[-2:]) / 2,
            ),
            (
                "最小值与第二小相差多少？",
                "What is the gap between the two smallest values?",
                f"{sorted(A)[1]}-{min(A)}",
                sorted(A)[1] - min(A),
            ),
            (
                "把各项加起来一共多少？",
                "What is the sum of all entries?",
                f"sum({val})",
                sum(A),
            ),
        ]
    else:
        B = rows[1]
        b = names[1]
        right = csv(B)
        p, q = B[j], B[k]
        gap = rng.randrange(1, 10)
        differences = [r - s for r, s in zip(A, B, strict=True)]
        pairs = csv(f"{r}-{s}" for r, s in zip(A, B, strict=True))
        choices = [
            (
                f"全部{a}的总数减去全部{b}的总数为多少？",
                f"What is the combined {a} minus combined {b}?",
                f"sum({val})-sum({right})",
                sum(A) - sum(B),
            ),
            (
                f"有多少项{a}多于{b}？",
                f"How many groups have more {a} than {b}?",
                count(f"{r}>{s}" for r, s in zip(A, B, strict=True)),
                sum(d > 0 for d in differences),
            ),
            (
                f"多少组中{a}比{b}严格多出超过{gap}？",
                f"For how many groups does {a} exceed {b} by more than {gap}?",
                count(f"{r}-{s}>{gap}" for r, s in zip(A, B, strict=True)),
                sum(d > gap for d in differences),
            ),
            (
                f"求{a}和{b}的中位数之间的绝对差值。",
                f"How far apart are the medians of {a} and {b}?",
                f"abs(median({val})-median({right}))",
                abs(median(A) - median(B)),
            ),
            (
                f"将{u}和{v}合在一起，求{a}总量减去{b}总量。",
                f"For {u} and {v} combined subtract {b} from {a}.",
                f"{x}+{y}-{p}-{q}",
                x + y - p - q,
            ),
            (
                f"求{u}的{b}与{v}的{a}之和。",
                f"Add {b} for {u} to {a} for {v}.",
                f"{p}+{y}",
                p + y,
            ),
            (
                f"求{u}的{a}与{b}的绝对差。",
                f"How different are {a} and {b} at {u} in absolute terms?",
                f"abs({x}-{p})",
                abs(x - p),
            ),
            (
                f"{b}中的最大值比最小值多多少？",
                f"Compute the range of {b}.",
                f"max({right})-min({right})",
                max(B) - min(B),
            ),
            (
                f"各组{a}减去{b}，求其中最大值。",
                f"What is the largest signed difference {a} minus {b}?",
                f"max({pairs})",
                max(differences),
            ),
            (
                f"把{b}的各项加在一起。",
                f"What is the total {b}?",
                f"sum({right})",
                sum(B),
            ),
            (
                f"求{a}的中位数。",
                f"What is the median for {a}?",
                f"median({val})",
                median(A),
            ),
            (
                f"求{u}和{v}的{b}平均值。",
                f"Find the mean of {b} at {u} and {v}.",
                f"avg({p},{q})",
                (p + q) / 2,
            ),
        ]
    chinese, english, expr, answer = choices[i % 12]
    question = rng.choice((chinese, english))
    reading = ";".join(name + "=" + csv(series) for name, series in zip(names, rows, strict=True))
    value = calculate(expr)
    assert value and float(value) == answer, (expr, answer)
    image = draw(labels, names, rows, style, rng, out)
    return question, reading, expr, value, image, style


def prepare():
    (ROOT / "images").mkdir(parents=True, exist_ok=False)
    seen = set()
    for seed, (split, n) in enumerate(
        [("train", 2400), ("valid", 240), ("pilot", 120), ("unseen", 192)], 490333
    ):
        rng = random.Random(seed)
        with (ROOT / f"{split}.jsonl").open("x") as f:
            for i in range(n):
                q, _, expr, value, im, style = sample(rng, i, split)
                key = f"{split}-{i:05}"
                image = f"images/{key}.png"
                im.save(ROOT / image)
                digest = hashlib.sha256((ROOT / image).read_bytes()).digest()
                assert digest not in seen
                seen.add(digest)
                content = [
                    dict(type="text", text=query49(q, False)),
                    dict(type="image", image=image),
                ]
                messages = [
                    dict(role="user", content=content),
                    dict(role="assistant", content="算式：" + expr),
                ]
                print(
                    json.dumps(
                        dict(
                            id=key,
                            group=key,
                            kind="math",
                            split=split,
                            messages=messages,
                            reference=value,
                            style=style,
                        ),
                        ensure_ascii=False,
                    ),
                    file=f,
                )
        print(split, n)


if __name__ == "__main__":
    prepare()
