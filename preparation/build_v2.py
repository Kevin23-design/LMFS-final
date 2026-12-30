"""Expand the frozen v1 splits without changing their membership."""

import base64
import hashlib
import io
import json
import random
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from rapidfuzz import fuzz, process
from . import build as b
from .visual import cast

raw = Path("data/raw/v2")
old = Path("data/lmfs-v1")
out = b.out = Path("data/lmfs-v2")
(out / "images").mkdir(parents=True, exist_ok=True)
rng = random.Random(20261221)
rows = []
excluded = Counter()


def normal(text):
    return re.sub(r"\W", "", unicodedata.normalize("NFKC", text).lower())


def add(source, key, *args, **kwargs):
    prev = len(b.rows)
    b.add(*args, **kwargs)
    if len(b.rows) > prev:
        b.rows[-1].update(source=source, source_id=str(key))


def extend_cast():
    items = json.loads((raw / "characters.json").read_text())
    seen = set()
    names = {}
    for k, (name, url) in items.items():
        path = raw / (k + ".png")
        with Image.open(path) as img:
            assert img.width == img.height and img.width >= 200
            h = hashlib.sha256(img.convert("RGBA").tobytes()).hexdigest()
            if h in seen or name in names.values():
                excluded["same_character_or_image"] += 1
                continue
            seen.add(h)
            names[k] = name
    families = {
        "三月七": "三月七",
        "长夜月": "三月七",
        "忘归人": "停云",
        "大黑塔": "黑塔",
        "火花": "花火",
        "银狼LV.999": "银狼",
        "千冶·刃": "刃",
    }

    def append(kind, k, q, name, *args, **kw):
        family = families.get(name, name.split("·")[0])
        source = "StarRailRes" if k.startswith("rail") else "PokeAPI"
        add(source, k, kind, source + "-" + family, q, name, k + "-" + args[0], *args[1:], **kw)

    cast(append, rng, raw, names)


def extend_riddles():
    questions = [
        normal(r["messages"][0]["content"][0]["text"].split("：", 1)[-1].split(" 只写")[0])
        for r in rows
        if r["kind"] == "riddle"
    ]
    answers = {normal(r["messages"][1]["content"]) for r in rows if r["kind"] == "riddle"}
    bank = list(enumerate(pq.read_table(raw / "brain.parquet").to_pylist()))
    rng.shuffle(bank)
    n = 0
    for idx, r in bank:
        q, a = r["input"].strip(), r["output"].strip().strip("。．.！! ")
        key, ans = normal(q), normal(a)
        if re.search("筷|圆周率|3[.]14|[πΠ∏]|瀑布|什么布|三大比四|3大比4", q + a):
            excluded["dev_riddle_or_related"] += 1
            continue
        if (
            not 7 <= len(key) <= 65
            or not 1 <= len(ans) <= 13
            or not re.search("[一-龥]", a)
            or len(a) > 17
            or ans in key
            or not re.search(
                "什么|怎么|怎样|哪个|哪种|哪一|为何|如何|为什么|谁|哪里|多少|几[个只天次]|哪儿|[?？]",
                q,
            )
            or re.search(
                r"[<>【】\n]|答案|打一|猜一|黄色笑话|床上|裸体|自杀|白痴|性交|强奸|妓女|色情|奶子|内裤|胸罩|乳房|屁股|阴茎|小便|大便|死刑|屎|放屁|嫖|裸奔|避孕|性器|精子|处女|智障|傻逼|种族|黑人|白人|日本人|女人最|男人最|情色|毒品",
                q + a,
            )
        ):
            excluded["riddle_format_or_content"] += 1
            continue
        if ans in answers or process.extractOne(key, questions, scorer=fuzz.ratio, score_cutoff=78):
            excluded["riddle_near_duplicate_or_same_answer"] += 1
            continue
        answers.add(ans)
        questions.append(key)
        add(
            "ChineseDatasets",
            idx,
            "riddle",
            a,
            "脑筋急转弯：" + q + " 只写一个简短的谜底，不解释。",
            a,
        )
        n += 1
        if n >= 900:
            break


def fingerprint(im):
    im = im.convert("L").resize((17, 16), Image.Resampling.LANCZOS)
    return sum(
        (im.getpixel((x, y)) > im.getpixel((x + 1, y))) << (y * 16 + x)
        for y in range(16)
        for x in range(16)
    )


def geometry():
    dev = [r for r in b.dev if r["kind"] == "math"]
    refs = [
        fingerprint(Image.open(io.BytesIO(base64.b64decode(r["image"].split(",")[1])))) for r in dev
    ]
    prompts = [normal(r["prompt"].splitlines()[0]) for r in dev]
    seen = list(refs)
    bank = pq.read_table(raw / "geo.parquet").to_pylist()
    for idx, item in enumerate(bank):
        q = item["problem"].replace("<image>", "").strip()
        a = item["answer"].strip()
        if (
            not re.fullmatch("[1-9][0-9]{0,3}", a)
            or len(item["images"]) != 1
            or not q
            or "VS = 9 and UT = 12" in q
            or re.search("choices|following|options|not shown|not pictured", q, re.I)
        ):
            excluded["geo_unsuitable"] += 1
            continue
        im = Image.open(io.BytesIO(item["images"][0]["bytes"])).convert("RGBA")
        background = Image.new("RGB", im.size, "white")
        background.paste(im, mask=im.getchannel("A"))
        im = background
        h = fingerprint(im)
        if any((h ^ ref).bit_count() < 14 for ref in seen) or process.extractOne(
            normal(q), prompts, scorer=fuzz.ratio, score_cutoff=78
        ):
            excluded["geo_repeat_or_dev"] += 1
            continue
        if (
            max(im.size) > 5 * min(im.size)
            or min(im.size) < 65
            or im.convert("L").getextrema()[0] > 180
        ):
            excluded["geo_image_quality"] += 1
            continue
        seen.append(h)
        im.thumbnail((576, 576), Image.Resampling.LANCZOS)
        im = ImageOps.pad(im, (max(120, im.width), max(120, im.height)), color="white")
        q += "\n请按题意求解，只输出一个数值（十进制数字），不要单位、解释或选项字母。角度用度数。"
        group = "geometry3k-" + str(idx)
        add("Geometry3K", idx, "math", group, q, a, "numeric", im)
        if idx % 3 == 0:
            y = int(a)
            opts = rng.sample([n for n in range(max(1, y - 10), y + 11) if n != y], 3) + [y]
            rng.shuffle(opts)
            hint = (
                "求助后改为四选一单选题。忽略原题的数字输出要求，只提交一个选项字母 A、B、C 或 D。\n"
                + "\n".join(f"{c}. {v}" for c, v in zip("ABCD", opts))
            )
            add("Geometry3K", idx, "math", group, q, "ABCD"[opts.index(y)], "choice", im, hint)


if __name__ == "__main__":
    for split in ["train", "valid"]:
        for line in (old / (split + ".jsonl")).open():
            r = json.loads(line)
            rows.append(r)
            content = r["messages"][0]["content"]
            if len(content) == 2:
                p = content[1]["image"]
                if not (out / p).exists():
                    shutil.copyfile(old / p, out / p)
    extend_cast()
    extend_riddles()
    geometry()
    rows.extend(b.rows)
    assert len({r["id"] for r in rows}) == len(rows)
    rng.shuffle(rows)
    with (out / "candidates.jsonl").open("w") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)
    report = dict(
        excluded=excluded,
        added=Counter(r["source"] for r in b.rows),
        raw_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(raw.iterdir())
            if p.suffix in (".parquet", ".csv", ".png")
            or p.name in ("characters.json", "rail.json")
        },
    )
    (out / "provenance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(len(rows), report["added"], excluded)
