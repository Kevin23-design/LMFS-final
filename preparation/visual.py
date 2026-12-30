import os
import json
import math
from pathlib import Path
from PIL import Image, ImageFont, ImageDraw


def pictures(add, rng):
    font = ImageFont.truetype(os.getenv("FONT_EMOJI", "Apple Color Emoji.ttc"), 96)
    for line in Path(__file__).with_name("pictures.txt").read_text().splitlines():
        symbols, a = line.split()
        n = round(font.getlength(symbols) / 96)
        img = Image.new("RGB", (96 * n + 32, 144), "white")
        ImageDraw.Draw(img).text((16, 24), symbols, font=font, embedded_color=True)
        q = f"根据图片里的表情符号猜一个{'四字' if len(a) == 4 else ''}中文成语或俗语。只输出答案，不要解释。"
        for hint in ["", a[0]]:
            add("picture", a, q, a, "hint" if hint else "direct", img, hint)
    font = ImageFont.truetype(os.getenv("FONT_CJK", "STHeiti Medium.ttc"), 40)
    for a, rows in [
        ("颠三倒四", ["四三", "三四"]),
        ("七上八下", ["七七七", "     八八八"]),
        ("口是心非", ["口是", "心非"]),
        ("里应外合", ["合合合", "合应合", "合合合"]),
        ("外圆内方", ["○○○", "○□○", "○○○"]),
        ("多此一举", ["此此此", "此举此", "此此此"]),
        ("天各一方", ["天     天", "", "天     天"]),
        ("水天一色", ["天天天天", "水水水水"]),
        ("三长两短", ["━━━━", "━━━━", "━━━━", "━━", "━━"]),
        ("三五成群", ["五五五"]),
        ("无中生有", ["无无无", "无有无", "无无无"]),
        ("话里有话", ["话话话", "话话话", "话话话"]),
        ("苦中作乐", ["苦苦苦", "苦乐苦", "苦苦苦"]),
        ("表里如一", ["一一一", "一一一", "一一一"]),
        ("大惊小怪", ["惊    怪"]),
        ("半信半疑", ["信信疑疑"]),
        ("四大皆空", ["大     大", "", "大     大"]),
        ("五光十色", ["光光光光光", "色色色色色", "色色色色色"]),
        ("一分为二", ["一   一"]),
        ("三言两语", ["言言言", "语语"]),
        ("五颜六色", ["颜颜颜颜颜", "色色色色色色"]),
        ("四面八方", ["面面面面", "方方方方", "方方方方"]),
        ("七嘴八舌", ["嘴" * 7, "舌" * 8]),
        ("五花八门", ["花" * 5, "门" * 8]),
        ("三心二意", ["心心心", "意意"]),
        ("九牛一毛", ["牛牛牛", "牛牛牛", "牛牛牛", "毛"]),
        ("十全十美", ["全" * 10, "美" * 10]),
        ("千方百计", ["1000方", "100计"]),
        ("千山万水", ["1000山", "10000水"]),
        ("千言万语", ["1000言", "10000语"]),
        ("万紫千红", ["10000紫", "1000红"]),
        ("千军万马", ["1000军", "10000马"]),
        ("百依百顺", ["100依", "100顺"]),
        ("千变万化", ["1000变", "10000化"]),
        ("千家万户", ["1000家", "10000户"]),
        ("四通八达", ["通" * 4, "达" * 8]),
        ("三头六臂", ["头" * 3, "臂" * 6]),
        ("四分五裂", ["分" * 4, "裂" * 5]),
        ("五湖四海", ["湖" * 5, "海" * 4]),
        ("万众一心", ["10000众", "心"]),
        ("一目十行", ["目", "行" * 10]),
    ]:
        if a in {
            "大惊小怪",
            "三五成群",
            "口是心非",
            "话里有话",
            "多此一举",
            "颠三倒四",
            "一分为二",
            "半信半疑",
            "表里如一",
        }:
            continue
        img = Image.new("RGB", (480, 320), "#f9f6ef")
        draw = ImageDraw.Draw(img)
        for i, row in enumerate(rows):
            draw.text(
                (240, 160 + 54 * (i - (len(rows) - 1) / 2)),
                row,
                font=font,
                fill="#124766",
                anchor="mm",
            )
        add("picture", a, "根据图中文字的位置、数量或形状猜一个四字成语。", a, "layout", img)


def cast(add, rng, raw, extra=None):
    names = json.loads((raw / "names.json").read_text()) if extra is None else extra
    for key, name in names.items():
        path = raw / "faces" / f"{key}.img" if extra is None else raw / f"{key}.png"
        img = Image.open(path).convert("RGBA")
        if extra is not None:
            img = img.resize((256, 256), Image.Resampling.LANCZOS)
        base = Image.new("RGB", img.size, "#e9ddc6")
        base.paste(img, mask=img.getchannel("A"))
        w, h = base.size
        combos = set()
        for i, count in enumerate([2, 2, 2, 3, 3, 4] if extra is None else [2, 2, 3, 4]):
            for attempt in range(500):
                tiles = rng.sample(range(1, 10), count)
                if not set(tiles) & {2, 4, 5, 6} or tuple(sorted(tiles)) in combos:
                    continue
                if extra is not None:
                    alpha = img.getchannel("A")
                    pixels = sum(
                        sum(
                            alpha.crop(
                                (
                                    (n - 1) % 3 * 85,
                                    (n - 1) // 3 * 85,
                                    (n - 1) % 3 * 85 + 85,
                                    (n - 1) // 3 * 85 + 85,
                                )
                            ).histogram()[128:]
                        )
                        for n in tiles
                    )
                    if pixels < 2600:
                        continue
                break
            else:
                raise ValueError(f"No informative mask for {key}")
            combos.add(tuple(sorted(tiles)))
            masked = Image.new("RGB", base.size, "#142236")
            for t in tiles:
                r, c = divmod(t - 1, 3)
                box = (c * w // 3, r * h // 3, (c + 1) * w // 3, (r + 1) * h // 3)
                masked.paste(base.crop(box), box)
            pool = [v for v in names.values() if v != name]
            if extra is not None:
                pool = sorted(
                    {
                        v
                        for k, v in names.items()
                        if v != name and (i % 2 or k.split("-")[0] == key.split("-")[0])
                    }
                )
            opts = rng.sample(pool, 8) + [name]
            rng.shuffle(opts)
            q = (
                "九宫格猜角色。格子按从左到右、从上到下编号 1–9。选一个未揭开的格子，可求助随机再揭开一格。根据已显示的图片猜角色名。候选名单："
                + "、".join(opts)
                + "。只输出一个候选角色的完整姓名，不要解释。"
            )
            events = [dict(team="A", turn=1, action="pick", value=tiles[1])]
            hint = ""
            if count >= 3:
                hint = f"随机揭开 {tiles[2]} 号格"
                events.append(dict(team="A", turn=1, action="help", value=hint))
            if count == 4:
                events.extend(
                    [
                        dict(team="A", turn=1, action="timeout"),
                        dict(team="B", turn=2, action="pick", value=tiles[3]),
                    ]
                )
            add(
                "cast",
                key,
                q,
                name,
                str(i),
                masked,
                tiles=tiles,
                events=events,
                hint=hint,
                turn=2 if count == 4 else 1,
            )


def math_tasks(add, rng):
    font = ImageFont.truetype(os.getenv("FONT_LATIN", "Arial.ttf"), 23)

    def emit(group, q, y):
        q += "\n请按题意求解，只输出一个数值（十进制数字），不要单位、解释或选项字母。角度用度数。"
        opts = [y] + rng.sample([v for v in range(max(1, y - 9), y + 10) if v != y], 3)
        rng.shuffle(opts)
        hint = (
            "求助后改为四选一单选题。忽略原题的数字输出要求，只提交一个选项字母 A、B、C 或 D。\n"
            + "\n".join(f"{c}. {v}" for c, v in zip("ABCD", opts))
        )
        add("math", group, q, str(y), "numeric", img)
        add("math", group, q, "ABCD"[opts.index(y)], "choice", img, hint)

    def canvas():
        nonlocal img, d
        img = Image.new("RGB", (448, 320), "white")
        d = ImageDraw.Draw(img)

    def txt(x, y, t):
        d.text((x, y), str(t), fill="#102434", font=font, anchor="mm")

    img = d = None
    for a in range(5, 19):
        for b in range(3, a):
            canvas()
            l, t, r, s = 64, 160 - 145 * b // a, 384, 160 + 145 * b // a
            d.rectangle((l, t, r, s), outline="#215576", width=3)
            txt(224, s - 17, a)
            txt(l - 22, 160, b)
            if (a + b) % 2:
                emit(f"rect-{a}-{b}", "Find the area of the rectangle shown.", a * b)
            else:
                emit(f"rect-{a}-{b}", "Find the perimeter of the rectangle shown.", 2 * (a + b))
    for a in range(30, 85, 5):
        for b in range(30, 85, 5):
            if a + b > 140:
                continue
            canvas()
            u, v = math.tan(math.radians(a)), math.tan(math.radians(b))
            width = min(390, 235 * (1 / u + 1 / v))
            x = width * v / (u + v)
            left = 224 - width / 2
            apex = (left + x, 282 - x * u)
            d.polygon([(left, 282), (left + width, 282), apex], outline="#215576", width=3)
            txt(left + 41, 265, str(a) + "°")
            txt(left + width - 41, 265, str(b) + "°")
            txt(apex[0], apex[1] - 17, "x")
            emit(
                f"triangle-{a}-{b}",
                "In the triangle, find the interior angle x at the top vertex.",
                180 - a - b,
            )
    for angle in range(27, 154):
        canvas()
        t = math.radians(angle)
        d.line((20, 227, 428, 227), fill="black", width=3)
        d.line(
            (224, 227, 224 + 188 * math.cos(t), 227 - 188 * math.sin(t)), fill="#225577", width=3
        )
        for theta, label in [(t / 2, f"{angle}°"), ((math.pi + t) / 2, "x")]:
            txt(224 + 130 * math.cos(theta), 227 - 130 * math.sin(theta), label)
        emit(f"straight-{angle}", "Two adjacent angles form a straight angle. Find x.", 180 - angle)
    for i in range(100):
        canvas()
        values = rng.sample(range(1, 25), 4)
        for j, n in enumerate(values):
            x = 68 + 105 * j
            d.rectangle(
                (x - 30, 265 - n * 9, x + 30, 265),
                fill=["#5378ba", "#ee9f53", "#409979", "#ae6597"][j],
            )
            txt(x, 285, "ABCD"[j])
            txt(x, 247 - n * 9, n)
        p, q = rng.sample(range(4), 2)
        if i % 2:
            emit(
                "bar-" + str(i),
                f"Find the sum of the values of bars {'ABCD'[p]} and {'ABCD'[q]}.",
                values[p] + values[q],
            )
        else:
            emit(
                "bar-" + str(i),
                f"Find the absolute difference between bars {'ABCD'[p]} and {'ABCD'[q]}.",
                abs(values[p] - values[q]),
            )
    for i in range(80):
        canvas()
        digits = rng.sample("0123456789", rng.randint(3, 9))
        xs = digits + rng.choices(digits, k=24 - len(digits))
        rng.shuffle(xs)
        for j, n in enumerate(xs):
            txt(50 + 68 * (j % 6), 42 + 75 * (j // 6), n)
        emit("digits-" + str(i), "How many distinct digits are shown?", len(set(xs)))
