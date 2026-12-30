"""Grid transformation vocabulary and search."""

from types import SimpleNamespace as _Namespace
from .candidates import _m_grid14
from .grids import _m_lattice25
from . import core as _m_student_agent


def _init_notation58():
    """Compact row notation. The input is always the public problem in the current callback."""

    import re

    grid = _m_student_agent.grid

    def rows58(g):
        return "\n".join("".join(str(x) for x in row) for row in g)

    def parse58(text):
        if not isinstance(text, str) or len(text) > 1100:
            return []
        text = text.strip()
        if not re.fullmatch("[0-9]{1,30}(?:\\n[0-9]{1,30}){0,29}", text):
            return []
        result = [[int(x) for x in row] for row in text.splitlines()]
        return result if grid(result) else []

    def dataset58(pairs, q):
        return (
            "".join("I\n" + rows58(a) + "\nO\n" + rows58(b) + "\n" for a, b in pairs)
            + "I\n"
            + rows58(q)
            + "\nO\n"
        )

    def prompt58(pairs, q):
        return (
            "ARC grid. Apply the same I to O rule to the last input. Output digit rows only.\n"
            + dataset58(pairs, q)
        )

    def transform58(g, code, palette):
        m = [[palette[x] for x in r] for r in g]
        if code & 1:
            m = m[::-1]
        if code & 2:
            m = [r[::-1] for r in m]
        if code & 4:
            m = [list(r) for r in zip(*m, strict=True)]
        return m

    def untransform58(g, code, palette):
        if code & 4:
            g = [list(r) for r in zip(*g, strict=True)]
        return transform58(g, code & 3, [palette.index(x) for x in range(10)])

    return _Namespace(dataset58=dataset58)


_m_notation58 = _init_notation58()
del _init_notation58


def _init_verbs59():
    """Bounded ARC instructions operating on the current grid only. No executable model code."""

    from collections import Counter

    bounds = _m_lattice25.bounds
    collapse = _m_lattice25.collapse
    crop = _m_lattice25.crop
    pieces = _m_lattice25.pieces
    transpose = _m_lattice25.transpose
    dataset58 = _m_notation58.dataset58
    grid = _m_student_agent.grid

    TURN59 = ("left", "right", "half", "flipx", "flipy", "transpose", "anti")
    GROW59 = (
        "repeatx",
        "repeaty",
        "mirrorx",
        "mirrory",
        "foldx",
        "foldy",
        "zoom2",
        "tile2",
        "zoom3",
        "tile3",
        "quad",
        "wheel",
        "product",
        "negative",
        "blockdiag",
        "stair",
    )
    CROP59 = (
        "trim",
        "box",
        "rarebox",
        "mainbox",
        "inside",
        "largest",
        "smallest",
        "complex",
        "widest",
        "tallest",
        "odd",
        "strip",
        "dedup",
        "unframe",
        "nw",
        "ne",
        "sw",
        "se",
        "north",
        "west",
        "south",
        "east",
        "middle",
    )
    FILTER59 = (
        "keepbig",
        "keepsmall",
        "single",
        "nonsingle",
        "keepmain",
        "keeprare",
        "notmain",
        "notrare",
        "border",
        "interior",
        "removeframe",
        "unique",
        "common",
        "square",
        "hollow",
        "solid",
        "rect",
        "plus",
        "diags",
        "outline",
        "enclose",
        "gapx",
        "gapy",
        "gap",
        "center",
        "corners",
        "rim",
        "diagdown",
        "diagup",
        "restorex",
        "restorey",
        "restorexy",
        "restorehalf",
        "spreadx",
        "spready",
        "spread",
        "cross",
        "normalize",
    )
    MOVE59 = (
        "down",
        "up",
        "packleft",
        "packright",
        "top",
        "bottom",
        "front",
        "back",
        "shiftx",
        "shifty",
        "rollx",
        "rolly",
        "sortx",
        "sorty",
        "snake",
        "cascade",
        "fall",
        "slide",
    )
    CODE59 = (
        "major",
        "rare",
        "colors",
        "amount",
        "objects",
        "count",
        "lengths",
        "freq",
        "first",
        "last",
        "tally",
        "chart",
        "rows",
        "columns",
        "solidrows",
        "solidcols",
    )
    PANEL59 = (
        "most",
        "least",
        "rich",
        "plain",
        "distinct",
        "repeated",
        "overlay",
        "underlay",
        "xor",
        "both",
        "nor",
    )
    COLOR59 = tuple("ink" + str(c) for c in range(1, 10))
    TOKENS59 = frozenset(
        (*TURN59, *GROW59, *CROP59, *FILTER59, *MOVE59, *CODE59, *PANEL59, *COLOR59)
    )

    def request59(pairs, q):
        return (
            "ARC program. Infer the shortest sequence of grid operations that explains every I/O pair. Return only the operations in execution order.\n"
            + dataset58(pairs, q)
        )

    def parse59(text):
        if not isinstance(text, str) or len(text) > 64:
            return ()
        code = tuple(text.strip().split())
        return code if 1 <= len(code) <= 3 and all(t in TOKENS59 for t in code) else ()

    def palette59(m):
        raw = Counter(c for row in m for c in row if c)
        return raw.most_common()

    def blank59(m):
        return [[0] * len(row) for row in m]

    def tint59(m, cells):
        out = blank59(m)
        for i, j in cells:
            out[i][j] = m[i][j]
        return out

    def frame59(m, s, paint, corners_only=False, rim=False):
        if not s:
            return
        top, bottom, left, right = bounds(s)
        for i in range(top, bottom + 1):
            for j in range(left, right + 1):
                a = i in (top, bottom)
                b = j in (left, right)
                if (not corners_only or a and b) and (not rim or a or b):
                    m[i][j] = paint

    def group59(m, op):
        h, w = len(m), len(m[0])
        blocks = pieces(m, 0, mono=op not in ("complex", "odd", "unique", "common"))
        if not blocks:
            return None
        if op in (
            "largest",
            "smallest",
            "widest",
            "tallest",
            "complex",
            "keepbig",
            "keepsmall",
        ):

            def size(s):
                t, b, l, r = bounds(s)
                if op == "widest":
                    return r - l
                if op == "tallest":
                    return b - t
                if op == "complex":
                    return len({m[i][j] for i, j in s})
                return len(s)

            sizes = [size(s) for s in blocks]
            extreme = (min if op in ("smallest", "keepsmall") else max)(sizes)
            chosen = [s for s, sz in zip(blocks, sizes, strict=True) if sz == extreme]
            if op in ("keepbig", "keepsmall"):
                return tint59(m, [p for s in chosen for p in s])
            if len(chosen) != 1:
                return None
            s = chosen[0]
            return crop(m if op == "complex" else tint59(m, s), s)
        if op in ("odd", "unique", "common"):
            shapes = []
            for s in blocks:
                t, _, l, _ = bounds(s)
                shapes.append(tuple(sorted((i - t, j - l) for i, j in s)))
            counts = Counter(shapes)
            chosen = [
                s
                for s, sh in zip(blocks, shapes, strict=True)
                if (counts[sh] == 1) == (op != "common")
            ]
            if op == "odd":
                return crop(m, chosen[0]) if len(chosen) == 1 else None
            return tint59(m, [p for s in chosen for p in s])
        if op in ("border", "interior"):
            return tint59(
                m,
                [
                    p
                    for s in blocks
                    if any(i in (0, h - 1) or j in (0, w - 1) for i, j in s) == (op == "border")
                    for p in s
                ],
            )
        if op in ("single", "nonsingle"):
            return tint59(m, [p for s in blocks if (len(s) == 1) == (op == "single") for p in s])
        out = (
            blank59(m)
            if op in ("outline", "hollow", "center", "corners")
            else [row[:] for row in m]
        )
        for s in blocks:
            ink = m[s[0][0]][s[0][1]]
            t, b, l, r = bounds(s)
            if op == "square" and (b - t != r - l or len(s) != (b - t + 1) * (r - l + 1)):
                for i, j in s:
                    out[i][j] = 0
            if op == "outline":
                cells = set(s)
                for i, j in s:
                    if any(
                        p not in cells for p in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                    ):
                        out[i][j] = ink
            if op == "center":
                if (t + b) % 2 or (l + r) % 2:
                    return None
                out[(t + b) // 2][(l + r) // 2] = ink
            if op in ("rect", "hollow", "corners"):
                frame59(out, s, ink, op == "corners", op == "hollow")
            if op == "solid":
                for i in range(t, b + 1):
                    for j in range(l, r + 1):
                        out[i][j] = ink
        return out

    def distribute59(m, op):
        h, w = len(m), len(m[0])
        if op in ("fall", "slide"):
            # Move each connected piece as a unit, always advancing toward the boundary.
            g = m if op == "fall" else transpose(m)
            out = blank59(g)
            for s in sorted(
                pieces(g, 0, mono=True), key=lambda s: max(i for i, j in s), reverse=True
            ):
                d = 0
                while all(i + d + 1 < len(g) and not out[i + d + 1][j] for i, j in s):
                    d += 1
                for i, j in s:
                    out[i + d][j] = g[i][j]
            return out if op == "fall" else transpose(out)
        if op in ("top", "bottom", "front", "back"):
            points = [(i, j) for i, row in enumerate(m) for j, c in enumerate(row) if c]
            if not points:
                return None
            t, b, l, r = bounds(points)
            dy, dx = {
                "top": (-t, 0),
                "bottom": (h - b - 1, 0),
                "front": (0, -l),
                "back": (0, w - r - 1),
            }[op]
            out = blank59(m)
            for i, j in points:
                out[i + dy][j + dx] = m[i][j]
            return out
        vertical = op in ("down", "up", "sorty", "shifty", "rolly")
        rows = transpose(m) if vertical else m
        result = []
        for i, row in enumerate(rows):
            active = [x for x in row if x]
            space = [0] * (len(row) - len(active))
            if op in ("up", "packleft"):
                new = active + space
            elif op in ("down", "packright"):
                new = space + active
            elif op in ("shiftx", "shifty"):
                new = [0] + row[:-1]
            elif op in ("rollx", "rolly"):
                new = row[-1:] + row[:-1]
            elif op == "snake":
                new = row[::-1] if i % 2 else row[:]
            elif op == "cascade":
                n = i % len(row)
                new = row[-n:] + row[:-n]
            else:
                new = sorted(row)
            result.append(new)
        return transpose(result) if vertical else result

    def tile59(m, op):
        h, w = len(m), len(m[0])
        if op in ("product", "negative", "blockdiag", "stair"):
            if h * h > 30 or w * w > 30:
                return None

            def cell(i, j, row):
                if op == "blockdiag":
                    return row if i == j else [0] * w
                if op == "stair":
                    return row if i + j == w - 1 else [0] * w
                if op == "negative":
                    return [m[i][j] if not v else 0 for v in row]
                return row if m[i][j] else [0] * w

            return [[z for j in range(w) for z in cell(i, j, row)] for i in range(h) for row in m]
        if op in ("tile2", "zoom2", "zoom3", "tile3"):
            n = int(op[-1])
            if max(h, w) * n > 30:
                return None
            return (
                [row * n for _ in range(n) for row in m]
                if op.startswith("tile")
                else [[v for v in row for _ in range(n)] for row in m for _ in range(n)]
            )
        if op == "wheel":
            if h != w or h > 15:
                return None
            r = transpose(m[::-1])
            upper = [x + y for x, y in zip(m, r, strict=True)]
            return upper + [x[::-1] for x in upper[::-1]]
        if op == "quad":
            return tile59(tile59(m, "mirrorx"), "mirrory") if max(h, w) <= 15 else None
        if op.endswith("x"):
            if w > 15:
                return None
            return [
                r + r if op == "repeatx" else r + r[::-1] if op == "mirrorx" else r[::-1] + r
                for r in m
            ]
        if h > 15:
            return None
        return [
            r[:]
            for r in (m + m if op == "repeaty" else m + m[::-1] if op == "mirrory" else m[::-1] + m)
        ]

    def clip59(m, op):
        h, w = len(m), len(m[0])
        if op in (
            "trim",
            "strip",
            "dedup",
            "unframe",
            "inside",
            "box",
            "rarebox",
            "mainbox",
        ):
            if op == "strip":
                return collapse(m, "blank")
            if op == "dedup":
                return collapse(m, "runs")
            if op == "unframe":
                return [r[1:-1] for r in m[1:-1]] if min(h, w) >= 3 else None
            if op == "box":
                freq = Counter(v for r in m for v in r)
                bg = freq.most_common(1)[0][0]
                return crop(
                    m, [(i, j) for i, r in enumerate(m) for j, v in enumerate(r) if v != bg]
                )
            if op == "trim":
                return crop(m, [(i, j) for i, r in enumerate(m) for j, v in enumerate(r) if v])
            order = palette59(m)
            if not order:
                return None
            ink = order[-1 if op == "rarebox" else 0][0]
            return crop(
                m,
                [(i, j) for i, r in enumerate(m) for j, v in enumerate(r) if v == ink],
                op == "inside",
            )
        if op in ("nw", "ne", "sw", "se"):
            if min(h, w) < 2:
                return None
            cut = m[: h // 2] if op[0] == "n" else m[-(h // 2) :]
            return [row[: w // 2] if op[1] == "w" else row[-(w // 2) :] for row in cut]
        if op == "middle":
            return [[m[h // 2][w // 2]]] if h % 2 and w % 2 else None
        if op == "north":
            return [r[:] for r in m[: h // 2]] if h >= 2 else None
        if op == "south":
            return [r[:] for r in m[-(h // 2) :]] if h >= 2 else None
        if op == "west":
            return [r[: w // 2] for r in m] if w >= 2 else None
        if op == "east":
            return [r[-(w // 2) :] for r in m] if w >= 2 else None
        return group59(m, op)

    def mask59(m, op):
        h, w = len(m), len(m[0])
        if op in ("keepmain", "keeprare", "notmain", "notrare", "normalize"):
            order = palette59(m)
            if not order:
                return None
            if op == "normalize":
                col = {c: i + 1 for i, (c, n) in enumerate(order)}
                return [[col.get(v, 0) for v in row] for row in m]
            ink = order[-1 if op.endswith("rare") else 0][0]
            return [[v if (v == ink) == op.startswith("keep") else 0 for v in row] for row in m]
        if op in ("restorex", "restorey", "restorexy", "restorehalf"):
            a = [row[:] for row in m]
            for i, row in enumerate(m):
                for j, v in enumerate(row):
                    if not v:
                        continue
                    for r, c in (
                        ((i, w - 1 - j),)
                        if op == "restorex"
                        else ((h - 1 - i, j),)
                        if op == "restorey"
                        else ((h - 1 - i, w - 1 - j),)
                        if op == "restorehalf"
                        else ((h - 1 - i, j), (i, w - 1 - j), (h - 1 - i, w - 1 - j))
                    ):
                        if a[r][c] not in (0, v):
                            return None
                        a[r][c] = v
            return a
        if op == "removeframe":
            keep = [i for i in range(h) if len(set(m[i])) > 1]
            take = [j for j in range(w) if len({row[j] for row in m}) > 1]
            return [[m[i][j] for j in take] for i in keep] if keep and take else None
        if op in ("spreadx", "spready", "spread", "cross", "gapx", "gapy", "gap"):

            def run(rows):
                out = [r[:] for r in rows]
                for i, row in enumerate(rows):
                    for v in dict.fromkeys(row):
                        if not v:
                            continue
                        lo, hi = (
                            (row.index(v), len(row) - row[::-1].index(v))
                            if op.startswith("gap")
                            else (0, len(row))
                        )
                        for j in range(lo, hi):
                            out[i][j] = out[i][j] or v
                return out

            x = run(m)
            if op.endswith("x"):
                return x
            y = transpose(run(transpose(m)))
            if op.endswith("y"):
                return y
            if op == "cross":
                return [
                    [a if a and b else 0 for a, b in zip(u, v, strict=True)]
                    for u, v in zip(x, y, strict=True)
                ]
            return [[a or b for a, b in zip(u, v, strict=True)] for u, v in zip(x, y, strict=True)]
        if op in ("plus", "diags", "rim", "diagdown", "diagup"):
            dirs = {
                "plus": ((-1, 0), (1, 0), (0, 1), (0, -1)),
                "diags": ((-1, -1), (-1, 1), (1, 1), (1, -1)),
                "rim": tuple((a, b) for a in range(-1, 2) for b in range(-1, 2) if a or b),
                "diagdown": ((1, 1), (-1, -1)),
                "diagup": ((1, -1), (-1, 1)),
            }[op]
            out = [r[:] for r in m]
            for i, row in enumerate(m):
                for j, v in enumerate(row):
                    if not v:
                        continue
                    for di, dj in dirs:
                        y, x = i + di, j + dj
                        while 0 <= y < h and 0 <= x < w:
                            out[y][x] = out[y][x] or v
                            if op not in ("diagup", "diagdown"):
                                break
                            y += di
                            x += dj
            return out
        if op == "enclose":
            inv = [[int(not x) for x in row] for row in m]
            out = [r[:] for r in m]
            for s in pieces(inv, 0):
                if any(i in (0, h - 1) or j in (0, w - 1) for i, j in s):
                    continue
                border = {
                    m[i + di][j + dj] for i, j in s for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
                } - {0}
                if len(border) != 1:
                    return None
                ink = next(iter(border))
                for i, j in s:
                    out[i][j] = ink
            return out
        return group59(m, op)

    def statistic59(m, op):
        order = palette59(m)
        if not order:
            return None
        ink, n = order[0]
        if op == "major":
            return [[ink]]
        if op == "rare":
            return [[order[-1][0]]]
        if op == "colors":
            return [[c for c, _ in order]]
        if op == "freq":
            return [[x for _, x in order]] if n <= 9 else None
        if op in ("rows", "columns", "lengths", "first", "last", "solidrows", "solidcols"):

            def val(r):
                active = [x for x in r if x]
                if op == "lengths":
                    return len(active)
                if op == "first":
                    return active[0] if active else 0
                if op == "last":
                    return active[-1] if active else 0
                if op.startswith("solid"):
                    return r[0] if len(set(r)) == 1 else 0
                return Counter(active).most_common(1)[0][0] if active else 0

            if op in ("columns", "solidcols"):
                return [[val(row) for row in transpose(m)]]
            return [[val(row)] for row in m]
        if op in ("count", "objects", "amount"):
            num = len(pieces(m, 0, mono=True)) if op == "objects" else sum(x for _, x in order)
            if op == "count":
                return [[num]] if num <= 9 else None
            return [[ink] * num] if num <= 30 else None
        if op == "tally":
            return (
                [[v for v, k in order for _ in range(k)]]
                if sum(x for _, x in order) <= 30
                else None
            )
        return [[v] * k + [0] * (n - k) for v, k in order] if n <= 30 else None

    def panels59(m, op):
        h, w = len(m), len(m[0])

        def groups(rows):
            result = []
            for i, r in enumerate(rows):
                if len(set(r)) == 1 and r[0]:
                    continue
                if not result or result[-1][-1] + 1 != i:
                    result.append([])
                result[-1].append(i)
            return result

        ys, xs = groups(m), groups(transpose(m))
        if (
            len(ys) * len(xs) < 2
            or len({len(idx) for idx in ys}) > 1
            or len({len(idx) for idx in xs}) > 1
        ):
            if max(h, w) < min(h, w) * 2:
                return None
            if h >= w:
                ys, xs = [range(h // 2), range(h - h // 2, h)], [range(w)]
            else:
                ys, xs = [range(h)], [range(w // 2), range(w - w // 2, w)]
        blocks = [[[m[i][j] for j in x] for i in y] for y in ys for x in xs]
        if op in ("most", "least", "rich", "plain", "distinct", "repeated"):
            if op in ("most", "least"):
                scores = [sum(bool(c) for r in g for c in r) for g in blocks]
            elif op in ("rich", "plain"):
                scores = [len({c for r in g for c in r}) for g in blocks]
            else:
                scores = [blocks.count(g) for g in blocks]
            n = (max if op in ("most", "rich", "repeated") else min)(scores)
            picked = [g for g, x in zip(blocks, scores, strict=True) if x == n]
            return picked[0] if all(g == picked[0] for g in picked) else None

        def combine(cells):
            if op == "underlay":
                cells = cells[::-1]
            vals = [x for x in cells if x]
            if op == "both" and len(vals) != len(cells):
                return 0
            if op == "xor" and len(vals) != 1:
                return 0
            if op == "nor":
                return int(not vals)
            return vals[0] if vals else 0

        return [
            [combine(vals) for vals in zip(*rows, strict=True)]
            for rows in zip(*blocks, strict=True)
        ]

    def apply59(g, op):
        if op in TURN59:
            if op == "transpose":
                return transpose(g)
            if op == "left":
                return transpose(g)[::-1]
            if op == "right":
                return transpose(g[::-1])
            rows = g[::-1] if op in ("flipy", "half", "anti") else g
            out = [r[::-1] if op != "flipy" else r[:] for r in rows]
            return transpose(out) if op == "anti" else out
        if op in GROW59:
            return tile59(g, op)
        if op in CROP59:
            return clip59(g, op)
        if op in FILTER59:
            return mask59(g, op)
        if op in MOVE59:
            return distribute59(g, op)
        if op in CODE59:
            return statistic59(g, op)
        if op in PANEL59:
            return panels59(g, op)
        if op in COLOR59:
            return [[int(op[-1]) if v else 0 for v in r] for r in g]
        return None

    def execute59(g, program):
        if not 1 <= len(program) <= 3 or not grid(g):
            return None
        for op in program:
            if op not in TOKENS59:
                return None
            g = apply59(g, op)
            if not grid(g):
                return None
        return g

    return _Namespace(
        CODE59=CODE59,
        CROP59=CROP59,
        FILTER59=FILTER59,
        GROW59=GROW59,
        MOVE59=MOVE59,
        PANEL59=PANEL59,
        TURN59=TURN59,
        apply59=apply59,
        execute59=execute59,
    )


_m_verbs59 = _init_verbs59()
del _init_verbs59


def _init_assembly60():
    """Check whole-grid statistics and infer repeated transforms on object tiles."""

    import time
    from collections import Counter

    shape = _m_grid14.shape
    crop = _m_lattice25.crop
    pieces = _m_lattice25.pieces
    transpose = _m_lattice25.transpose
    TURN59 = _m_verbs59.TURN59
    apply59 = _m_verbs59.apply59

    def flat60(g):
        return {v for r in g for v in r}

    def stats60(g):
        colors = Counter(x for row in g for x in row)

        def decisions(table):
            if len(table) < 2:
                return
            for name, want in (
                ("most", max(table.values())),
                ("rare", min(table.values())),
            ):
                chosen = [x for x, v in table.items() if v == want]
                if len(chosen) == 1:
                    yield name, chosen[0]

        for mode in ("all", "active"):
            table = colors if mode == "all" else {c: v for c, v in colors.items() if c}
            for name, value in decisions(table):
                yield mode + "-" + name, value
        for t, rows in enumerate((g, transpose(g))):
            lines = {row[0] for row in rows if len(set(row)) == 1}
            if len(lines) == 1:
                yield "line" + str(t), next(iter(lines))
        if len(g) % 2 and len(g[0]) % 2:
            yield "center", g[len(g) // 2][len(g[0]) // 2]
        for name, v in (
            ("unique", len(colors)),
            ("colors", len(colors.keys() - {0})),
            ("total", sum(n for c, n in colors.items() if c)),
            ("objects", len(pieces(g, 0, mono=True))),
        ):
            if v <= 9:
                yield name, v

    def uniform60(pairs, query, end):
        if not all(len(flat60(b)) == 1 for a, b in pairs):
            return
        if len({b[0][0] for _, b in pairs}) < 2:
            return
        sizes = {shape(b) for _, b in pairs}
        if all(shape(a) == shape(b) for a, b in pairs):
            h, w = shape(query)
        elif len(sizes) == 1:
            h, w = next(iter(sizes))
        else:
            return
        possible = None
        for a, b in pairs:
            hits = {k for k, x in stats60(a) if x == b[0][0]}
            possible = hits if possible is None else possible & hits
            if not possible or time.monotonic() >= end:
                return
        for k, v in stats60(query):
            if k in possible:
                yield 1 if k == "all-most" else 2, "solid-" + k, [[v] * w for _ in range(h)]

    def turns60(g, mode):
        if mode == "raw":
            return g
        if mode == "zero":
            return [[0] * len(r) for r in g]
        return apply59(g, mode)

    def tiles60(pairs, query, end):
        # The layout is inferred across demonstrations, including non-square tiles.
        options = ("raw", *TURN59, "zero")
        for src in ("original", "trim", "box", "strip"):
            samples = []
            for a, b in pairs + [(query, None)]:
                g = a if src == "original" else apply59(a, src)
                if not g:
                    break
                samples.append((g, b))
            else:
                if src != "original" and all(
                    g == a for (g, b), (a, _) in zip(samples[:-1], pairs, strict=True)
                ):
                    continue
                for tr in (False, True):
                    if time.monotonic() >= end:
                        return
                    results = []
                    for g, b in samples[:-1]:
                        h, w = shape(g)
                        if tr:
                            h, w = w, h
                        y, yr = divmod(len(b), h)
                        x, xr = divmod(len(b[0]), w)
                        if yr or xr or not 2 <= x * y <= 16:
                            break
                        results.append((y, x))
                    if len(results) != len(pairs) or len(set(results)) != 1:
                        continue
                    y, x = results[0]
                    layout = [set(options) for _ in range(y * x)]
                    for g, b in samples[:-1]:
                        if time.monotonic() >= end:
                            return
                        h, w = shape(g)
                        if tr:
                            h, w = w, h
                        turns = {key: turns60(g, key) for key in options}
                        for i in range(y * x):
                            u, v = divmod(i, x)
                            target = [r[v * w : v * w + w] for r in b[u * h : u * h + h]]
                            layout[i] = {key for key in layout[i] if turns[key] == target}
                            if not layout[i]:
                                break
                        if not all(layout):
                            break
                    if not all(layout):
                        continue
                    m = samples[-1][0]
                    h, w = shape(m)
                    if tr:
                        h, w = w, h
                    if h * y > 30 or w * x > 30:
                        continue
                    output = [[0] * (w * x) for _ in range(y * h)]
                    for i, part in enumerate(layout):
                        pred = [turns60(m, key) for key in sorted(part)]
                        if any(a != pred[0] or shape(a) != (h, w) for a in pred):
                            break
                        u, v = divmod(i, x)
                        for j, r in enumerate(pred[0]):
                            output[u * h + j][v * w : v * w + w] = r
                    else:
                        yield 2, "layout-" + src, output

    def compress60(g, size):
        h, w = size
        hh, ww = shape(g)
        if hh % h or ww % w:
            return
        dy, dx = hh // h, ww // w
        if dy * dx <= 1:
            return
        for mode in ("first", "major", "color"):
            out = []
            ok = True
            for i in range(h):
                row = []
                for j in range(w):
                    cells = [x for r in g[i * dy : i * dy + dy] for x in r[j * dx : j * dx + dx]]
                    if mode == "first":
                        if len(set(cells)) > 1:
                            ok = False
                        row.append(cells[0])
                    else:
                        hist = Counter(x for x in cells if x or mode != "color")
                        row.append(hist.most_common(1)[0][0] if hist else 0)
                out.append(row)
            if ok:
                yield mode, out

    def patches60(g, sz):
        counts = Counter(v for r in g for v in r)
        order = sorted(counts, key=lambda k: -counts[k])
        for role, c in (("major", order[0]), ("minor", order[-1]), ("blank", 0)):
            blocks = pieces(g, c, True, True)
            if not 1 <= len(blocks) <= 150:
                continue
            sizes = Counter(len(s) for s in blocks)
            peak = max(sizes)
            grouped = [s for s in blocks if len(s) == peak]
            colors = Counter(g[i][j] for s in grouped for i, j in s)
            ink = colors.most_common(1)[0][0]
            allc = [(i, j) for i, r in enumerate(g) for j, v in enumerate(r) if v == ink]
            for way, pts in (("big", [p for s in grouped for p in s]), ("ink", allc)):
                canvas = [[0] * len(r) for r in g]
                for i, j in pts:
                    canvas[i][j] = 1
                small = crop(canvas, pts)
                if not small:
                    continue
                for how, b in [("raw", small), *compress60(small, sz)]:
                    if shape(b) != sz:
                        continue
                    for color in ("other", "self", "rare"):
                        options = [v for v in order if v not in (c, ink)]
                        if color == "other" and len(options) != 1:
                            continue
                        x = ink if color == "self" else order[-1] if color == "rare" else options[0]
                        yield (role, way, how, color), [[v * x for v in row] for row in b]

    def scale60(pairs, query, end):
        sizes = {shape(b) for a, b in pairs}
        if len(sizes) != 1 or not all(
            len(flat60(b)) == 2 and len(a) > len(b) and len(a[0]) > len(b[0]) for a, b in pairs
        ):
            return
        size = next(iter(sizes))
        allowed = None
        for g, b in pairs:
            if time.monotonic() >= end:
                return
            hits = {key for key, val in patches60(g, size) if val == b}
            allowed = hits if allowed is None else hits & allowed
            if not allowed:
                return
        for k, out in patches60(query, size):
            if k in allowed:
                yield 3, "reduce-" + "-".join(k), out

    return _Namespace(flat60=flat60, scale60=scale60, tiles60=tiles60, uniform60=uniform60)


_m_assembly60 = _init_assembly60()
del _init_assembly60


def _init_search59():
    """Current-puzzle program synthesis, bounded in depth, dimensions and elapsed time."""

    import time
    from collections import Counter

    shape = _m_grid14.shape
    grid = _m_student_agent.grid
    CODE59 = _m_verbs59.CODE59
    CROP59 = _m_verbs59.CROP59
    FILTER59 = _m_verbs59.FILTER59
    GROW59 = _m_verbs59.GROW59
    MOVE59 = _m_verbs59.MOVE59
    PANEL59 = _m_verbs59.PANEL59
    TURN59 = _m_verbs59.TURN59
    apply59 = _m_verbs59.apply59
    execute59 = _m_verbs59.execute59

    def fit59(source, target, table):
        if not source or shape(source) != shape(target):
            return False
        for a, b in zip(source, target, strict=True):
            for u, v in zip(a, b, strict=True):
                if table.setdefault(u, v) != v:
                    return False
        return True

    def remap59(m, table):
        if m and all(x in table for row in m for x in row):
            return [[table[x] for x in row] for row in m]
        return None

    def swap59(m, c):
        if not c:
            return m
        return [[0 if v == c else c if v == 0 else v for v in row] for row in m]

    def exact59(pairs, query, code):
        if not code or not all(execute59(a, code) == b for a, b in pairs):
            return None
        return execute59(query, code)

    def valid59(pairs, query, out):
        return grid(out) and not (out == query and all(a != b for a, b in pairs))

    def induced59(pairs, query, deadline):
        a, b = pairs[0]
        bigger = len(b) * len(b[0]) > len(a) * len(a[0])
        equal = all(shape(x) == shape(y) for x, y in pairs)
        shrink = all(shape(x)[0] >= shape(y)[0] and shape(x)[1] >= shape(y)[1] for x, y in pairs)
        direct = (*TURN59, *GROW59, *CROP59, *PANEL59, *CODE59, *FILTER59, *MOVE59)
        bg = [
            Counter(x for r in g for x in r).most_common(1)[0][0]
            for g in [m for m, _ in pairs] + [query]
        ]
        offset = bg[0] if len(set(bg)) == 1 else 0
        for c in (0, offset) if offset else (0,):
            if time.monotonic() >= deadline:
                return
            xs = [swap59(x, c) for x, y in pairs] + [swap59(query, c)]
            ys = [swap59(y, c) for _, y in pairs]
            first = {}

            def fit(code, initial, values=xs, truth=ys, c=c):
                if not initial or shape(initial) != shape(truth[0]):
                    return
                literal = initial == truth[0]
                table = {}
                if not literal and not fit59(initial, truth[0], table):
                    return
                rest = [initial]
                for x, y in zip(values[1:-1], truth[1:], strict=True):
                    if time.monotonic() >= deadline:
                        return
                    pred = execute59(x, code)
                    if not pred or shape(pred) != shape(y):
                        return
                    if literal and pred != y:
                        literal = False
                        if not all(fit59(z, v, table) for z, v in zip(rest, truth, strict=False)):
                            return
                    if not literal and not fit59(pred, y, table):
                        return
                    rest.append(pred)
                result = execute59(values[-1], code)
                if not literal:
                    if len(set(table.values())) < 2:
                        return
                    result = remap59(result, table)
                if result:
                    yield (
                        len(code) + int(not literal) + int(bool(c)),
                        " ".join(code) + ("/paint" if not literal else "") + ("/bg" if c else ""),
                        swap59(result, c),
                    )

            for op in direct:
                if time.monotonic() >= deadline:
                    return
                m = apply59(xs[0], op)
                if not grid(m):
                    continue
                first[op] = m
                yield from fit((op,), m)
            if c:
                continue
            for op, m in first.items():
                if time.monotonic() >= deadline:
                    return
                if m == a:
                    continue
                expand = []
                if op in (*CROP59, *PANEL59):
                    if shape(m) == shape(b) or shape(m) == shape(b)[::-1]:
                        expand.extend(TURN59)
                        expand.extend(
                            (
                                "down",
                                "up",
                                "packleft",
                                "packright",
                                "outline",
                                "solid",
                                "restorex",
                                "restorey",
                            )
                        )
                    elif len(m) <= len(b) and len(m[0]) <= len(b[0]):
                        expand.extend(GROW59)
                if op in (*MOVE59, *FILTER59):
                    if equal:
                        expand.extend(TURN59)
                        if op in MOVE59:
                            expand.extend(("gap", "plus", "down", "packleft", "keepmain"))
                    elif shrink:
                        expand.extend(("trim", "dedup", "strip", "mainbox", "rarebox"))
                if op in TURN59 and bigger:
                    expand.extend(GROW59)
                if op in CODE59:
                    expand.extend(("transpose", "zoom2", "mirrorx", "repeaty"))
                for op2 in expand:
                    if time.monotonic() >= deadline:
                        return
                    if op == op2:
                        continue
                    x = apply59(m, op2)
                    if x and x != m and x != a:
                        yield from fit((op, op2), x)

    return _Namespace(
        fit59=fit59, induced59=induced59, remap59=remap59, swap59=swap59, valid59=valid59
    )


_m_search59 = _init_search59()
del _init_search59
