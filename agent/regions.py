"""Region and motion inference over visible examples."""

from types import SimpleNamespace as _Namespace
from .transforms import _m_assembly60
from .timing import _m_final57
from .candidates import _m_grid14
from .grids import _m_lattice25
from .transforms import _m_search59
from .grids import _m_solve41
from . import core as _m_student_agent


def _init_entities60():
    """Induce object decisions, colours and crops using a shared feature across examples."""

    import time
    from collections import Counter, defaultdict

    shape = _m_grid14.shape
    bounds = _m_lattice25.bounds
    crop = _m_lattice25.crop
    pieces = _m_lattice25.pieces
    fit59 = _m_search59.fit59
    remap59 = _m_search59.remap59
    swap59 = _m_search59.swap59

    def groups60(g, mode):
        if mode == "color":
            by_color = defaultdict(list)
            for i, row in enumerate(g):
                for j, c in enumerate(row):
                    if c:
                        by_color[c].append((i, j))
            return list(by_color.values())
        return pieces(
            g,
            0,
            diagonal=mode in ("eight", "eightmono"),
            mono=mode in ("mono", "eightmono"),
        )

    def features60(g, parts):
        h, w = shape(g)
        features = []
        forms = []
        raw = []
        for p in parts:
            i, y, j, x = bounds(p)
            a, b = y - i + 1, x - j + 1
            s = frozenset((u - i, v - j) for u, v in p)
            raw.append(s)
            row = [
                len(s),
                a,
                b,
                a * b,
                a * b - len(s),
                i,
                j,
                y,
                x,
                len({g[u][v] for u, v in p}),
                min(i, j, h - 1 - y, w - 1 - x),
            ]
            flip = frozenset((a - 1 - u, v) for u, v in s)
            mirror = frozenset((u, b - 1 - v) for u, v in s)
            both = frozenset((a - 1 - u, b - 1 - v) for u, v in s)
            forms.append(
                min(
                    tuple(sorted((v, u) if tr else (u, v) for u, v in form))
                    for form in (s, flip, mirror, both)
                    for tr in (0, 1)
                )
            )
            row.extend(
                [
                    s == flip,
                    s == mirror,
                    s == both,
                    s == flip or s == mirror,
                    a == b,
                    len(p) == a * b,
                    len(p) == 1,
                    g[p[0][0]][p[0][1]],
                    sum(
                        (u + di, v + dj) not in s
                        for u, v in s
                        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
                    ),
                ]
            )
            features.append(row)
        sf, rf = Counter(forms), Counter(raw)
        for r, k, f in zip(features, forms, raw, strict=True):
            r.extend([sf[k], rf[f]])
        labels = [
            "size",
            "height",
            "width",
            "area",
            "empty",
            "top",
            "left",
            "bottom",
            "right",
            "colors",
            "edge",
            "flip",
            "mirror",
            "half",
            "sym",
            "square",
            "full",
            "single",
            "color",
            "perimeter",
            "like",
            "same",
        ]
        for name, col in zip(labels, zip(*features, strict=True), strict=True):
            if len(set(col)) == 1 and len(parts) > 1:
                continue
            rank = {n: i for i, n in enumerate(sorted(set(col), reverse=True), 1)}
            yield name, col
            if len(rank) > 1:
                yield "rank-" + name, [rank[x] for x in col]
                yield "max-" + name, [x == max(rank) for x in col]
                yield "min-" + name, [x == min(rank) for x in col]
                yield "ends-" + name, [(x == min(rank), x == max(rank)) for x in col]
        yield "same-form", raw
        yield "similar-form", forms

    def selections60(g, parts):
        descriptors = dict(features60(g, parts))
        choices = {}
        for name, col in descriptors.items():
            if name.endswith("-form") or name.startswith(("rank-", "max-", "min-", "ends-")):
                continue
            hi, lo = max(col), min(col)
            for label, mark in (("hi", hi), ("lo", lo)):
                ids = tuple(j for j, n in enumerate(col) if n == mark)
                choices.setdefault(ids, set()).add(label + "-" + name)
        if len(parts) == 1:
            choices[(0,)] = {"one"}
        return choices

    def crop60(g, parts, choices, size, allowed):
        for ids, names in choices.items():
            if len(ids) == len(parts) and len(ids) > 1:
                continue
            selected = [p for i in ids for p in parts[i]]
            if not selected:
                continue
            i, y, j, x = bounds(selected)
            for how in ("crop", "alone", "inside", "inset"):
                inside = how in ("inside", "inset")
                if inside and (y - i < 2 or x - j < 2):
                    continue
                if size and (y - i + 1 - 2 * inside, x - j + 1 - 2 * inside) != size:
                    continue
                keys = {(how, s) for s in names}
                if allowed is not None:
                    keys &= allowed
                if not keys:
                    continue
                g2 = g
                if how in ("alone", "inset"):
                    g2 = [[0] * len(r) for r in g]
                    for u, v in selected:
                        g2[u][v] = g[u][v]
                out = crop(g2, selected, inside)
                if out:
                    yield keys, out

    def select60(pairs, query, end):
        if any(len(b) > len(a) or len(b[0]) > len(a[0]) for a, b in pairs) or all(
            shape(a) == shape(b) for a, b in pairs
        ):
            return
        if all(shape(b) == (1, 1) for a, b in pairs):
            return
        backgrounds = {Counter(v for row in a for v in row).most_common(1)[0][0] for a, b in pairs}
        for c in sorted({0} | backgrounds if len(backgrounds) == 1 else {0}):
            for mode in ("eight", "mono", "color", "cross", "eightmono"):
                if time.monotonic() >= end:
                    return
                rules = None
                for a, b in pairs:
                    g = swap59(a, c)
                    parts = groups60(g, mode)
                    if not 1 <= len(parts) <= 35:
                        break
                    allowed = set(rules) if rules is not None else None
                    checks = {}
                    for keys, out in crop60(g, parts, selections60(g, parts), shape(b), allowed):
                        for k in sorted(keys):
                            table, literal = rules[k] if rules is not None else ({}, True)
                            if fit59(out, b, table):
                                checks[k] = (table, literal and swap59(out, c) == b)
                    if not checks:
                        break
                    rules = checks
                else:
                    g = swap59(query, c)
                    parts = groups60(g, mode)
                    if not 1 <= len(parts) <= 35:
                        continue
                    for keys, out in crop60(g, parts, selections60(g, parts), None, set(rules)):
                        for k in sorted(keys):
                            table, literal = rules[k]
                            if not literal and len(set(table.values())) < 2:
                                continue
                            ans = swap59(out, c) if literal else remap59(out, table)
                            if ans:
                                yield (
                                    (2 if literal else 3),
                                    "select-" + mode + "-" + k[0] + "-" + k[1],
                                    ans,
                                )

    def classify60(pairs, query, end):
        if not all(shape(a) == shape(b) for a, b in pairs):
            return
        stable = set(range(10))
        for a, b in pairs:
            stable -= {c for i, row in enumerate(a) for j, c in enumerate(row) if c != b[i][j]}
        major = Counter(v for g, _ in pairs for row in g for v in row).most_common(1)[0][0]
        for bg in sorted(stable & {0, major}):
            for mode in ("mono", "eightmono", "color", "cross", "eight"):
                if time.monotonic() >= end:
                    return
                rules = None
                for a, b in pairs:
                    g = swap59(a, bg)
                    groups = groups60(g, mode)
                    if not 2 <= len(groups) <= 50:
                        break
                    labels = []
                    for p in groups:
                        colors = {b[i][j] for i, j in p}
                        if len(colors) != 1:
                            break
                        labels.append(next(iter(colors)))
                    if len(labels) != len(groups):
                        break
                    good = {}
                    for name, col in features60(g, groups):
                        if rules is not None and name not in rules:
                            continue
                        table, support = rules[name] if rules else ({}, Counter())
                        if all(
                            table.setdefault(k, v) == v for k, v in zip(col, labels, strict=True)
                        ):
                            support.update(set(col))
                            good[name] = (table, support)
                    if not good:
                        break
                    rules = good
                else:
                    g = swap59(query, bg)
                    parts = groups60(g, mode)
                    if not 1 <= len(parts) <= 50:
                        continue
                    for name, col in features60(g, parts):
                        if name not in rules:
                            continue
                        table, support = rules[name]
                        if len(set(table.values())) < 2 or any(support[x] < 2 for x in col):
                            continue
                        out = [r[:] for r in query]
                        for p, k in zip(parts, col, strict=True):
                            for i, j in p:
                                out[i][j] = table[k]
                        yield 2, "recolor-" + mode + "-" + name, out

    return _Namespace(classify60=classify60, select60=select60)


_m_entities60 = _init_entities60()
del _init_entities60


def _init_motion60():
    """Verify motion relative to obstacles. A single description must explain every change."""

    import time
    from collections import Counter

    shape = _m_grid14.shape
    pieces = _m_lattice25.pieces
    swap59 = _m_search59.swap59

    def move60(g, mode):
        h, w = shape(g)
        if mode == "axis":
            cols = [{j for j, row in enumerate(g) if row[i]} for i in range(w)]
            rows = [{i for i, x in enumerate(row) if x} for row in g]
            if not any(len(k) == 1 for k in rows + cols):
                return None
        pts = [(i, j, x) for i, row in enumerate(g) for j, x in enumerate(row) if x]
        table = Counter(c for i, j, c in pts)
        if not 2 <= len(table) <= 8:
            return None
        stable = {}
        for c in table:
            indices = frozenset((i, j) for i, j, v in pts if c == v)
            stable["ink" + str(c)] = indices
            if table[c] == max(table.values()) and list(table.values()).count(table[c]) == 1:
                stable["major"] = indices
            if table[c] == min(table.values()) and list(table.values()).count(table[c]) == 1:
                stable["rare"] = indices
            if len(table) > 2:
                stable["except" + str(c)] = frozenset((i, j) for i, j, v in pts if c != v)
        if mode != "axis":
            ps = pieces(g, 0, mode == "diag", True)
            if not 2 <= len(ps) <= 35:
                return None
            stable["small"] = frozenset(p for s in ps if len(s) == 1 for p in s)
            stable["large"] = frozenset(p for s in ps if len(s) > 1 for p in s)
            stable["border"] = frozenset(
                p for s in ps if any(i in (0, h - 1) or j in (0, w - 1) for i, j in s) for p in s
            )
            stable["inner"] = frozenset(
                p
                for s in ps
                if not any(i in (0, h - 1) or j in (0, w - 1) for i, j in s)
                for p in s
            )
        return stable

    def drift60(g, stable, mode, policy, how):
        h, w = shape(g)
        clean = [r[:] for r in g]
        out = [[0] * w for _ in range(h)]
        for i, j in stable:
            out[i][j], clean[i][j] = g[i][j], 0
        groups = (
            pieces(clean, 0, mode == "diag", True)
            if mode != "axis"
            else [[(i, j)] for i, r in enumerate(clean) for j, x in enumerate(r) if x]
        )
        if not 1 <= len(groups) <= 35:
            return None
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if policy == "eight":
            dirs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        if policy == "h":
            dirs = dirs[2:]
        if policy == "v":
            dirs = dirs[:2]
        for group in groups:
            options = []
            for dy, dx in dirs:
                for d in range(1, max(h, w)):
                    if any(not (0 <= i + d * dy < h and 0 <= j + d * dx < w) for i, j in group):
                        break
                    if any((i + d * dy, j + d * dx) in stable for i, j in group):
                        options.append((d, dy, dx))
                        break
            if options:
                options.sort()
                d, dy, dx = options[0]
                if len(options) > 1 and d == options[1][0] and d > 1:
                    return None
                step = (
                    d - 1
                    if how == "touch"
                    else d
                    if how == "land"
                    else min(1, d - 1)
                    if how == "step"
                    else max(d - 2, 0)
                )
            else:
                step = dy = dx = 0
            for i, j in group:
                y, x = i + dy * step, j + dx * step
                if out[y][x] and (how != "land" or (y, x) not in stable):
                    return None
                out[y][x] = g[i][j]
        return out

    def glide60(pairs, query, end):
        if not all(shape(a) == shape(b) for a, b in pairs):
            return
        bg = Counter(x for a, b in pairs for r in a for x in r).most_common(1)[0][0]
        for c in sorted({0, bg}):
            data = [(swap59(a, c), swap59(b, c)) for a, b in pairs]
            if not all(
                any(v and v != b[i][j] for i, row in enumerate(a) for j, v in enumerate(row))
                and {v for r in a for v in r} == {v for r in b for v in r}
                for a, b in data
            ):
                continue
            if any(sum(bool(v) for row in a for v in row) > 180 for a, b in data):
                continue
            test = swap59(query, c)
            for mode in ("mono", "diag", "axis"):
                if time.monotonic() >= end:
                    return
                matches = None
                for a, b in data + [(test, None)]:
                    stable = move60(a, mode)
                    if not stable:
                        break
                    hits = set()
                    cache = {}
                    for key, pts in stable.items():
                        if not pts:
                            continue
                        if matches is None:
                            policies = [
                                (f, s)
                                for f in ("four", "eight", "h", "v")
                                for s in ("touch", "step", "gap", "land")
                            ]
                        else:
                            policies = sorted((f, s) for k, f, s in matches if k == key)
                        changes = any(a[i][j] != b[i][j] for i, j in pts) if b else False
                        for f, s in policies:
                            if time.monotonic() >= end:
                                return
                            if changes and s != "land":
                                continue
                            k = pts, f, s
                            if k not in cache:
                                cache[k] = drift60(a, pts, mode, f, s)
                            pred = cache[k]
                            if not pred:
                                continue
                            if b is None:
                                yield (
                                    2,
                                    "glide-" + mode + "-" + key + "-" + f + "-" + s,
                                    swap59(pred, c),
                                )
                            elif pred == b:
                                hits.add((key, f, s))
                    matches = hits
                    if not matches:
                        break

    return _Namespace(glide60=glide60)


_m_motion60 = _init_motion60()
del _init_motion60


def _init_patterns60():
    """Local stencil induction and low-complexity completion from the current examples."""

    import time
    from collections import Counter, defaultdict

    shape = _m_grid14.shape
    bounds = _m_lattice25.bounds
    pieces = _m_lattice25.pieces
    swap59 = _m_search59.swap59

    def mask60(a, b):
        return {x for r, s in zip(a, b, strict=True) for x, y in zip(r, s, strict=True) if x != y}

    def complete60(g, blank, mode):
        h, w = shape(g)
        known = [(i, j, c) for i, row in enumerate(g) for j, c in enumerate(row) if c != blank]
        holes = [(i, j) for i, row in enumerate(g) for j, c in enumerate(row) if c == blank]
        if not known or not holes:
            return None

        def fit(index):
            values = {}
            for i, j, c in known:
                if values.setdefault(index(i, j), c) != c:
                    return None
            if len(values) * 3 > len(known) * 2:
                return None
            if any(index(i, j) not in values for i, j in holes):
                return None
            out = [r[:] for r in g]
            for i, j in holes:
                out[i][j] = values[index(i, j)]
            return out

        if mode == "box":
            for area, p, q in sorted(
                (p * q, p, q)
                for p in range(1, min(h, 10) + 1)
                for q in range(1, min(w, 10) + 1)
                if p * q <= len(known) // 2
            ):
                b = fit(lambda i, j, p=p, q=q: (i % p, j % q))
                if b:
                    return b
        elif mode == "mirror":
            return fit(lambda i, j: (min(i, h - 1 - i), min(j, w - 1 - j)))
        elif mode == "orbit" and h == w:
            return fit(lambda i, j: tuple(sorted((min(i, h - 1 - i), min(j, w - 1 - j)))))
        elif mode == "turn" and h == w:
            return fit(
                lambda i, j: min((i, j), (j, h - 1 - i), (h - 1 - i, w - 1 - j), (w - 1 - j, i))
            )
        elif mode in ("slant", "stripe"):
            for period in range(2, min(h + w, 17)):
                for shift in (1, -1) if mode == "slant" else (0, 2, -2, 3, -3):
                    for axis in (0, 1):
                        b = fit(
                            lambda i, j, k=period, shift=shift, axis=axis: (
                                ((i * shift + j) if axis else (i + j * shift)) % k
                            )
                        )
                        if b:
                            return b
        return None

    def repeats60(pairs, query, end):
        if not all(shape(g) == shape(b) for g, b in pairs):
            return
        masks = [mask60(g, b) for g, b in pairs]
        if any(len(v) != 1 for v in masks):
            return
        blanks = [next(iter(v)) for v in masks]
        if len(set(blanks)) == 1:
            blank = blanks[0]
        elif all(
            Counter(v for row in g for v in row).most_common(1)[0][0] == x
            for (g, _), x in zip(pairs, blanks, strict=True)
        ):
            blank = Counter(v for row in query for v in row).most_common(1)[0][0]
        else:
            return
        for mode in ("mirror", "orbit", "turn", "slant", "stripe", "box"):
            if time.monotonic() >= end:
                return
            if all(complete60(g, x, mode) == b for (g, b), x in zip(pairs, blanks, strict=True)):
                yield 2, "fill-" + mode, complete60(query, blank, mode)

    def marks60(g, style):
        active = [(i, j, c) for i, row in enumerate(g) for j, c in enumerate(row) if c]
        if not active or len(active) > 100:
            return []
        if style == "point":
            return [(c, i, j, c) for i, j, c in active]
        if style == "all":
            return [(0, i, j, c) for i, j, c in active]
        groups = pieces(g, 0, diagonal=style == "diagonal", mono=style == "mono")
        anchors = []
        for group in groups:
            t, b, l, r = bounds(group)
            c = g[group[0][0]][group[0][1]]
            if style == "center":
                if (t + b) % 2 or (l + r) % 2:
                    continue
                i, j = (t + b) // 2, (l + r) // 2
                anchors.append((g[i][j], i, j, g[i][j] or c))
            else:
                k = tuple(sorted((i - t, j - l) for i, j in group))
                anchors.append((k, t, l, c))
        return anchors

    def stencil60(src, goals, marks, edits, end):
        # A candidate survives only if it never paints an incorrect pixel, including
        # other objects and the unchanged regions of the input.
        by_key = defaultdict(list)
        for n, pts in enumerate(marks):
            for k, i, j, c in pts:
                by_key[k].append((n, i, j, c))
        if not marks[-1] or any(
            len({n for n, _, _, _ in by_key[k] if n < len(goals)}) < 2 for k, _, _, _ in marks[-1]
        ):
            return None
        remaining = {(n, i, j) for n, d in enumerate(edits) for i, j in d}
        tasks = []
        for k, anchors in by_key.items():
            if time.monotonic() >= end:
                return None
            if len({n for n, _, _, _ in anchors if n < len(goals)}) < 2:
                continue
            options = set()
            for n, i, j, c in anchors:
                if n == len(goals):
                    continue
                for y, x in edits[n]:
                    if max(abs(i - y), abs(j - x)) <= 4:
                        options.add((y - i, x - j, goals[n][y][x]))
                        if goals[n][y][x] == c:
                            options.add((y - i, x - j, -1))
            if len(options) > 420:
                return None
            for di, dj, ink in sorted(options):
                support = set()
                writes = {}
                for n, i, j, c in anchors:
                    y, x = i + di, j + dj
                    if not (0 <= y < len(src[n]) and 0 <= x < len(src[n][0])):
                        continue
                    v = c if ink == -1 else ink
                    if n == len(goals):
                        writes[y, x] = v
                    elif goals[n][y][x] != v:
                        break
                    elif (y, x) in edits[n]:
                        support.add((n, y, x))
                else:
                    if len({n for n, _, _ in support}) >= 2:
                        tasks.append((abs(di) + abs(dj), ink != -1, support, writes))
        out = [r[:] for r in src[-1]]
        touched = {}
        for _ in range(36):
            if not remaining:
                return out
            if not tasks or time.monotonic() >= end:
                return None
            best = min(tasks, key=lambda t: (-len(t[2] & remaining), t[0], t[1]))
            if not best[2] & remaining:
                return None
            remaining -= best[2]
            for (y, x), v in best[3].items():
                if touched.setdefault((y, x), v) != v:
                    return None
                out[y][x] = v
        return None

    def paint60(pairs, query, end):
        if not all(shape(a) == shape(b) for a, b in pairs):
            return
        edits = [
            {(i, j) for i, r in enumerate(a) for j, v in enumerate(r) if b[i][j] != v}
            for a, b in pairs
        ]
        if any(not d or len(d) > 95 for d in edits):
            return
        common = Counter(v for g, _ in pairs for r in g for v in r).most_common(1)[0][0]
        for bg in (0, common) if common else (0,):
            src = [swap59(g, bg) for g, _ in pairs] + [swap59(query, bg)]
            if any(sum(bool(x) for r in m for x in r) > 90 for m in src):
                continue
            goals = [swap59(b, bg) for _, b in pairs]
            seen = set()
            for style in ("point", "all", "center", "group", "mono", "diagonal"):
                if time.monotonic() >= end:
                    return
                marks = [marks60(m, style) for m in src]
                if not all(marks):
                    continue
                sig = tuple(tuple(p) for p in marks)
                if sig in seen:
                    continue
                seen.add(sig)
                out = stencil60(src, goals, marks, edits, end)
                if out:
                    yield 3, "stencil-" + style, swap59(out, bg)

    return _Namespace(paint60=paint60, repeats60=repeats60)


_m_patterns60 = _init_patterns60()
del _init_patterns60


def _init_proof60():
    """Run exact evidence checks on the current ARC problem. Never rely on task IDs."""

    import json
    import time

    flat60 = _m_assembly60.flat60
    scale60 = _m_assembly60.scale60
    tiles60 = _m_assembly60.tiles60
    uniform60 = _m_assembly60.uniform60
    classify60 = _m_entities60.classify60
    select60 = _m_entities60.select60
    matrices = _m_grid14.matrices
    glide60 = _m_motion60.glide60
    paint60 = _m_patterns60.paint60
    repeats60 = _m_patterns60.repeats60
    induced59 = _m_search59.induced59
    valid59 = _m_search59.valid59
    rejected_equivalent = _m_student_agent.rejected_equivalent

    METHODS60 = (
        uniform60,
        induced59,
        repeats60,
        tiles60,
        select60,
        classify60,
        glide60,
        scale60,
        paint60,
    )
    FAIL60 = (ValueError, KeyError, IndexError, TypeError, ArithmeticError, RecursionError)

    def evidence60(state):
        gs = matrices(state.get("prompt", ""))
        if not 5 <= len(gs) <= 25 or sum(len(m) * len(m[0]) for m in gs) > 10000:
            return [], []
        pairs = list(zip(gs[:-1:2], gs[1:-1:2], strict=True))
        if len({str(a) for a, b in pairs}) < 2:
            return [], []
        return pairs, gs[-1]

    def json60(g):
        return json.dumps(g, separators=(",", ":"))

    def find60(state, limit=0.092, methods=METHODS60):
        end = time.monotonic() + limit
        try:
            pairs, query = evidence60(state)
            if not pairs:
                return "", "skip"
            ordered = sorted(
                pairs, key=lambda v: len(v[0]) * len(v[0][0]) + len(v[1]) * len(v[1][0])
            )
            plain = all(len(flat60(b)) == 1 for a, b in ordered)
            options = {}
            for method in methods:
                if time.monotonic() >= end:
                    return "", "budget"
                for cost, name, out in method(ordered, query, end):
                    if not valid59(pairs, query, out):
                        continue
                    if plain and method is not uniform60 and cost >= 2:
                        continue
                    text = json60(out)
                    if rejected_equivalent(state, text):
                        continue
                    entry = options.get(text)
                    if not entry or cost < entry[0]:
                        options[text] = (cost, name)
            if time.monotonic() >= end:
                return "", "budget"
            if not options:
                return "", "unresolved"
            ranked = sorted((cost, name, txt) for txt, (cost, name) in options.items())
            best, label, result = ranked[0]
            if len(ranked) > 1 and ranked[1][0] == best:
                return "", "conflict"
            return result, label
        except FAIL60:
            return "", "abstain"

    return _Namespace(find60=find60)


_m_proof60 = _init_proof60()
del _init_proof60


def _init_final60():
    """R57 with bounded ARC synthesis and the original recovery path."""

    import asyncio
    import time

    previous = _m_final57.build
    find60 = _m_proof60.find60
    solve = _m_solve41.solve

    def build(rule):
        class Synthesis60(previous(rule)):
            checks60 = ()

            def proof60(self, state):
                return find60(state)

            async def answer(self, state):
                if state.get("kind") != "arc" or state["remaining"] < 1.2:
                    return await super().answer(state)
                start = time.monotonic()
                result, label = self.proof60(state)
                self.record14["rule60"] = label
                self.record14["ms60"] = round((time.monotonic() - start) * 1000, 2)
                await asyncio.sleep(0)
                if result:
                    # Preserve the earlier exact verifier when both offer an answer.
                    old, reason = solve(state, self.extended41)
                    self.record14["rule41"] = reason
                    if old:
                        return old
                    self.record14["applied60"] = True
                    return result
                left = state["remaining"] - (time.monotonic() - start)
                return await super().answer(dict(state, remaining=max(0.01, left)))

        return Synthesis60

    return _Namespace(build=build)


_m_final60 = _init_final60()
del _init_final60
