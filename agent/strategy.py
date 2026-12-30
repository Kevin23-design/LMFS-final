"""Final grid refinement and composition of the competition policy."""

from types import SimpleNamespace as _Namespace
from .regions import _m_final60
from .candidates import _m_grid14
from .grids import _m_lattice25
from .regions import _m_proof60


def _init_pixels61():
    """Learn simple, fully supported local edit rules from examples. No external memory."""

    import time
    from collections import Counter

    shape = _m_grid14.shape
    transpose = _m_lattice25.transpose

    def line61(rows):
        data = []
        for r in rows:
            hist = Counter(r)
            active = [i for i, x in enumerate(r) if x]
            first, last = (active[0], active[-1]) if active else (-1, -1)
            major = hist.most_common(1)[0][0]
            nz = [x for x in hist if x]
            mark = nz[0] if len(nz) == 1 else -1
            data.append([(first, last, major, mark, len(active), hist[x], len(hist)) for x in r])
        return data

    def features61(g):
        h, w = shape(g)
        count = Counter(x for row in g for x in row)
        hist = [k for k, v in count.most_common() if k]
        ry = line61(g)
        rx = transpose(line61(transpose(g)))
        p = [[0] * (w + 2)] + [[0] + row + [0] for row in g] + [[0] * (w + 2)]
        result = []
        for i, row in enumerate(g):
            y = min(i, h - 1 - i)
            for j, c in enumerate(row):
                x = min(j, w - 1 - j)
                l, r, a, mark, n, t, k = ry[i][j]
                u, d, b, other, m, v, z = rx[i][j]
                y0, y1, y2 = p[i : i + 3]
                up, down, left, right = y0[j + 1], y2[j + 1], y1[j], y1[j + 2]
                ns = (up, down, left, right)
                diag = (y0[j], y0[j + 2], y2[j], y2[j + 2])
                neighborhood = ns + diag
                distinct = set(neighborhood) - {0, c}
                onrow, oncol = l <= j <= r, u <= i <= d
                nearby = [k for k in neighborhood if k and k != c]
                adj = sum(bool(k) for k in ns)
                tilt = sum(bool(k) for k in diag)
                result.append(
                    (
                        # Symmetries and boundary relations
                        (x == 0 or y == 0),
                        (x == 0, y == 0),
                        (x, y),
                        min(x, y),
                        i == j,
                        i + j == w - 1,
                        (i + j) % 2,
                        (i % 2, j % 2),
                        (i == 0, j == 0, i == h - 1, j == w - 1),
                        (2 * i == h - 1, 2 * j == w - 1),
                        (2 * i < h, 2 * j < w),
                        # Along-axis context
                        (onrow, oncol),
                        (n > 0, m > 0),
                        (t > 1, v > 1),
                        (a, b),
                        (mark, other),
                        (n, m),
                        (k, z),
                        (t, v),
                        (j in (l, r), i in (u, d)),
                        (n == w, m == h),
                        (k == 1, z == 1),
                        l,
                        r,
                        u,
                        d,
                        n,
                        m,
                        k,
                        z,
                        t,
                        v,
                        mark,
                        other,
                        a,
                        b,
                        (j - l, j - r),
                        (i - u, i - d),
                        # Local relations
                        (adj, tilt),
                        (bool(adj), bool(tilt)),
                        (ns.count(c), diag.count(c)),
                        (up == down != 0, left == right != 0),
                        (up != 0 or down != 0, left != 0 or right != 0),
                        (bool(up), bool(down)),
                        (bool(left), bool(right)),
                        len(distinct),
                        tuple(sorted(distinct)),
                        bool(nearby),
                        len(nearby),
                        sum(int(k != c and k != 0) for k in ns),
                        (g[h - 1 - i][j], row[w - 1 - j]),
                        row[w - 1 - j],
                        g[h - 1 - i][j],
                        g[h - 1 - i][w - 1 - j],
                        (c == a, c == b),
                        count[c],
                        # Colour and location of an isolated neighbour
                        *ns,
                        *diag,
                        (*ns, c),
                        tuple(sorted(set(ns) - {0})),
                        c in hist[:1],
                        c in hist[-1:],
                    )
                )
        return list(zip(*result, strict=True))

    def induce61(pairs, query, end):
        if not all(shape(a) == shape(b) for a, b in pairs):
            return
        if sum(len(m) * len(m[0]) for m in [a for a, _ in pairs] + [query]) > 3200:
            return
        possible = None
        for g, b in pairs:
            if time.monotonic() >= end:
                return
            src = [v for r in g for v in r]
            gold = [v for r in b for v in r]
            features = features61(g)
            keep = {}
            if possible is None:
                possible = {
                    (j, mode): ({}, Counter()) for j in range(len(features)) for mode in (0, 1, 2)
                }
            for (j, mode), (mapping, support) in possible.items():
                if time.monotonic() >= end:
                    return
                if mode == 0:
                    signals = features[j]
                    labels = gold
                elif mode == 1:
                    signals = zip(src, features[j], strict=True)
                    labels = gold
                else:
                    signals = features[j]
                    labels = (-1 if v == x else x for v, x in zip(src, gold, strict=True))
                for key, value in zip(signals, labels, strict=True):
                    if mapping.setdefault(key, value) != value or len(mapping) > 12:
                        break
                else:
                    if mode == 1:
                        support.update(set(zip(src, features[j], strict=True)))
                    else:
                        support.update(set(features[j]))
                    keep[j, mode] = (mapping, support)
            possible = keep
            if not possible:
                return
        features = features61(query)
        src = [v for row in query for v in row]
        for (j, mode), (mapping, support) in possible.items():
            if time.monotonic() >= end:
                return
            if len(mapping) < 2 or len(set(mapping.values())) < 2:
                continue
            out = []
            for v, k in zip(src, features[j], strict=True):
                key = (v, k) if mode == 1 else k
                if key not in mapping:
                    break
                val = mapping[key]
                if val not in (-1, v) and support[key] < 2:
                    break
                out.append(val if val >= 0 else v)
            else:
                w = len(query[0])
                yield (
                    3,
                    "pixel-" + str(j) + "-" + str(mode),
                    [out[i : i + w] for i in range(0, len(out), w)],
                )

    return _Namespace(induce61=induce61)


_m_pixels61 = _init_pixels61()
del _init_pixels61


def _init_regions61():
    """Separate grids into rooms and infer how boundaries or internal marks label them."""

    import time
    from collections import Counter

    shape = _m_grid14.shape
    bounds = _m_lattice25.bounds
    pieces = _m_lattice25.pieces

    def walls61(g):
        colors = Counter(c for row in g for c in row)
        by_rank = colors.most_common()
        options = {"nonzero": set(colors) - {0}, "other": set(colors) - {by_rank[0][0]}}
        for j, (col, n) in enumerate(by_rank):
            if n < 2:
                continue
            options["ink" + str(col)] = {col}
            if j < 2:
                options["rank" + str(j)] = {col}
            if col == next((v for v, k in by_rank if v), None):
                options["first"] = {col}
        return options

    def rooms61(g, wall, diag):
        h, w = shape(g)
        groups = pieces([[int(x not in wall) for x in row] for row in g], 0, diag)
        if not 2 <= len(groups) <= 72:
            return
        attrs = []
        labels = []
        for cells in groups:
            t, b, l, r = bounds(cells)
            contacts = Counter(
                g[i + u][j + v]
                for i, j in cells
                for u, v in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= i + u < h and 0 <= j + v < w and g[i + u][j + v] in wall
            )
            fill = Counter(g[i][j] for i, j in cells)
            marks = [c for c, n in fill.most_common() if c]
            sides = (t == 0, b == h - 1, l == 0, r == w - 1)
            a, bh = b - t + 1, r - l + 1
            attrs.append(
                (
                    any(sides),
                    sum(sides),
                    sides,
                    len(cells),
                    a,
                    bh,
                    a == bh,
                    len(cells) == a * bh,
                    len(contacts),
                    len(marks),
                    bool(marks),
                    len(fill),
                    tuple(sorted(contacts)),
                    tuple(marks),
                    sum(v for k, v in fill.items() if k),
                    len(cells) == 1,
                    t,
                    l,
                )
            )
            labels.append(
                (
                    marks[0] if len(marks) == 1 else None,
                    contacts.most_common(1)[0][0] if contacts else None,
                )
            )
        modes = {}
        for j, vals in enumerate(zip(*attrs, strict=True)):
            if len(set(vals)) == 1:
                continue
            modes[j, 0] = vals
            if j in (3, 4, 5, 14):
                lo, hi = min(vals), max(vals)
                modes[j, 1] = tuple((v == lo, v == hi) for v in vals)
        indices = sorted({bounds(s)[2] for s in groups})
        levels = sorted({min(i for i, j in s) for s in groups})
        if len(indices) * len(levels) == len(groups):
            ranks = [
                (levels.index(min(i for i, j in s)), indices.index(min(j for i, j in s)))
                for s in groups
            ]
            modes[20, 0] = [(y + x) % 2 for y, x in ranks]
            modes[21, 0] = [(y % 2, x % 2) for y, x in ranks]
        return groups, modes, labels

    def room_fit61(g, b, parts, prev):
        groups, features, labels = parts
        targets = []
        for cells in groups:
            values = {b[i][j] for i, j in cells}
            if len(values) == 1:
                targets.append(next(iter(values)))
            elif all(b[i][j] == g[i][j] for i, j in cells):
                targets.append(-1)
            else:
                return {}
        updated = {}
        for k, vals in features.items():
            if prev is not None and k not in prev:
                continue
            table, support = prev[k] if prev else ({}, Counter())
            for x, y in zip(vals, targets, strict=True):
                if table.setdefault(x, y) != y:
                    break
            else:
                support.update(set(vals))
                updated[k] = (table, support)
        for j in (0, 1):
            if prev is not None and (-1, j) not in prev:
                continue
            if all(
                color[j] == y or (color[j] is None and all(g[i][l] == b[i][l] for i, l in cells))
                for color, y, cells in zip(labels, targets, groups, strict=True)
            ):
                updated[-1, j] = ({}, Counter())
        return updated

    def regions61(pairs, query, end):
        if not all(shape(a) == shape(b) for a, b in pairs):
            return
        if max(len(a) * len(a[0]) for a, b in pairs) > 810:
            return
        options = None
        for g, b in pairs + [(query, None)]:
            cache = {}
            passing = {}
            for label, wall in walls61(g).items():
                if not wall:
                    continue
                if b and any(
                    g[i][j] != v and g[i][j] in wall
                    for i, r in enumerate(b)
                    for j, v in enumerate(r)
                ):
                    continue
                for diag in (False, True):
                    if time.monotonic() >= end:
                        return
                    rule = (label, diag)
                    if options is not None and rule not in options:
                        continue
                    key = tuple(sorted(wall)), diag
                    if key not in cache:
                        cache[key] = rooms61(g, wall, diag)
                    parts = cache[key]
                    if not parts:
                        continue
                    if b:
                        fit = room_fit61(g, b, parts, options[rule] if options else None)
                        if fit:
                            passing[rule] = fit
                    else:
                        groups, features, labels = parts
                        for f, (table, support) in options[rule].items():
                            if f[0] == -1:
                                target = [c[f[1]] for c in labels]
                            elif f in features and all(support[v] >= 2 for v in features[f]):
                                target = [table[v] for v in features[f]]
                            else:
                                continue
                            out = [r[:] for r in g]
                            for cells, x in zip(groups, target, strict=True):
                                if x is None or x == -1:
                                    continue
                                for i, j in cells:
                                    out[i][j] = x
                            yield 3, "room-" + label + "-" + str(f), out
            if not passing:
                return
            options = passing

    return _Namespace(regions61=regions61)


_m_regions61 = _init_regions61()
del _init_regions61


def _init_final61():
    """R60 with conservative pixel and connected-region induction when there is no proposal."""

    previous = _m_final60.build
    induce61 = _m_pixels61.induce61
    find60 = _m_proof60.find60
    regions61 = _m_regions61.regions61

    def refine61(state):
        text, rule = find60(state)
        if text or rule != "unresolved":
            return text, rule
        return find60(state, 0.052, (induce61, regions61))

    def build(rule):
        class LocalRules61(previous(rule)):
            def proof60(self, state):
                return refine61(state)

        return LocalRules61

    return _Namespace(build=build)


_m_final61 = _init_final61()
del _init_final61

build = _m_final61.build
