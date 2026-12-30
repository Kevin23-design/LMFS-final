"""Spatial transformations and grid rule validation."""

from types import SimpleNamespace as _Namespace
from .review import _m_canvas17
from .candidates import _m_grid14
from .routing import _m_guard35
from .verification import _m_menu20
from .review import _m_routing17
from . import core as _m_student_agent


def _init_lattice25():
    """Small, bounded, model-invoked grid operations. Parameters come only from current demonstrations."""

    from collections import Counter

    shape = _m_grid14.shape

    def transpose(m):
        return [list(row) for row in zip(*m, strict=True)]

    def histogram(m):
        return Counter(x for row in m for x in row)

    def border(m):
        h, w = shape(m)
        counts = Counter(
            x
            for i, row in enumerate(m)
            for j, x in enumerate(row)
            if i in (0, h - 1) or j in (0, w - 1)
        )
        return counts.most_common(1)[0][0]

    def background(m, method):
        if method == "black":
            return 0
        if method == "edge":
            return border(m)
        return histogram(m).most_common(1)[0][0]

    def consistent(predictions):
        if (
            not predictions
            or predictions[0] is None
            or any(x != predictions[0] for x in predictions)
        ):
            return None
        return predictions[0]

    def palette(demos, test):
        """Fit an exact local colour correspondence. An unseen feature abstains."""
        known = {}
        for features, out in demos:
            if not features or shape(features) != shape(out):
                return None
            for row, values in zip(features, out, strict=True):
                for descriptor, color in zip(row, values, strict=True):
                    if known.setdefault(descriptor, color) != color:
                        return None
        if not test or any(x not in known for row in test for x in row):
            return None
        return [[known[x] for x in row] for row in test]

    def panels(m, nrows, ncols, gap):
        h, w = shape(m)
        r, a = divmod(h - (nrows - 1) * gap, nrows)
        c, b = divmod(w - (ncols - 1) * gap, ncols)
        if a or b or min(r, c) < 1:
            return None
        rows = [i * (r + gap) for i in range(nrows)]
        cols = [i * (c + gap) for i in range(ncols)]
        if gap:
            if any(len(set(m[top + r])) > 1 for top in rows[:-1]):
                return None
            if any(len({line[left + c] for line in m}) > 1 for left in cols[:-1]):
                return None
        return [
            [tuple(m[top + i][left + j] for top in rows for left in cols) for j in range(c)]
            for i in range(r)
        ]

    def overlay(pairs, query):
        allowed = None
        for a, b in pairs:
            h, w = shape(a)
            r, c = shape(b)
            valid = set()
            for gap in (0, 1):
                dh, x = divmod(h + gap, r + gap)
                dw, y = divmod(w + gap, c + gap)
                if not x and not y and 2 <= dh * dw <= 6:
                    valid.add((dh, dw, gap))
            allowed = valid if allowed is None else allowed & valid
        candidates = []
        for spec in sorted(allowed or ()):
            blocks = [panels(a, *spec) for a, b in pairs]
            last = panels(query, *spec)
            if any(x is None for x in blocks) or not last:
                continue
            for mode in ("binary", "literal", "count", "first", "last"):

                def features(matrix, rule=mode):
                    def reduce(group):
                        if rule == "literal":
                            return group
                        if rule == "binary":
                            return tuple(bool(v) for v in group)
                        if rule == "count":
                            return sum(bool(v) for v in group)
                        if rule == "last":
                            group = group[::-1]
                        return next((v for v in group if v), 0)

                    return [[reduce(g) for g in row] for row in matrix]

                pred = palette(
                    [(features(block), p[1]) for block, p in zip(blocks, pairs, strict=True)],
                    features(last),
                )
                if pred:
                    candidates.append(pred)
                if mode in ("first", "last") and all(
                    features(b) == p[1] for b, p in zip(blocks, pairs, strict=True)
                ):
                    candidates.append(features(last))
        return consistent(candidates)

    def collapse(m, method):
        def simplify(rows):
            if method == "runs":
                return [row for i, row in enumerate(rows) if not i or row != rows[i - 1]]
            if method == "blank":
                return [row for row in rows if any(row)]
            return [row for row in rows if len(set(row)) > 1]

        s = simplify(m)
        if not s:
            return None
        r = simplify(transpose(s))
        return transpose(r) if r else None

    def bounds(cells):
        ys = [i for i, j in cells]
        xs = [j for i, j in cells]
        return min(ys), max(ys), min(xs), max(xs)

    def crop(m, points, inner=False):
        if not points:
            return None
        y, Y, x, X = bounds(points)
        t = int(inner)
        if y + t > Y - t or x + t > X - t:
            return None
        return [row[x + t : X + 1 - t] for row in m[y + t : Y + 1 - t]]

    def pieces(m, bg, diagonal=False, mono=False):
        h, w = shape(m)
        seen = set()
        offsets = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        if diagonal:
            offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        parts = []
        for i, row in enumerate(m):
            for j, ink in enumerate(row):
                if ink == bg or (i, j) in seen:
                    continue
                cells = [(i, j)]
                seen.add((i, j))
                for x, y in cells:
                    for a, b in offsets:
                        r, c = x + a, y + b
                        if (
                            0 <= r < h
                            and 0 <= c < w
                            and (r, c) not in seen
                            and m[r][c] != bg
                            and (not mono or m[r][c] == ink)
                        ):
                            cells.append((r, c))
                            seen.add((r, c))
                parts.append(cells)
        return parts

    def fragment(m, kind, selector):
        bg = background(m, "common" if kind == "modal" else "black")
        if kind == "color":
            groups = {}
            for i, row in enumerate(m):
                for j, v in enumerate(row):
                    if v != bg:
                        groups.setdefault(v, []).append((i, j))
            comps = list(groups.values())
        else:
            comps = pieces(m, bg, kind == "diagonal", kind == "mono")
        if not comps:
            return None
        if selector == "all":
            return crop(m, [p for c in comps for p in c])

        def key(c):
            if selector == "unique":
                return len({m[i][j] for i, j in c})
            if selector == "small":
                return -len(c)
            if selector == "large":
                return len(c)
            top, bottom, left, right = bounds(c)
            return (bottom - top + 1) * (right - left + 1)

        if selector == "inside":
            outputs = []
            for c in comps:
                a, b, x, y = bounds(c)
                if b - a < 2 or y - x < 2:
                    continue
                edge = {
                    (i, j)
                    for i in range(a, b + 1)
                    for j in range(x, y + 1)
                    if i in (a, b) or j in (x, y)
                }
                if edge <= set(c):
                    outputs.append(crop(m, c, True))
            return consistent(outputs)
        best = max(key(c) for c in comps)
        return consistent([crop(m, c) for c in comps if key(c) == best])

    def repeat_verified(fn, params, pairs, query):
        result = []
        for args in params:
            if all(fn(a, *args) == b for a, b in pairs):
                guess = fn(query, *args)
                if guess:
                    result.append(guess)
        return consistent(result)

    def extract(pairs, query):
        params = [
            (k, t)
            for k in ("plain", "modal", "color", "diagonal", "mono")
            for t in ("large", "small", "unique", "area", "inside", "all")
        ]
        return repeat_verified(fragment, params, pairs, query)

    def mirror(m, r, c, mode):
        h, w = shape(m)
        if h * r > 30 or w * c > 30:
            return None
        ans = []
        for i in range(r * h):
            row = []
            for j in range(c * w):
                y, x = i % h, j % w
                if mode == "tile":
                    if (i // h) % 2:
                        y = h - y - 1
                    if (j // w) % 2:
                        x = w - x - 1
                if mode == "turn" and (i // h + j // w) % 2:
                    y, x = h - 1 - y, w - 1 - x
                if mode == "zoom":
                    y, x = i // r, j // c
                row.append(m[y][x])
            ans.append(row)
        return ans

    def expand(pairs, query):
        ratios = set()
        for a, b in pairs:
            h, w = shape(a)
            r, c = shape(b)
            if r % h or c % w:
                return None
            ratios.add((r // h, c // w))
        if len(ratios) != 1:
            return None
        r, c = ratios.pop()
        return repeat_verified(
            mirror, [(r, c, v) for v in ("tile", "turn", "zoom", "repeat")], pairs, query
        )

    def reduction(pairs, query):
        return repeat_verified(
            collapse, [(x,) for x in ("runs", "blank", "constant")], pairs, query
        )

    return _Namespace(
        Counter=Counter,
        background=background,
        border=border,
        bounds=bounds,
        collapse=collapse,
        consistent=consistent,
        crop=crop,
        expand=expand,
        extract=extract,
        fragment=fragment,
        histogram=histogram,
        mirror=mirror,
        overlay=overlay,
        palette=palette,
        panels=panels,
        pieces=pieces,
        reduction=reduction,
        repeat_verified=repeat_verified,
        shape=shape,
        transpose=transpose,
    )


_m_lattice25 = _init_lattice25()
del _init_lattice25


def _init_axis41():
    """Dimension-conditioned line reductions and transformations validated on all demos."""

    from collections import Counter

    shape = _m_grid14.shape
    symmetry = _m_guard35.symmetry
    consistent = _m_lattice25.consistent
    transpose = _m_lattice25.transpose

    def mode41(row):
        count = Counter(row)
        best = max(count.values())
        winning = [v for v, n in count.items() if n == best]
        if len(winning) == 1:
            return winning[0]
        return None

    def diagonal41(a, d):
        return [row[d * i if d == 1 else -1 - i] for i, row in enumerate(a) if i < len(row)]

    def axis(a, how, transpose_first):
        matrix = transpose(a) if transpose_first else a
        if how == "diagonal":
            return diagonal41(matrix, 1)
        if how == "other":
            return diagonal41(matrix, -1)
        if how == "first":
            return matrix[0]
        if how == "last":
            return matrix[-1]
        if how == "middle":
            return matrix[len(matrix) // 2] if len(matrix) % 2 else None
        if how == "colors":
            return list(dict.fromkeys(v for row in matrix for v in row if v))
        if how == "foreground":
            return [v for row in matrix for v in row if v]
        if how == "leading":
            return [next((v for v in row if v), 0) for row in matrix]
        if how == "trailing":
            return [next((v for v in row[::-1] if v), 0) for row in matrix]
        op = {
            "max": max,
            "min": min,
            "sum": sum,
            "mode": mode41,
            "filled": lambda row: sum(bool(v) for v in row),
            "distinct": lambda row: len(set(row)),
        }[how]
        return [op(row) for row in matrix]

    def line(pairs, query):
        results = []
        for orient in (False, True):
            goals = [transpose(b) if orient else b for a, b in pairs]
            if not all(len(b) == 1 for b in goals):
                continue
            for how in (
                "diagonal",
                "other",
                "first",
                "last",
                "middle",
                "colors",
                "foreground",
                "leading",
                "trailing",
                "max",
                "min",
                "sum",
                "mode",
                "filled",
                "distinct",
            ):
                for turn in (False, True):
                    trial = [axis(a, how, turn) for a, b in pairs]
                    if not all(trial):
                        continue
                    for backward in (False, True):
                        d = -1 if backward else 1
                        if all(v[::d] == g[0] for v, g in zip(trial, goals, strict=True)):
                            values = axis(query, how, turn)
                            if values:
                                pred = [values[::d]]
                                results.append(transpose(pred) if orient else pred)
        return consistent(results)

    def arrangement(m, tag):
        if tag == "order":
            return [sorted(row) for row in m]
        if tag == "reverse":
            return [sorted(row, reverse=True) for row in m]
        if tag == "inside":
            return [sorted(row, key=lambda v: not bool(v)) for row in m]
        if tag == "reflect":
            return [row[::-1] if i % 2 else row[:] for i, row in enumerate(m)]
        if tag == "highest":
            return [[max(row)] * len(row) for row in m]
        if tag == "dominant":
            return [[mode41(row)] * len(row) for row in m]
        if tag == "weight":
            return sorted(m, key=lambda row: sum(bool(x) for x in row))
        if tag == "mirror":
            return [row + row[::-1] for row in m]
        if tag == "repeat":
            return [row + row for row in m]
        if tag == "doubled":
            return [row for row in m for _ in range(2)]
        if tag == "duplicate":
            return [row for row in m for _ in range(max(1, sum(bool(x) for x in row)))]
        return [row[i % len(row) :] + row[: i % len(row)] for i, row in enumerate(m)]

    def arrange(pairs, query):
        results = []
        for how in (
            "order",
            "reverse",
            "inside",
            "reflect",
            "highest",
            "dominant",
            "weight",
            "shift",
            "mirror",
            "repeat",
            "doubled",
            "duplicate",
        ):
            for turn in (False, True):

                def apply(a, how=how, turn=turn):
                    return (
                        transpose(arrangement(transpose(a), how)) if turn else arrangement(a, how)
                    )

                if all(apply(a) == b for a, b in pairs):
                    results.append(apply(query))
        return consistent(results)

    def repair(a, ink, direction):
        reflected = symmetry(a, direction)
        if shape(reflected) != shape(a):
            return None
        return [
            [reflected[i][j] if x == ink else x for j, x in enumerate(row)]
            for i, row in enumerate(a)
        ]

    def reflect(pairs, query):
        if any(shape(a) != shape(b) for a, b in pairs):
            return None
        changed = {
            v
            for a, b in pairs
            for i, row in enumerate(a)
            for j, v in enumerate(row)
            if v != b[i][j]
        }
        if len(changed) != 1:
            return None
        ink = changed.pop()
        if not any(ink in row for row in query):
            return None
        results = []
        for direction in range(1, 8):
            if all(
                a != b and repair(a, ink, direction) == b and symmetry(b, direction) == b
                for a, b in pairs
            ):
                value = repair(query, ink, direction)
                if value and value != query and symmetry(value, direction) == value:
                    results.append(value)
        return consistent(results)

    return _Namespace(
        Counter=Counter,
        arrange=arrange,
        arrangement=arrangement,
        axis=axis,
        consistent=consistent,
        diagonal41=diagonal41,
        line=line,
        mode41=mode41,
        reflect=reflect,
        repair=repair,
        shape=shape,
        symmetry=symmetry,
        transpose=transpose,
    )


_m_axis41 = _init_axis41()
del _init_axis41


def _init_lines41():
    """Learn color propagation from orthogonal, diagonal and periodic patterns."""

    shape = _m_grid14.shape
    consistent = _m_lattice25.consistent
    palette = _m_lattice25.palette

    def nearest(a, di, dj):
        h, w = shape(a)
        seen = [[0] * w for _ in a]
        for i in range(h - 1, -1, -1) if di > 0 else range(h):
            for j in range(w - 1, -1, -1) if dj > 0 else range(w):
                y, x = i + di, j + dj
                if 0 <= y < h and 0 <= x < w:
                    seen[i][j] = a[y][x] or seen[y][x]
        return seen

    def axes(a, diagonal):
        ds = (
            ((1, 1), (-1, -1), (1, -1), (-1, 1)) if diagonal else ((1, 0), (-1, 0), (0, 1), (0, -1))
        )
        maps = [nearest(a, *d) for d in ds]
        return [
            [(v, *(t[i][j] for t in maps)) for j, v in enumerate(row)] for i, row in enumerate(a)
        ]

    def ray_features(rows, mode):
        def pair(a, b):
            return a or b if a == b or not a or not b else -1

        def attr(v, u, d, l, r):
            if v:
                return (v,)
            if mode == "cross":
                return (v, pair(u, d), pair(l, r))
            if mode == "active":
                return (v, bool(u or d), bool(l or r))
            if mode == "frame":
                return (v, int(bool(u)) + int(bool(d)), int(bool(l)) + int(bool(r)))
            if mode == "equal":
                return (v, bool(u and u == d), bool(l and l == r))
            return (v, bool(u), bool(d), bool(l), bool(r))

        return [[attr(*cell) for cell in row] for row in rows]

    def rays(pairs, query):
        if not all(shape(a) == shape(b) for a, b in pairs):
            return None
        partial = []
        for diag in (False, True):
            signals = [axes(a, diag) for a, b in pairs] + [axes(query, diag)]
            for mode in ("cross", "active", "frame", "equal", "direction"):
                data = [ray_features(m, mode) for m in signals]
                fit = palette(
                    [(x, b) for x, (_, b) in zip(data[:-1], pairs, strict=True)], data[-1]
                )
                if fit:
                    partial.append(fit)
        return consistent(partial)

    def cycle(a, axis):
        h, w = shape(a)
        ysize, xsize = (h, w) if axis == 0 else (w, h)
        rows = a if axis == 0 else list(zip(*a, strict=True))
        for period in range(1, ysize // 2 + 1):
            template = [[0] * xsize for i in range(period)]
            bad = False
            for i, row in enumerate(rows):
                for j, v in enumerate(row):
                    if v:
                        if template[i % period][j] not in (0, v):
                            bad = True
                            break
                        template[i % period][j] = v
                if bad:
                    break
            if not bad:
                out = [template[i % period][:] for i in range(ysize)]
                return out if axis == 0 else [list(r) for r in zip(*out, strict=True)]
        return None

    def restore(pairs, query):
        results = []
        for axis in (0, 1):
            if all(cycle(a, axis) == b for a, b in pairs):
                results.append(cycle(query, axis))
        return consistent(results)

    return _Namespace(
        axes=axes,
        consistent=consistent,
        cycle=cycle,
        nearest=nearest,
        palette=palette,
        ray_features=ray_features,
        rays=rays,
        restore=restore,
        shape=shape,
    )


_m_lines41 = _init_lines41()
del _init_lines41


def _init_scale41():
    "Infer how a cell expands into a block, or how a block contracts to a cell.\nInfer parameters from this question only. A missing or disputed rule abstains.\n"

    from collections import Counter

    shape = _m_grid14.shape
    consistent = _m_lattice25.consistent
    palette = _m_lattice25.palette
    transpose = _m_lattice25.transpose

    def factor(a, b, gap):
        h, w = shape(a)
        y, x = shape(b)
        r, i = divmod(h + gap, y)
        c, j = divmod(w + gap, x)
        if i or j or min(r, c) <= gap or r * c < 2:
            return None
        return (r - gap, c - gap, gap)

    def blocks(a, scale):
        h, w = shape(a)
        r, c, gap = scale
        if (h + gap) % (r + gap) or (w + gap) % (c + gap):
            return None
        if gap:
            if any(len(set(a[i])) != 1 for i in range(r, h, r + 1)):
                return None
            if any(len({line[j] for line in a}) != 1 for j in range(c, w, c + 1)):
                return None
        return [
            [tuple(v for row in a[i : i + r] for v in row[j : j + c]) for j in range(0, w, c + gap)]
            for i in range(0, h, r + gap)
        ]

    def reduce_cell(values, mode):
        counts = Counter(values)
        if mode == "present":
            return int(any(values))
        if mode == "amount":
            return sum(bool(x) for x in values)
        if mode == "distinct":
            return len(counts)
        if mode == "solid":
            return int(len(counts) == 1)
        if mode in ("ink", "rareink"):
            counts.pop(0, None)
            if not counts:
                return 0
        freq = (min if mode in ("rare", "rareink") else max)(counts.values())
        colors = [color for color, n in counts.items() if n == freq]
        return colors[0] if len(colors) == 1 else None

    def compress(pairs, query):
        guesses = []
        for gap in (0, 1):
            ratios = {factor(a, b, gap) for a, b in pairs}
            if len(ratios) != 1 or None in ratios:
                continue
            scale = ratios.pop()
            if scale[:2] == (1, 1):
                continue
            groups = [blocks(a, scale) for a, b in pairs] + [blocks(query, scale)]
            if not all(groups):
                continue
            outputs = [b for a, b in pairs]
            for mode in (
                "ink",
                "major",
                "rare",
                "rareink",
                "present",
                "amount",
                "distinct",
                "solid",
            ):
                transformed = [
                    [[reduce_cell(cell, mode) for cell in row] for row in group] for group in groups
                ]
                if any(None in row for grid in transformed for row in grid):
                    continue
                if transformed[:-1] == outputs:
                    guesses.append(transformed[-1])
                else:
                    result = palette(
                        list(zip(transformed[:-1], outputs, strict=True)), transformed[-1]
                    )
                    if result:
                        guesses.append(result)
        return consistent(guesses)

    def render(grid, r, c, tiles):
        h, w = shape(grid)
        if h * r > 30 or w * c > 30 or any(x not in tiles for row in grid for x in row):
            return None
        return [
            [tiles[grid[i // r][j // c]][(i % r) * c + j % c] for j in range(c * w)]
            for i in range(r * h)
        ]

    def stencil(pairs, query):
        scales = {factor(b, a, 0) for a, b in pairs}
        if None in scales or len(scales) != 1:
            return None
        scale = scales.pop()
        r, c, _ = scale
        patterns = {}
        disagreements = set()
        for a, b in pairs:
            regions = blocks(b, scale)
            for row, tiles in zip(a, regions, strict=True):
                for value, tile in zip(row, tiles, strict=True):
                    if patterns.setdefault(value, tile) != tile:
                        disagreements.add(value)
        if disagreements:
            return None
        result = render(query, r, c, patterns)
        if result:
            return result
        ink = {v: t for v, t in patterns.items() if v}
        if len(ink) < 2:
            return None
        fill = {}
        for index in range(r * c):
            values = {tile[index] for tile in ink.values()}
            if len(values) == 1:
                fill[index] = values.pop()
            elif all(tile[index] == v for v, tile in ink.items()):
                fill[index] = None
            else:
                return None
        for v in {x for row in query for x in row if x} - patterns.keys():
            patterns[v] = tuple(v if x is None else x for x in fill.values())
        return render(query, r, c, patterns)

    def product(a, mode):
        h, w = shape(a)
        if h * h > 30 or w * w > 30:
            return None

        def cell(x, y):
            if mode == 0:
                return y if x else 0
            if mode == 1:
                return x if y else 0
            if mode == 2:
                return y if not x else 0
            return x if not y else 0

        return [
            [cell(a[i // h][j // w], a[i % h][j % w]) for j in range(w * w)] for i in range(h * h)
        ]

    def mosaic(pairs, query):
        predictions = []
        for mode in range(4):
            if all(product(a, mode) == b for a, b in pairs):
                guess = product(query, mode)
                if guess:
                    predictions.append(guess)
        tile = stencil(pairs, query)
        if tile:
            predictions.append(tile)
        return consistent(predictions)

    def bars(a, order, kind, rotate):
        counts = Counter(v for row in a for v in row if v)
        if not counts or max(counts.values()) > 30:
            return None
        names = list(counts)
        if order == "color":
            names.sort()
        elif order == "most":
            names.sort(key=lambda x: (-counts[x], x))
        elif order == "least":
            names.sort(key=lambda x: (counts[x], x))
        if kind == "tally":
            out = [[x] * counts[x] + [0] * (max(counts.values()) - counts[x]) for x in names]
        elif kind == "sequence":
            out = [[x for x in names for _ in range(counts[x])]]
        elif kind == "colors":
            out = [names]
        else:
            out = [[names[0]]]
        return (out, transpose(out), out[::-1], transpose([row[::-1] for row in out]))[rotate]

    def histogram(pairs, query):
        results = []
        for order in ("color", "most", "least", "scan"):
            for kind in ("tally", "sequence", "colors", "winner"):
                for rotate in range(4):
                    if all(bars(a, order, kind, rotate) == b for a, b in pairs):
                        results.append(bars(query, order, kind, rotate))
        return consistent(results)

    return _Namespace(
        Counter=Counter,
        bars=bars,
        blocks=blocks,
        compress=compress,
        consistent=consistent,
        factor=factor,
        histogram=histogram,
        mosaic=mosaic,
        palette=palette,
        product=product,
        reduce_cell=reduce_cell,
        render=render,
        shape=shape,
        stencil=stencil,
        transpose=transpose,
    )


_m_scale41 = _init_scale41()
del _init_scale41


def _init_relations25():
    """Parameterize only the model's requested geometric relation on the given examples."""

    import itertools

    operate = _m_canvas17.operate
    bounds = _m_lattice25.bounds
    consistent = _m_lattice25.consistent
    palette = _m_lattice25.palette
    pieces = _m_lattice25.pieces
    shape = _m_lattice25.shape
    transpose = _m_lattice25.transpose

    def oriented(pairs, query):
        results = []
        for k in "ABCDEFGH":

            def turn(a, command=k):
                return a if command == "H" else operate(command, a, ())

            if not all(shape(turn(a)) == shape(b) for a, b in pairs):
                continue
            if all(turn(a) == b for a, b in pairs):
                results.append(turn(query))
            pred = palette([(turn(a), b) for a, b in pairs], turn(query))
            if pred:
                results.append(pred)
        return consistent(results)

    def pack(m, axis, reverse):
        rows = transpose(m) if axis else m
        result = []
        for row in rows:
            values = [v for v in row if v]
            blanks = [0] * (len(row) - len(values))
            result.append(blanks + values if reverse else values + blanks)
        return transpose(result) if axis else result

    def translated(m, dy, dx, wrap):
        h, w = shape(m)
        if not wrap and (abs(dx) >= w or abs(dy) >= h):
            return None
        return [
            [
                m[(i - dy) % h][(j - dx) % w] if wrap or 0 <= i - dy < h and 0 <= j - dx < w else 0
                for j in range(w)
            ]
            for i in range(h)
        ]

    def motion(pairs, query):
        if any(shape(a) != shape(b) for a, b in pairs):
            return None
        result = []
        for axis in (False, True):
            for reverse in (False, True):
                if all(pack(a, axis, reverse) == b for a, b in pairs):
                    result.append(pack(query, axis, reverse))
        for d in range(1, 5):
            for y, x in [
                (0, d),
                (0, -d),
                (d, 0),
                (-d, 0),
                (d, d),
                (-d, -d),
                (d, -d),
                (-d, d),
            ]:
                for wrap in (False, True):
                    if all(translated(a, y, x, wrap) == b for a, b in pairs):
                        result.append(translated(query, y, x, wrap))
        return consistent(result)

    def mapped(pairs, query, transform, parameters):
        answers = []
        for argument in parameters:
            derived = [(transform(a, argument), b) for a, b in pairs]
            test = transform(query, argument)
            if not test or any(not m for m, _ in derived):
                continue
            value = palette(derived, test)
            if value:
                answers.append(value)
        return consistent(answers)

    def cavity(m, diagonal):
        h, w = shape(m)
        flags = [[False] * w for _ in range(h)]
        mask = [[int(x == 0) for x in row] for row in m]
        for cells in pieces(mask, 0, diagonal):
            if all(i not in (0, h - 1) and j not in (0, w - 1) for i, j in cells):
                for i, j in cells:
                    flags[i][j] = True
        return [[(x, flags[i][j]) for j, x in enumerate(row)] for i, row in enumerate(m)]

    def holes(pairs, query):
        return mapped(pairs, query, cavity, (False, True))

    def objects(pairs, query):
        if any(shape(a) != shape(b) for a, b in pairs):
            return None
        result = []
        # This operation affects foreground pixels only.
        if any(
            any(
                u == 0 and v != 0
                for ar, br in zip(a, b, strict=True)
                for u, v in zip(ar, br, strict=True)
            )
            for a, b in pairs
        ):
            return None
        for mono, diag in ((False, False), (False, True), (True, False)):
            # Derive all local statistics in a single pass per matrix.
            blocks = [pieces(a, 0, diag, mono) for a, b in pairs] + [pieces(query, 0, diag, mono)]
            stats = []
            for a, groups in zip([a for a, b in pairs] + [query], blocks, strict=True):
                h, w = shape(a)
                sizes = [len(g) for g in groups]
                smallest = min(sizes, default=0)
                largest = max(sizes, default=0)
                cells = []
                for g in groups:
                    y, Y, x, X = bounds(g)
                    signals = (
                        int(y == 0 or Y == h - 1 or x == 0 or X == w - 1),
                        len(g),
                        len(g) == 1,
                        len(g) == smallest,
                        len(g) == largest,
                        y - Y == x - X,
                        len(g) == (1 + Y - y) * (1 + X - x),
                    )
                    cells.extend((i, j, a[i][j], signals) for i, j in g)
                stats.append(cells)
            for keep in (False, True):
                for column in range(7):
                    known = {}
                    ok = True
                    for cells, (a, b) in zip(stats[:-1], pairs, strict=True):
                        for i, j, v, flags in cells:
                            key = (v if keep else 1, flags[column])
                            if known.setdefault(key, b[i][j]) != b[i][j]:
                                ok = False
                                break
                        if not ok:
                            break
                    if not ok:
                        continue
                    out = [[0] * len(row) for row in query]
                    for i, j, v, flags in stats[-1]:
                        key = (v if keep else 1, flags[column])
                        if key not in known:
                            break
                        out[i][j] = known[key]
                    else:
                        result.append(out)
        return consistent(result)

    def local_features(m, rule):
        h, w = shape(m)

        def cell(i, j, v):
            nearby = [
                m[x][y] if 0 <= x < h and 0 <= y < w else 0
                for x, y in (
                    (i - 1, j),
                    (i, j + 1),
                    (i + 1, j),
                    (i, j - 1),
                    (i - 1, j - 1),
                    (i - 1, j + 1),
                    (i + 1, j - 1),
                    (i + 1, j + 1),
                )
            ]
            neighborhood = nearby[:4] if rule[-1] == "4" else nearby
            pos = sum(bool(x) for x in neighborhood)
            if rule.startswith("same"):
                return v, neighborhood.count(v)
            if rule.startswith("any"):
                return v, pos > 0
            if rule.startswith("count"):
                return v, pos
            if rule.startswith("pattern"):
                return v, tuple(bool(x) for x in neighborhood)
            return v, tuple(neighborhood)

        return [[cell(i, j, v) for j, v in enumerate(row)] for i, row in enumerate(m)]

    def local(pairs, query):
        return mapped(
            pairs,
            query,
            local_features,
            [k + d for k in ("same", "any", "count", "pattern", "full") for d in ("4", "8")],
        )

    def connect(m, rule):
        axis, mode = rule
        h, w = shape(m)
        added = [[set() for v in row] for row in m]
        for dy, dx in {
            "h": [(0, 1)],
            "v": [(1, 0)],
            "both": [(0, 1), (1, 0)],
            "diag": [(1, 1), (1, -1)],
        }[axis]:
            for i in range(h):
                for j in range(w):
                    if 0 <= i - dy < h and 0 <= j - dx < w:
                        continue
                    line = []
                    a, b = i, j
                    while 0 <= a < h and 0 <= b < w:
                        line.append((a, b))
                        a += dy
                        b += dx
                    marks = [(k, m[y][x]) for k, (y, x) in enumerate(line) if m[y][x]]
                    if not marks:
                        continue
                    inks = {v for _, v in marks}
                    if mode == "extend" and len(inks) == 1:
                        for y, x in line:
                            if not m[y][x]:
                                added[y][x].update(inks)
                    if mode == "between":
                        for (a, v), (b, u) in itertools.pairwise(marks):
                            if v == u:
                                for y, x in line[a + 1 : b]:
                                    added[y][x].add(v)
        return [
            [(v, tuple(sorted(added[i][j]))) for j, v in enumerate(row)] for i, row in enumerate(m)
        ]

    def lines(pairs, query):
        if not all(shape(a) == shape(b) for a, b in pairs):
            return None
        results = []
        for axis in ("h", "v", "both", "diag"):
            for mode in ("between", "extend"):
                given = [(connect(a, (axis, mode)), b) for a, b in pairs]
                test = connect(query, (axis, mode))

                def restore(flags):
                    if any(len(t) > 1 for row in flags for v, t in row):
                        return None
                    return [[t[0] if t else v for v, t in row] for row in flags]

                if all(restore(flags) == b for flags, b in given):
                    results.append(restore(test))
                inferred = palette(given, test)
                if inferred:
                    results.append(inferred)
        return consistent(results)

    return _Namespace(
        bounds=bounds,
        cavity=cavity,
        connect=connect,
        consistent=consistent,
        holes=holes,
        itertools=itertools,
        lines=lines,
        local=local,
        local_features=local_features,
        mapped=mapped,
        motion=motion,
        objects=objects,
        operate=operate,
        oriented=oriented,
        pack=pack,
        palette=palette,
        pieces=pieces,
        shape=shape,
        translated=translated,
        transpose=transpose,
    )


_m_relations25 = _init_relations25()
del _init_relations25


def _init_shapes25():
    """Geometric operations with symbol-independent foreground colours."""

    from collections import Counter

    operate = _m_canvas17.operate
    bounds = _m_lattice25.bounds
    consistent = _m_lattice25.consistent
    crop = _m_lattice25.crop
    pieces = _m_lattice25.pieces
    shape = _m_lattice25.shape
    transpose = _m_lattice25.transpose

    def relative(groups, m):
        boxes = [bounds(g) for g in groups]
        topology = [
            tuple(sorted((i - y, j - x) for i, j in g))
            for g, (y, _, x, _) in zip(groups, boxes, strict=True)
        ]
        frequency = Counter(topology)
        counts = [0] * 10
        for row in m:
            for x in row:
                counts[x] += 1
        seq = []
        for g, (a, b, x, y), outline in zip(groups, boxes, topology, strict=True):
            h = b - a + 1
            w = y - x + 1
            seq.append(
                (
                    a,
                    -b,
                    x,
                    -y,
                    len(g),
                    len(g) == h * w,
                    h > w,
                    w > h,
                    h == w,
                    frequency[outline],
                    counts[m[g[0][0]][g[0][1]]],
                    len(g) == 1,
                    len({m[i][j] for i, j in g}),
                    a == 0 or x == 0 or b == len(m) - 1 or y == len(m[0]) - 1,
                )
            )
        if not seq:
            return []
        extreme = [(min(col), max(col)) for col in zip(*seq, strict=True)]
        return [
            tuple(value == mark for value, ends in zip(row, extreme, strict=True) for mark in ends)
            for row in seq
        ]

    def component(m, mode):
        parts = pieces(m, 0, diagonal=mode == "diag", mono=mode != "multi")
        if not parts:
            return {}
        flags = relative(parts, m)
        outputs = {}
        for index in range(len(flags[0])):
            ids = tuple(i for i, row in enumerate(flags) if row[index])
            outputs.setdefault(ids, []).append(index)
        return {
            key: ([p for i in ids for p in parts[i]], indices) for key, indices in outputs.items()
        }

    def select(pairs, query, mode):
        if mode == "mask" and any(shape(a) != shape(b) for a, b in pairs):
            return None
        guesses = []
        for rule in ("mono", "multi", "diag"):
            possible = None
            for a, b in pairs:
                compatible = set()
                for chosen, indices in component(a, rule).values():
                    if display(a, chosen, mode) == b:
                        compatible.update(indices)
                possible = compatible if possible is None else possible & compatible
                if not possible:
                    break
            if possible:
                for chosen, indices in component(query, rule).values():
                    if possible.intersection(indices):
                        guesses.append(display(query, chosen, mode))
        return consistent(guesses)

    def display(m, chosen, mode):
        if mode == "crop":
            return crop(m, chosen)
        if mode == "pixel":
            ink = {m[i][j] for i, j in chosen}
            return [[next(iter(ink))]] if len(ink) == 1 else None
        out = [[0] * len(row) for row in m]
        for i, j in chosen:
            out[i][j] = m[i][j]
        return out

    def filter_objects(pairs, query):
        return select(pairs, query, "mask")

    def extract_relative(pairs, query):
        return select(pairs, query, "crop")

    def pixel(pairs, query):
        return select(pairs, query, "pixel")

    def restore(m, k, region):
        if not any(any(row) for row in m):
            return None
        result = [row[:] for row in m]
        if region == "row":
            data = m if k == "A" else transpose(m)
            rows = []
            for row in data:
                counts = [row.count(x) for x in range(10)]
                if max(counts) * 2 <= len(row):
                    return None
                rows.append([counts.index(max(counts))] * len(row))
            return rows if k == "A" else transpose(rows)
        if region == "all":
            boxes = [(0, len(m) - 1, 0, len(m[0]) - 1)]
        elif region == "box":
            boxes = [bounds([(i, j) for i, row in enumerate(m) for j, v in enumerate(row) if v])]
        else:
            boxes = [bounds(g) for g in pieces(m, 0, True, True)]
        for a, b, x, y in boxes:
            tile = [row[x : y + 1] for row in m[a : b + 1]]
            mirrored = operate(k, tile, ())
            if shape(mirrored) != shape(tile):
                return None
            for i, row in enumerate(mirrored, a):
                for j, v in enumerate(row, x):
                    if v:
                        if result[i][j] not in (0, v):
                            return None
                        result[i][j] = v
        return result

    def symmetry(pairs, query):
        guesses = []
        for mode in ("row", "all", "box", "objects"):
            for k in "AB" if mode == "row" else "ABCFG":
                if all(restore(a, k, mode) == b for a, b in pairs):
                    guesses.append(restore(query, k, mode))
        return consistent(guesses)

    def boxmarks(m, layout, method):
        groups = pieces(m, 0, layout == "diagonal", True)
        if layout == "total":
            groups = [[p for g in groups for p in g]]
        if not groups or not groups[0]:
            return None
        result = {}
        for g in groups:
            a, b, x, y = bounds(g)
            v = m[g[0][0]][g[0][1]]
            for i in range(a, b + 1):
                for j in range(x, y + 1):
                    edge = i in (a, b) or j in (x, y)
                    center = abs(2 * i - a - b) <= 1 and abs(2 * j - x - y) <= 1
                    if (
                        m[i][j]
                        or not {
                            "all": True,
                            "inside": not edge,
                            "frame": edge,
                            "center": center,
                        }[method]
                    ):
                        continue
                    if result.setdefault((i, j), v) != v:
                        return None
        return result

    def decorate(m, marks, ink):
        if marks is None:
            return None
        out = [row[:] for row in m]
        for (i, j), v in marks.items():
            out[i][j] = ink or v
        return out

    def paint(pairs, query):
        ink = {
            v
            for a, b in pairs
            for i, row in enumerate(b)
            for j, v in enumerate(row)
            if v != a[i][j]
        }
        candidates = []
        for layout in ("plain", "diagonal", "total"):
            for method in ("all", "inside", "frame", "center"):
                marks = [boxmarks(a, layout, method) for a, _ in pairs]
                for color in [0, *ink] if len(ink) == 1 else [0]:
                    if all(
                        decorate(a, cells, color) == b
                        for (a, b), cells in zip(pairs, marks, strict=True)
                    ):
                        candidates.append(decorate(query, boxmarks(query, layout, method), color))
        return consistent(candidates)

    return _Namespace(
        Counter=Counter,
        bounds=bounds,
        boxmarks=boxmarks,
        component=component,
        consistent=consistent,
        crop=crop,
        decorate=decorate,
        display=display,
        extract_relative=extract_relative,
        filter_objects=filter_objects,
        operate=operate,
        paint=paint,
        pieces=pieces,
        pixel=pixel,
        relative=relative,
        restore=restore,
        select=select,
        shape=shape,
        symmetry=symmetry,
        transpose=transpose,
    )


_m_shapes25 = _init_shapes25()
del _init_shapes25


def _init_families25():
    """Two model proposals, each constrained by directly observable dimensions and colours."""

    import asyncio
    import json

    lattice25 = _m_lattice25
    relations25 = _m_relations25
    shapes25 = _m_shapes25
    matrices = _m_grid14.matrices
    shape = _m_grid14.shape
    outline = _m_menu20.outline
    finish = _m_routing17.finish
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    grid = _m_student_agent.grid
    rejected_equivalent = _m_student_agent.rejected_equivalent

    def clipped(pairs, query):
        return lattice25.extract(pairs, query) or shapes25.extract_relative(pairs, query)

    def filtered(pairs, query):
        return shapes25.filter_objects(pairs, query) or relations25.objects(pairs, query)

    OPTIONS = {
        "K": ("选出符合条件的物体颜色，输出一个像素", shapes25.pixel),
        "L": ("利用对称或行列规律补全图案", shapes25.symmetry),
        "M": ("在矩形框、中心或内部涂色", shapes25.paint),
        "A": ("整图旋转、翻转或按颜色统一替换", relations25.oriented),
        "B": ("整图平移或向一边堆积", relations25.motion),
        "C": ("填封闭空洞", relations25.holes),
        "D": ("按连通块的大小、形状、位置改色或删除", filtered),
        "E": ("根据邻居颜色或个数改变各格", relations25.local),
        "F": ("在点间连线或延长直线", relations25.lines),
        "G": ("分成几个等大面板逐格叠加或比较", lattice25.overlay),
        "H": ("截取某个物体、颜色或边框内部", clipped),
        "I": ("去除重复、空白或单色行列", lattice25.reduction),
        "J": ("将原图镜像拼接、平铺或放大", lattice25.expand),
        "X": ("均不符合", None),
    }

    def groups(a, b):
        h, w = shape(a)
        r, c = shape(b)
        modes = set()
        before = lattice25.histogram(a)
        after = lattice25.histogram(b)
        if (r, c) in ((h, w), (w, h)) and len(after) <= len(before):
            modes.add("A")
        if (r, c) == (h, w):
            if all(not k or v <= before[k] for k, v in after.items()):
                modes.add("B")
            if any(a[i][j] == 0 and b[i][j] != 0 for i in range(h) for j in range(w)):
                modes.update("CF")
                if all(not v or v == b[i][j] for i, row in enumerate(a) for j, v in enumerate(row)):
                    modes.add("M")
            elif after[0] >= before[0]:
                modes.add("D")
            if after.keys() <= before.keys():
                modes.add("L")
            modes.add("E")
        if r <= h and c <= w and after.keys() <= before.keys():
            modes.update("HI")
            if (r, c) == (1, 1):
                modes.add("K")
        if (r, c) != (h, w) and not r % h and not c % w and after.keys() == before.keys():
            modes.add("J")
        for gap in (0, 1):
            y, i = divmod(h + gap, r + gap)
            x, j = divmod(w + gap, c + gap)
            if not i and not j and 2 <= x * y <= 6:
                modes.add("G")
        return modes

    def available(pairs):
        choices = set.intersection(*(groups(a, b) for a, b in pairs)) if pairs else set()
        if all(shape(a) == shape(b) for a, b in pairs):
            choices.difference_update("HI")
        return sorted(choices)

    def messages(pairs, keys):
        examples = ["输入" + outline(a) + "\n输出" + outline(b) for a, b in pairs]
        given = "\n".join(sorted(examples, key=len)[:2])
        prompts = []
        for order in [keys, keys[::-1]] if len(keys) > 1 else [keys]:
            table = "\n".join(k + "." + OPTIONS[k][0] for k in [*order, "X"])
            prompts.append(
                "<|im_start|>user\n对照数字网格示例，选择最有可能的变换。0通常是背景。仅返回一个选项字母。\n"
                + given
                + "\n"
                + table
                + "<|im_end|>\n<|im_start|>assistant\n答案："
            )
        return prompts

    def validate(pairs, query, proposals):
        outputs = []
        for k in dict.fromkeys(proposals):
            if k == "X":
                continue
            candidate = OPTIONS[k][1](pairs, query)
            if candidate and grid(candidate):
                outputs.append(candidate)
        result = lattice25.consistent(outputs)
        return json.dumps(result, separators=(",", ":")) if result else ""

    async def ask(model, pairs, query, limit):
        loop = asyncio.get_running_loop()
        if loop.time() >= limit - 0.08:
            return [], ""
        keys = available(pairs)
        if not keys:
            return [], ""
        prompts = messages(pairs, keys)
        options = keys + ["X"]
        payload = {
            "model": model.model,
            "temperature": 0,
            "max_tokens": 3,
            "prompt": prompts,
            "structured_outputs": {"choice": options},
        }
        try:
            async with asyncio.timeout_at(limit - 0.035):
                response = await model.client.post("completions", json=payload)
                response.raise_for_status()
                entries = sorted(response.json()["choices"], key=lambda x: x["index"])
                if [r["index"] for r in entries] != list(range(len(prompts))):
                    return [], ""
                selected = [
                    r["text"].strip()
                    for r in entries
                    if r["finish_reason"] == "stop" and r["text"].strip() in options
                ]
                if loop.time() > limit - 0.035:
                    return selected, ""
                value = validate(pairs, query, selected)
                return selected, value if loop.time() < limit else ""
        except (*MODEL_ERRORS, RuntimeError, AttributeError, IndexError, RecursionError):
            return [], ""

    class Families:
        async def _predict_grid(self, state, limit):
            mats = matrices(state["prompt"])
            if len(mats) < 5 or sum(len(m) * len(m[0]) for m in mats) > 8000:
                return await super()._predict_grid(state, limit)
            pairs = list(zip(mats[:-1:2], mats[1:-1:2], strict=True))
            job = asyncio.create_task(ask(self.model, pairs, mats[-1], limit))
            try:
                value = await super()._predict_grid(state, limit)
                if value:
                    return value
                keys, candidate = await job
                self.record14["proposals25"] = keys
                if candidate and not rejected_equivalent(state, candidate):
                    self._grid_decision = (self.key(state), candidate)
                    self.record14["used25"] = True
                    return candidate
                return ""
            finally:
                await finish(job)

    return _Namespace(OPTIONS=OPTIONS, available=available)


_m_families25 = _init_families25()
del _init_families25


def _init_solve41():
    """Only answer when local transform families agree after matching every example."""

    import asyncio
    import json
    import time

    axis41 = _m_axis41
    lines41 = _m_lines41
    scale41 = _m_scale41
    OPTIONS = _m_families25.OPTIONS
    available = _m_families25.available
    matrices = _m_grid14.matrices
    shape = _m_grid14.shape
    grid = _m_student_agent.grid
    rejected_equivalent = _m_student_agent.rejected_equivalent

    def related_shapes(pairs):
        return [(shape(a), shape(b)) for a, b in pairs]

    def families(pairs, extended):
        for key in available(pairs):
            yield key, OPTIONS[key][1]
        if not extended:
            return
        sizes = related_shapes(pairs)
        if all(r == 1 or c == 1 for _, (r, c) in sizes):
            yield "line", axis41.line
        if all(h <= r and w <= c for (h, w), (r, c) in sizes):
            yield "arrange", axis41.arrange
        if all(a == b for a, b in sizes):
            yield "mirror", axis41.reflect
            yield "rays", lines41.rays
            yield "period", lines41.restore
        if all(h <= r and w <= c and (h, w) != (r, c) for (h, w), (r, c) in sizes):
            yield "stencil", scale41.mosaic
        if all(h >= r and w >= c and (h, w) != (r, c) for (h, w), (r, c) in sizes):
            yield "cell", scale41.compress
        if all(r == 1 or c == 1 or min(r, c) <= 9 for _, (r, c) in sizes):
            yield "bars", scale41.histogram

    def solve(state, extended=True, limit=0.16):
        end = time.monotonic() + limit
        mats = matrices(state["prompt"])
        if not 5 <= len(mats) <= 15 or sum(len(a) * len(a[0]) for a in mats) > 8000:
            return "", "skip"
        pairs = list(zip(mats[:-1:2], mats[1:-1:2], strict=True))
        if len({json.dumps(a) for a, b in pairs}) < 2:
            return "", "few"
        winner = None
        sources = []
        try:
            for label, method in families(pairs, extended):
                if time.monotonic() >= end:
                    return "", "budget"
                output = method(pairs, mats[-1])
                if not grid(output):
                    continue
                if winner is not None and output != winner:
                    return "", "conflict"
                winner = output
                sources.append(label)
            if extended and winner is not None:
                if winner == mats[-1] and all(a != b for a, b in pairs):
                    return "", "noop"
                if all(
                    k in {"D", "E", "L", "mirror", "bars", "line", "rays", "arrange"}
                    for k in sources
                ):
                    methods = dict(families(pairs, extended))
                    for label in sources:
                        if time.monotonic() >= end:
                            return "", "budget"
                        if all(
                            methods[label](pairs[:i] + pairs[i + 1 :], a) == b
                            for i, (a, b) in enumerate(pairs)
                        ):
                            break
                    else:
                        return "", "unstable"
        except (
            IndexError,
            KeyError,
            TypeError,
            ValueError,
            ArithmeticError,
            RecursionError,
        ):
            return "", "abstain"
        if winner is None or time.monotonic() >= end:
            return "", "unresolved"
        text = json.dumps(winner, separators=(",", ":"))
        if rejected_equivalent(state, text):
            return "", "rejected"
        return text, ",".join(sources)

    class Verification41:
        extended41 = True

        async def answer(self, state):
            if state.get("kind") != "arc" or state["remaining"] < 0.8:
                return await super().answer(state)
            start = time.monotonic()
            answer, origin = solve(state, self.extended41)
            self.record14["rule41"] = origin
            self.record14["cost41"] = round((time.monotonic() - start) * 1000, 2)
            if answer:
                return answer
            await asyncio.sleep(0)
            return await super().answer(
                dict(
                    state,
                    remaining=max(0.01, state["remaining"] - (time.monotonic() - start)),
                )
            )

    return _Namespace(Verification41=Verification41, solve=solve)


_m_solve41 = _init_solve41()
del _init_solve41
