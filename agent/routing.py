"""Per-game state and per-coroutine LoRA selection."""

from types import SimpleNamespace as _Namespace
from .candidates import _m_blocks17
from .programs import _m_countercase30
from .verification import _m_final23
from .candidates import _m_grid14
from .review import _m_numbers26
from .review import _m_recheck22
from .review import _m_routing17
from .review import _m_safety15
from . import core as _m_student_agent
from .review import _m_symbols22
from .turns import _m_trail_agent
from .verse import _m_verse14


def _init_history24():
    """Calibrate this game's model outputs. No dictionary or cross-game state."""

    import math

    signature = _m_trail_agent.signature

    def vectors(order, trace, previous, rounds):
        raw = {n: v for v, n, _ in trace["initial"]}
        support = trace["support"]
        fresh = trace["fresh"]
        features = {}
        for val, name, conf in order:
            total = math.log(0.35 + support[name])
            own = math.log(0.35 + fresh.get(name, 0))
            judge = raw[name] - total
            boost = val - raw[name] + 0.55 * total
            seen = sum(name in old for old in previous)
            positions = [entry.get(name) for entry in previous if name in entry]
            recency = previous[-1].get(name) if previous else None
            features[name] = (
                judge,
                boost * 3,
                total,
                own,
                int(conf == 0),
                min(2, conf),
                int(name in fresh),
                int(recency is not None),
                sum(1 / (1 + x) for x in positions) / (len(previous) or 1),
                seen / (len(previous) or 1),
                1 / (1 + recency) if recency is not None else 0,
                (total - own) * min(1, rounds / 16),
            )
        return features

    def store_order(order, trace):
        return {name: i for i, (_, name, _) in enumerate(order) if name in trace.get("fresh", {})}

    def product(features, weights):
        return sum(v * w for v, w in zip(features, weights, strict=True))

    class Calibration:
        mix24 = 0.0
        weights24 = ()

        async def hypotheses(self, state, topic, clues):
            key = (state["number"], state["prompt"], state["team"])
            seq = signature(state)
            old = getattr(self, "history24", None)
            past = []
            if (
                old
                and old[0] == key
                and old[1] + 2 == state["turn"]
                and len(seq) > len(old[2])
                and seq[: len(old[2])] == old[2]
            ):
                past = old[3]
            order = await super().hypotheses(state, topic, clues)
            if not order or not self.trace.get("initial"):
                return order
            feats = vectors(order, self.trace, past, state["turn"])
            self.history24 = (
                key,
                state["turn"],
                seq,
                [*past, store_order(order, self.trace)][-5:],
            )
            if state["turn"] < 6:
                return order
            updated = sorted(
                [
                    (
                        (1 - self.mix24) * v + self.mix24 * product(feats[n], self.weights24),
                        n,
                        c,
                    )
                    for v, n, c in order
                ],
                reverse=True,
            )
            self.trace["old24"] = order[0][1]
            return updated

        async def reset(self):
            self.history24 = None
            await super().reset()

    return _Namespace(Calibration=Calibration)


_m_history24 = _init_history24()
del _init_history24


def _init_fitted24():
    """Fixed scalar coefficients fitted on anonymous proposal scores only."""

    Calibration = _m_history24.Calibration

    class Choice(Calibration):
        mix24 = 0.35
        weights24 = (
            0.923636,
            0.306215,
            0.199742,
            -0.016234,
            0.578834,
            -0.477409,
            -0.075996,
            -0.046351,
            -0.066788,
            -0.242185,
            0.057221,
            -0.111974,
        )

    return _Namespace(Choice=Choice)


_m_fitted24 = _init_fitted24()
del _init_fitted24


def _init_imports30():
    """Retain the original algorithm when only an import is missing."""

    patch_imports = _m_countercase30.patch_imports

    class Imports:
        async def answer(self, s):
            value = await super().answer(s)
            if s["kind"] != "code" or s["turn"] != 1 or s["events"] or s["remaining"] < 4:
                return value
            patched = patch_imports(s, value)
            self.record14["import30"] = patched != value
            return patched

    return _Namespace(Imports=Imports)


_m_imports30 = _init_imports30()
del _init_imports30


def _init_poetry33():
    """Validate candidate beginnings against a withheld suffix, never a stored poem."""

    import asyncio
    import re

    highlight = _m_recheck22.highlight
    finish = _m_routing17.finish
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    rejected_equivalent = _m_student_agent.rejected_equivalent
    adapted = _m_symbols22.adapted
    GAP = _m_verse14.GAP
    layout = _m_verse14.layout
    recall = _m_verse14.recall

    FULL = "《诗经》填空。请按原序默写整篇诗，只输出诗文。"
    CJK = r"[\u3400-\u9fff\U00020000-\U0002ffff]"

    def template(state):
        if (
            state["kind"] != "poem"
            or state["turn"] != 1
            or state["remaining"] < 4
            or any(e["action"] != "help" for e in state["events"])
        ):
            return ""
        current = adapted(state)
        text = layout(current)
        title = (current.get("hint") or current["prompt"]).split("\n", 1)[0]
        if "片段" in title or not re.search("整篇|全文|全篇|全诗|完整诗文|完整原文", title):
            return ""
        if not text.startswith(GAP * 2) or not 20 <= len(text) <= 670:
            return ""
        start = re.match(GAP + "+", text)
        left = len(re.findall(CJK, text))
        if left < 5 or left > text.count(GAP) or not start or not 2 <= len(start[0]) <= 10:
            return ""
        return text

    def blind(text, seed):
        if not text.startswith(GAP * len(seed)) or not re.fullmatch(CJK + "{2,10}", seed):
            return ""
        return seed + re.sub(CJK, GAP, text[len(seed) :])

    def aligned(text, answer):
        if not answer or len(answer) > 1200:
            return ""
        actual = re.findall(CJK, answer)
        if len(actual) != sum(x == GAP or x.isalnum() for x in text):
            return ""
        seq = iter(actual)
        result = []
        for x in text:
            if x == GAP or x.isalnum():
                c = next(seq)
                if x != GAP and x != c:
                    return ""
                result.append(c)
            else:
                result.append(x)
        return "".join(result)

    def prompts(text):
        fragments = highlight(text)
        tail = "、".join(re.findall(CJK + "{2,}", text)[-5:])
        original = FULL + "\n" + text
        return [
            original,
            "根据原诗中可见的词句「" + fragments + "」辨别篇目。\n" + original,
            original + "\n已知篇中的「" + tail + "」。请从第一章首句开始默写整篇。",
            "《诗经》中有诗句「" + fragments + "」。从最开始背诵这首诗，不写标题或注释。",
            "已知《诗经》一篇的后文为「" + tail + "」。请默写该篇第一句，只写第一句。",
        ]

    async def beginnings(model, text, end):
        requests = [
            "<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n" for q in prompts(text)
        ]
        amount = len(re.match(GAP + "+", text)[0])
        async with asyncio.timeout_at(end):
            response = await model.client.post(
                "completions",
                json={
                    "model": model.model,
                    "prompt": requests,
                    "temperature": 0,
                    "max_tokens": 24,
                    "stop": ["，", "。", "！", "？"],
                },
            )
            response.raise_for_status()
            rows = sorted(response.json()["choices"], key=lambda r: r["index"])
            if [r["index"] for r in rows] != list(range(len(requests))):
                return []
            values = [x["text"].strip().strip("“「") for x in rows if x["finish_reason"] == "stop"]
            return list(
                dict.fromkeys(v for v in values if len(v) == amount and re.fullmatch(CJK + "+", v))
            )[:4]

    async def verify(model, s, text, root, end):
        test = blind(text, root)
        if not test:
            return ""
        request = dict(s, prompt=FULL + "\n" + test, hint=None, events=[])
        try:
            async with asyncio.timeout_at(end):
                answer = await recall(model, request, test)
                return aligned(text, answer)
        except (*MODEL_ERRORS, RuntimeError, AttributeError, IndexError, RecursionError):
            return ""

    async def propose(model, s, text, prior, end):
        try:
            async with asyncio.timeout_at(end):
                roots = await beginnings(
                    model, text, min(end, asyncio.get_running_loop().time() + 1.15)
                )
                original = aligned(text, prior)
                if original:
                    seed = original[: len(re.match(GAP + "+", text)[0])]
                    roots = list(dict.fromkeys([seed, *roots]))[:4]
                if not roots:
                    return 0, []
                values = await asyncio.gather(
                    *(verify(model, s, text, seed, end - 0.1) for seed in roots)
                )
                return len(roots), list(dict.fromkeys(x for x in values if x))
        except (*MODEL_ERRORS, RuntimeError, AttributeError, IndexError, RecursionError):
            return 0, []

    def choose(text, current, candidates):
        valid = {x for x in candidates if x and aligned(text, x) == x}
        if len(valid) != 1:
            return current
        one = next(iter(valid))
        old = aligned(text, current)
        if (
            old
            and old[: len(re.match(GAP + "+", text)[0])] == one[: len(re.match(GAP + "+", text)[0])]
        ):
            return current
        return one

    class Recital:
        inspect29 = False

        async def answer(self, s):
            text = template(s)
            if not text:
                return await super().answer(s)
            loop = asyncio.get_running_loop()
            stop = loop.time() + s["remaining"] - 0.54
            end = min(stop - 0.25, loop.time() + min(7.45, 1.9 + 0.016 * len(text)))
            job = asyncio.create_task(
                propose(self.model, s, text, self.memory.get(self.key(s), ""), end)
            )
            initial = ""
            try:
                try:
                    async with asyncio.timeout_at(stop):
                        initial = await super().answer(s)
                except (*MODEL_ERRORS, RuntimeError, RecursionError):
                    pass
                count, options = await job
                result = choose(text, initial, options)
                changed = result != initial and not rejected_equivalent(s, result)
                self.record14.update(roots29=count, passed29=len(options), changed29=changed)
                if self.inspect29 and changed:
                    self.record14["previous29"] = initial
                if changed:
                    return result
                if initial:
                    return initial
                raise RuntimeError("未取得完整的诗文")
            finally:
                await finish(job)

    return _Namespace(Recital=Recital, template=template)


_m_poetry33 = _init_poetry33()
del _init_poetry33


def _init_timed33():
    """Keep a final submission reserve while retaining the verified candidate path."""

    import asyncio

    Recital = _m_poetry33.Recital
    template = _m_poetry33.template
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS

    class Timed(Recital):
        async def answer(self, s):
            if s["remaining"] <= 8.12 or not template(s):
                return await super().answer(s)
            loop = asyncio.get_running_loop()
            start = loop.time()
            try:
                result = await super().answer(dict(s, remaining=8.12))
                if result:
                    return result
            except (*MODEL_ERRORS, RuntimeError, RecursionError):
                pass
            self.record14["rescue33"] = True
            return await super().answer(
                dict(s, remaining=max(0.01, s["remaining"] - (loop.time() - start)))
            )

    return _Namespace(Timed=Timed)


_m_timed33 = _init_timed33()
del _init_timed33


def _init_final33():
    """Selected competition paths. One model, no external files or runtime selection data."""

    previous = _m_final23.build
    Choice = _m_fitted24.Choice
    Imports = _m_imports30.Imports
    Numbers = _m_numbers26.Numbers
    Timed = _m_timed33.Timed

    def build(rule):
        base = previous(rule)
        if rule in ("arena", "practice"):
            base = type("Calibrated", (Choice, base), {})

        class Selected(Numbers, Timed, Imports, base):
            number_rule = "stable"

        return Selected

    return _Namespace(build=build)


_m_final33 = _init_final33()
del _init_final33


def _init_guard35():
    """Keep validated output under a single wall-clock deadline across retries."""

    import asyncio
    import json
    from collections import Counter, defaultdict

    dimensions = _m_blocks17.dimensions
    matrices = _m_grid14.matrices
    usable = _m_safety15.usable
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    grid = _m_student_agent.grid
    rejected_equivalent = _m_student_agent.rejected_equivalent

    def symmetry(a, n):
        x = a if n < 4 else [r[::-1] for r in a]
        for _ in range(n % 4):
            x = [list(v) for v in zip(*x[::-1], strict=True)]
        return x

    def projection(state):
        """Fit cell correspondences from *this* question only. Abstain on ambiguous exact fits."""
        mats = matrices(state["prompt"])
        if len(mats) < 5:
            return "", ""
        data = list(zip(mats[:-1:2], mats[1:-1:2], strict=True))
        answers = set()
        backup = []
        for i in range(8):
            rules = defaultdict(Counter)
            for a, b in data:
                x = symmetry(a, i)
                if (len(x), len(x[0])) != (len(b), len(b[0])):
                    break
                for row, out in zip(x, b, strict=True):
                    for c, v in zip(row, out, strict=True):
                        rules[c][v] += 1
            else:
                x = symmetry(mats[-1], i)
                mapping = {c: v.most_common(1)[0][0] for c, v in rules.items()}
                y = [[mapping.get(c, c) for c in row] for row in x]
                val = json.dumps(y, separators=(",", ":"))
                if rejected_equivalent(state, val):
                    continue
                acc = sum(max(r.values()) for r in rules.values()) / sum(
                    r.total() for r in rules.values()
                )
                if acc == 1 and (
                    all(c in mapping for row in x for c in row)
                    or all(c == v for c, v in mapping.items())
                ):
                    answers.add(val)
                backup.append((acc, -i, val))
        if len(answers) == 1:
            return next(iter(answers)), ""
        if backup:
            return "", max(backup)[2]
        # Nearest resampled grid for changed dimensions, based on example votes.
        h, w = (
            dimensions(mats) or Counter((len(b), len(b[0])) for a, b in data).most_common(1)[0][0]
        )
        if not (1 <= h <= 30 and 1 <= w <= 30):
            return "", ""

        def at(x, i, j):
            return x[i * len(x) // h][j * len(x[0]) // w]

        out = [
            [Counter(at(b, i, j) for a, b in data).most_common(1)[0][0] for j in range(w)]
            for i in range(h)
        ]
        value = json.dumps(out, separators=(",", ":"))
        return "", value if grid(out) and not rejected_equivalent(state, value) else ""

    class Reserve:
        async def answer(self, state):
            left = state["remaining"]
            loop = asyncio.get_running_loop()
            end = loop.time() + max(0, left - min(0.85, left * 0.15))
            kind = state["kind"]
            spare = ""
            if kind == "arc":
                exact, spare = projection(state)
                if exact:
                    self.record14["symmetry35"] = True
                    return exact
            preview = usable(state, self.memory.get(self.key(state)))
            if preview and rejected_equivalent(state, preview):
                preview = ""
            if kind == "math" and state.get("hint") and preview not in ("A", "B", "C", "D"):
                preview = ""
            try:
                async with asyncio.timeout_at(end):
                    result = await super().answer(
                        dict(state, remaining=min(left, max(0.01, end - loop.time() + 0.48)))
                    )
                    if isinstance(result, str) and result.strip() and len(result) <= 32000:
                        return result
            except (*MODEL_ERRORS, RuntimeError, RecursionError):
                pass
            if preview or spare:
                self.record14["reserve35"] = "preview" if preview else "grid"
                return preview or spare
            raise RuntimeError("No valid answer within budget")

    return _Namespace(Reserve=Reserve, symmetry=symmetry)


_m_guard35 = _init_guard35()
del _init_guard35


def _init_quota35():
    """Per-game free help, with conservative spending on publicly shared clues."""

    def request(kind, free, draft, urgent=False, protect_picture=False):
        if free <= 0:
            return False
        if kind == "picture":
            return True
        if kind == "math":
            return urgent or not draft or free > 1 or not protect_picture
        if kind == "poem":
            return urgent and not draft
        return False

    class Quota:
        def _observe35(self, state):
            # reset() runs for each question. A fresh agent owns each game.
            n = state["number"]
            if n < getattr(self, "_last35", 0):
                self._seen35 = set()
            self._last35 = n
            self._seen35 = getattr(self, "_seen35", set())
            if state["kind"] == "picture":
                self._seen35.add(n)

        async def on_preview(self, state):
            self._observe35(state)
            return await super().on_preview(state)

        async def should_help(self, state):
            team = state["team"]
            k = state["kind"]
            free = 2 - state["used"][team]
            if not self.help_if_free or free < 1 or k not in ("picture", "poem", "math"):
                return False
            if (
                state.get("hint")
                or state.get("inherited") == team
                or any(e.get("action") == "help" for e in state["events"])
            ):
                return False
            self._observe35(state)
            draft = bool(self.memory.get(self.key(state)))
            urgent = state.get("remaining", 10) < 3.0 and not draft
            protect_picture = len(self._seen35) < 2 and state["number"] < 10
            return request(k, free, draft, urgent, protect_picture)

    return _Namespace(Quota=Quota)


_m_quota35 = _init_quota35()
del _init_quota35


def _init_route34():
    """Bind an SDK model alias to a coroutine, never to a mutable server-global adapter."""

    from contextvars import ContextVar
    from copy import copy
    from typing import ClassVar

    class Routing:
        routes: ClassVar[dict[str, str]] = {}

        @property
        def model(self):
            return self._active34.get(self._default34)

        @model.setter
        def model(self, value):
            self._default34 = value
            self._active34 = ContextVar("adapter")
            self._handles34 = {}
            if value is not None:
                for kind, alias in self.routes.items():
                    if alias != "team-model":
                        bound = copy(value)
                        bound.model = alias
                        self._handles34[kind] = bound

        async def _invoke34(self, state, call):
            handle = self._handles34.get(state.get("kind"), self._default34)
            token = self._active34.set(handle)
            try:
                return await call(state)
            finally:
                self._active34.reset(token)

        async def on_preview(self, state: dict) -> None:
            await self._invoke34(state, super().on_preview)

        async def answer(self, state: dict) -> str:
            return await self._invoke34(state, super().answer)

        async def ask_or_guess(self, state: dict) -> tuple[str, str]:
            return await self._invoke34(state, super().ask_or_guess)

        async def choose_tile(self, state: dict) -> int:
            return await self._invoke34(state, super().choose_tile)

        async def should_help(self, state: dict) -> bool:
            return await self._invoke34(state, super().should_help)

    return _Namespace(Routing=Routing)


_m_route34 = _init_route34()
del _init_route34


def _init_final35():
    """One endpoint, two compressed independent adapters and the R33 default."""

    previous = _m_final33.build
    Reserve = _m_guard35.Reserve
    Quota = _m_quota35.Quota
    Routing = _m_route34.Routing

    ROUTES = {
        "poem": "s64-poem",
        "math": "s64-math",
        "picture": "team-model",
        "riddle": "team-model",
        "code": "team-model",
        "object": "team-model",
        "arc": "team-model",
        "cast": "team-model",
    }

    def build(rule):
        class Selected(Routing, Quota, Reserve, previous(rule)):
            routes = ROUTES

        return Selected

    return _Namespace(build=build)


_m_final35 = _init_final35()
del _init_final35


# The live protocol carries plain questions and unmodified public events.
_m_final37 = _Namespace(build=_m_final35.build, local_view=lambda state: state)
