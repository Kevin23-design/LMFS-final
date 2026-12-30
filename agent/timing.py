"""Compose task strategies with time and fallback controls."""

from types import SimpleNamespace as _Namespace
from .review import _m_different46
from .routing import _m_final37
from .questions import _m_final38
from .charts import _m_operator49
from .review import _m_rebound46
from .deadlines import _m_rescue43
from .questions import _m_reserve38
from .review import _m_routing17
from .grids import _m_solve41
from . import core as _m_student_agent


def _init_triala41():
    """Verify demonstrated transforms before the existing ARC answer path."""

    previous = _m_final38.build
    Verification41 = _m_solve41.Verification41

    def build(rule):
        class Grids(Verification41, previous(rule)):
            pass

        return Grids

    return _Namespace(build=build)


_m_triala41 = _init_triala41()
del _init_triala41


def _init_trial43b():
    """Additional headroom for long grids and fallback-only constrained recital."""

    Rescue43 = _m_rescue43.Rescue43
    previous = _m_triala41.build

    def build(rule):
        class Candidate(Rescue43, previous(rule)):
            pass

        return Candidate

    return _Namespace(build=build)


_m_trial43b = _init_trial43b()
del _init_trial43b


def _init_trial46c():
    """Reserve the alternate proposal for missing answers, except for incomplete verse."""

    Different46 = _m_different46.Different46
    base = _m_trial43b.build

    def build(rule):
        class Careful46(Different46, base(rule)):
            prefer46 = frozenset(("poem",))
            supported46 = Different46.supported46 - {"code"}

        return Careful46

    return _Namespace(build=build)


_m_trial46c = _init_trial46c()
del _init_trial46c


def _init_final52():
    """R52. Keep framed object actions and independently check chart arithmetic."""

    Match49 = _m_operator49.Match49
    previous = _m_trial46c.build

    def build(rule):
        class Selected52(Match49, previous(rule)):
            pass

        return Selected52

    return _Namespace(build=build)


_m_final52 = _init_final52()
del _init_final52


def _init_last53():
    """When no model guess is available at the end, try a shorter public name."""

    import re
    from collections import Counter

    local_view = _m_final37.local_view
    safe38 = _m_reserve38.safe38
    public_evidence = _m_student_agent.public_evidence

    def shared53(state):
        """Use common heads and tails of distinct, explicitly rejected names only."""
        view = local_view(state)
        clues, misses = public_evidence(view)
        counts = Counter()
        suffix = Counter()
        seen = set()
        for name, _, _ in reversed(misses):
            if name in seen or not re.fullmatch("[一-鿿]{2,12}", name):
                continue
            seen.add(name)
            pieces = set()
            for i in range(1, min(len(name), 7)):
                pieces.add(name[-i:])
                suffix[name[-i:]] += 1
                if i >= 2:
                    pieces.add(name[:i])
            counts.update(sorted(pieces))

        def score(item):
            key, n = item
            confirmed = any(key in q and verdict == "yes" for q, verdict in clues)
            if n < 2 or key in ("制品", "食品", "植物", "动物", "物品", "东西", "一种"):
                return 0
            if len(key) == 1 and (n < 3 or key in "子儿类品种目属科物头"):
                return 0
            if not safe38(state, view, "answer", key):
                return 0
            return n + 1.3 * confirmed + 0.15 * len(key) + 0.12 * suffix[key]

        choices = [(score(pair), pair[0]) for pair in counts.items()]
        best, word = max(choices, default=(0, ""))
        return word if best > 0 else ""

    class Last53:
        async def ask_or_guess(self, state):
            op, value = await super().ask_or_guess(state)
            if op == "ask" and state["turn"] in (19, 20):
                name = shared53(state)
                if name:
                    self.trace["last53"] = True
                    return "answer", name
            return op, value

    return _Namespace(Last53=Last53)


_m_last53 = _init_last53()
del _init_last53


def _init_final53():
    """Preserve R52 and use a last-turn public guess when the model falls back to asking."""

    previous = _m_final52.build
    Last53 = _m_last53.Last53

    def build(rule):
        class Selected53(Last53, previous(rule)):
            pass

        return Selected53

    return _Namespace(build=build)


_m_final53 = _init_final53()
del _init_final53


def _init_final54():
    """Read a chart independently on a math handover. Keep the public rejections in validation."""

    import asyncio

    previous = _m_final53.build
    expression49 = _m_operator49.expression49
    operator49 = _m_operator49.operator49
    allowed46 = _m_rebound46.allowed46
    finish = _m_routing17.finish
    rejected_equivalent = _m_student_agent.rejected_equivalent

    def operation54(s):
        if s["kind"] != "math" or s["turn"] != 2:
            return ""
        if not any(e["action"] in ("wrong", "timeout") for e in s["events"]):
            return ""
        return operator49(dict(s, turn=1, events=[]))

    def valid54(state, proposal):
        if not proposal or rejected_equivalent(state, proposal):
            return False
        if state.get("hint"):
            return proposal in allowed46(state)
        return True

    def build(rule):
        class Selected54(previous(rule)):
            async def answer(self, state):
                op = operation54(state)
                if not op:
                    return await super().answer(state)
                check = asyncio.create_task(expression49(self.model, state, op))
                try:
                    base = await super().answer(state)
                    alternative = await check
                    self.record14["op54"] = op
                    if alternative != base and valid54(state, alternative):
                        self.record14["before54"] = base
                        return alternative
                    return base
                finally:
                    await finish(check)

        return Selected54

    return _Namespace(operation54=operation54, valid54=valid54)


_m_final54 = _init_final54()
del _init_final54


def _init_final55():
    """Recheck chart arithmetic after an explicit wrong answer; preserve timeouts and first turns."""

    import asyncio
    import re
    from decimal import Decimal

    except46 = _m_different46.except46
    previous = _m_final53.build
    operation54 = _m_final54.operation54
    valid54 = _m_final54.valid54
    expression49 = _m_operator49.expression49
    finish = _m_routing17.finish
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    clean = _m_student_agent.clean

    def number55(s):
        if s.get("hint"):
            return ""
        text = next(
            (str(e.get("value") or "").strip() for e in s["events"] if e["action"] == "answer"),
            "",
        )
        if not re.fullmatch(r"[+-]?(?:[0-9]{1,9}(?:\.[0-9]{1,7})?|\.[0-9]{1,7})", text):
            return ""
        whole, _, fraction = format(abs(Decimal(text)), "f").partition(".")
        # Exclude padded spellings too, so e.g. 08.7 cannot bypass the digit constraint.
        widths = [
            "[1-9][0-9]{" + str(n - 1) + "}" if n > 1 else "[0-9]"
            for n in range(1, 10)
            if n != len(whole)
        ]
        for i, digit in enumerate(whole):
            lower = "1" if i == 0 and len(whole) > 1 else "0"
            alt = except46(digit, [(lower, "9")], 1, 1)
            tail = len(whole) - i - 1
            widths.append(whole[:i] + alt + ("[0-9]{" + str(tail) + "}" if tail else ""))
        other = "(" + "|".join(widths) + ")"
        choices = [other + r"(\.[0-9]{1,6})?"]
        if fraction and int(fraction):
            diff = except46(fraction, [("0", "9")], len(fraction), len(fraction))
            choices.extend([whole, whole + r"\." + diff])
        return "-?(" + "|".join(choices) + ")"

    async def reread55(model, s):
        rx = number55(s)
        if not rx:
            return ""
        text = s["prompt"].replace("<|", "＜|") + "\n请重新核对图例、单位和小数点，只给出一个数值。"
        response = await model.client.post(
            "chat/completions",
            json={
                "model": model.model,
                "temperature": 0,
                "max_tokens": 35,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": text},
                            {"type": "image_url", "image_url": {"url": s["image"]}},
                        ],
                    },
                    {"role": "assistant", "content": "答案："},
                ],
                "structured_outputs": {"regex": rx},
                "continue_final_message": True,
                "add_generation_prompt": False,
            },
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        val = choice["message"]["content"].strip()
        if choice["finish_reason"] != "stop" or not re.fullmatch(rx, val):
            return ""
        candidate = clean(s, val)
        return candidate if valid54(s, candidate) else ""

    def build(rule):
        class Selected55(previous(rule)):
            async def answer(self, state):
                if (
                    state["kind"] != "math"
                    or state["turn"] != 2
                    or not state.get("image")
                    or state["remaining"] < 4.5
                    or not any(e["action"] == "wrong" for e in state["events"])
                ):
                    return await super().answer(state)
                end = asyncio.get_running_loop().time() + min(3.78, state["remaining"] - 0.7)
                op = operation54(state)
                job = asyncio.create_task(expression49(self.model, state, op)) if op else None
                try:
                    try:
                        base = await super().answer(state)
                    except (*MODEL_ERRORS, RuntimeError):
                        base = ""
                    if job:
                        self.record14["op54"] = op
                        candidate = await job
                        if candidate != base and valid54(state, candidate):
                            self.record14["before54"] = base
                            return candidate
                    if base:
                        return base
                    try:
                        async with asyncio.timeout_at(end):
                            alt = await reread55(self._handles34.get("math", self.model), state)
                        if alt:
                            self.record14["rescue55"] = True
                            return alt
                    except (*MODEL_ERRORS, RuntimeError, ArithmeticError):
                        pass
                    raise RuntimeError("No distinct answer after the chart check")
                finally:
                    if job:
                        await finish(job)

        return Selected55

    return _Namespace(build=build)


_m_final55 = _init_final55()
del _init_final55


def _init_final57():
    """Budgeted recovery for early empty failures. One SDK callback, at most one submission."""

    import asyncio

    import httpx

    previous = _m_final55.build
    rejected_equivalent = _m_student_agent.rejected_equivalent

    def build(rule):
        class Recovery57(previous(rule)):
            async def answer(self, state):
                loop = asyncio.get_running_loop()
                deadline = loop.time() + state["remaining"]
                try:
                    return await super().answer(state)
                except (RuntimeError, httpx.TransportError):
                    if state["kind"] == "object" or deadline - loop.time() < 2.5:
                        raise

                # No retry of a completed answer, a guess, a buzzer or a help action.
                # Cancelling a stale SDK revision cancels this entire coroutine.
                for attempt, delay in enumerate((0.35, 1.1), 1):
                    if deadline - loop.time() < delay + 2.0:
                        break
                    await asyncio.sleep(delay)
                    left = deadline - loop.time()
                    if left < 1.6:
                        break
                    try:
                        async with asyncio.timeout_at(deadline - 0.45):
                            value = await super().answer(dict(state, remaining=left))
                    except (RuntimeError, httpx.TransportError):
                        continue
                    if value and not rejected_equivalent(state, value):
                        self.record14["recovery56"] = True
                        self.record14["attempt57"] = attempt
                        return value
                    break
                raise RuntimeError("No distinct answer recovered before the deadline")

        return Recovery57

    return _Namespace(build=build)


_m_final57 = _init_final57()
del _init_final57
