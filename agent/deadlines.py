"""Time budgets and recovery for delayed model outputs."""

from types import SimpleNamespace as _Namespace
from .verse import _m_continuation15
from .verse import _m_format15
from .review import _m_routing17
from . import core as _m_student_agent
from .review import _m_symbols22
from .verse import _m_verse14


def _init_buffer43():
    """Reserve a grid submission margin and reuse a validated prefix from the current poem."""

    import asyncio

    key = _m_continuation15.key
    prefix_of = _m_continuation15.prefix_of
    stream = _m_continuation15.stream
    expression = _m_format15.expression
    guarded = _m_format15.guarded
    finish = _m_routing17.finish
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    adapted = _m_symbols22.adapted
    GAP = _m_verse14.GAP
    layout = _m_verse14.layout
    matches = _m_verse14.matches
    restore = _m_verse14.restore

    def long43(s):
        if (
            s.get("kind") != "poem"
            or s.get("turn", 0) > 1
            or any(e["action"] != "help" for e in s["events"])
        ):
            return ""
        text = layout(adapted(s))
        if not text or text.rindex(GAP) - text.index(GAP) < 208 or text.count(GAP) < 36:
            return ""
        return text

    class Buffer43:
        shorten_arc43 = True
        continue_poem43 = True

        async def reset(self):
            self._partial43 = None
            return await super().reset()

        async def on_preview(self, state):
            if not self.continue_poem43 or not (text := long43(state)) or state["remaining"] < 0.4:
                return await super().on_preview(state)
            self._partial43 = None
            current = adapted(state)
            model = self._handles34.get("poem", self.model)

            def hold(value):
                self._partial43 = (key(current), value)

            end = asyncio.get_running_loop().time() + state["remaining"] - 0.25
            try:
                value = await stream(model, current, text, text[: text.index(GAP)], end, hold)
            except (ValueError, KeyError, IndexError, AttributeError, TypeError, OSError):
                return
            if value and matches(current, value):
                self.memory[self.key(current)] = value

        async def answer(self, state):
            left = state["remaining"]
            if state["kind"] == "arc" and self.shorten_arc43 and left >= 4:
                # The inherited guard still reserves time inside this allowance.
                return await super().answer(dict(state, remaining=left - min(1.12, left * 0.13)))
            if not self.continue_poem43 or not (text := long43(state)) or left < 3:
                return await super().answer(state)
            current = adapted(state)
            preview = self.memory.get(self.key(current), "")
            if restore(text, preview) and matches(current, preview):
                return await super().answer(state)
            start = asyncio.get_running_loop().time()
            original = text[: text.index(GAP)]
            prefix = original
            saved = getattr(self, "_partial43", None)
            if saved and saved[0] == key(current):
                aligned = prefix_of(text, saved[1])
                if len(aligned) >= len(original) + 20:
                    prefix = aligned
            self.record14["progress43"] = len(prefix) - len(original)
            if (ready := restore(text, prefix)) and matches(current, ready):
                return ready
            if not expression(text, prefix):
                return await super().answer(state)
            model = self._handles34.get("poem", self.model)

            async def supplement():
                try:
                    return await guarded(model, current, text, prefix, start + left - 1.45)
                except (
                    ValueError,
                    KeyError,
                    IndexError,
                    AttributeError,
                    TypeError,
                    OSError,
                ):
                    return ""

            primary = asyncio.create_task(super().answer(state))
            extra = asyncio.create_task(supplement())
            try:
                # Prefer a complete primary recital. Near the deadline use a complete
                # alternate instead of waiting for additional candidate comparisons.
                done, _ = await asyncio.wait([primary], timeout=max(0.01, min(left - 1.9, 7.95)))
                if not done and extra.done() and not extra.cancelled():
                    fallback = extra.result()
                    if (
                        fallback
                        and restore(text, fallback) == fallback
                        and matches(current, fallback)
                    ):
                        self.record14["earlier43"] = True
                        return fallback
                try:
                    guess = await primary
                except (*MODEL_ERRORS, RuntimeError, RecursionError):
                    guess = ""
                if guess and restore(text, guess) == guess and matches(current, guess):
                    return guess
                alt = await extra
                if alt and restore(text, alt) == alt and matches(current, alt):
                    self.record14["repair43"] = True
                    return alt
                if guess:
                    return guess
                raise RuntimeError("No aligned recital within the callback")
            finally:
                await finish(primary, extra)

    return _Namespace(Buffer43=Buffer43, long43=long43)


_m_buffer43 = _init_buffer43()
del _init_buffer43


def _init_rescue43():
    """Let the main answer finish under its own budget, consult the reserve only for incomplete recitals."""

    import asyncio

    Buffer43 = _m_buffer43.Buffer43
    long43 = _m_buffer43.long43
    key = _m_continuation15.key
    prefix_of = _m_continuation15.prefix_of
    expression = _m_format15.expression
    guarded = _m_format15.guarded
    finish = _m_routing17.finish
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    adapted = _m_symbols22.adapted
    GAP = _m_verse14.GAP
    layout = _m_verse14.layout
    matches = _m_verse14.matches
    restore = _m_verse14.restore

    class Rescue43(Buffer43):
        async def answer(self, state):
            if state["kind"] != "poem":
                return await super().answer(state)
            main = super(Buffer43, self).answer
            if not self.continue_poem43 or not long43(state) or state["remaining"] < 4:
                return await main(state)
            current = adapted(state)
            text = layout(current)
            preview = self.memory.get(self.key(current), "")
            if restore(text, preview) and matches(current, preview):
                return await main(state)
            left = state["remaining"]
            loop = asyncio.get_running_loop()
            start = loop.time()
            initial = text[: text.index(GAP)]
            prefix = initial
            fragment = getattr(self, "_partial43", None)
            if fragment and fragment[0] == key(current):
                part = prefix_of(text, fragment[1])
                if len(part) >= len(initial) + 20:
                    prefix = part
            self.record14["progress43"] = len(prefix) - len(initial)
            if (complete := restore(text, prefix)) and matches(current, complete):
                return complete
            if not expression(text, prefix):
                return await main(state)

            async def supplement():
                try:
                    model = self._handles34.get("poem", self.model)
                    return await guarded(model, current, text, prefix, start + left - 1.6)
                except (
                    *MODEL_ERRORS,
                    KeyError,
                    IndexError,
                    ValueError,
                    TypeError,
                    AttributeError,
                    OSError,
                    RuntimeError,
                ):
                    return ""

            task = asyncio.create_task(supplement())
            try:
                try:
                    normal = await main(dict(state, remaining=left - min(0.98, 0.12 * left)))
                except (*MODEL_ERRORS, RuntimeError, RecursionError):
                    normal = ""
                if normal and restore(text, normal) == normal and matches(current, normal):
                    return normal
                alt = await task
                if alt and restore(text, alt) == alt and matches(current, alt):
                    self.record14["repair43"] = True
                    return alt
                if normal:
                    return normal
                raise RuntimeError("Incomplete recital")
            finally:
                await finish(task)

    return _Namespace(Rescue43=Rescue43)


_m_rescue43 = _init_rescue43()
del _init_rescue43
