"""Poem reconstruction, prefix prediction and layout alignment."""

from types import SimpleNamespace as _Namespace
from . import core as _m_student_agent


def _init_verse14():
    """Generate the missing portion only. Preserve every visible character in the current mask."""

    import asyncio
    import re

    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    build_prompt = _m_student_agent.build_prompt
    final_text = _m_student_agent.final_text
    rejected_equivalent = _m_student_agent.rejected_equivalent
    verse_template = _m_student_agent.verse_template

    GAP = "＿"

    def layout(s):
        if s["kind"] != "poem":
            return ""
        lines = verse_template(s)
        text = "\n".join(lines)
        # Require a real fixed-width template. Never infer the width of an ellipsis.
        if not text or len(text) > 2200 or re.search(r"[□_…]|<\||[ \t]", text):
            return ""
        if not any(c.isalnum() for c in text) or not 1 <= text.count(GAP) <= 1050:
            return ""
        return text

    def restore(text, completion):
        if not text or GAP not in text:
            return ""
        idx = text.rindex(GAP) + 1
        # Punctuation is given. Require alignment inside the requested span.
        if len(completion) < idx:
            return ""
        for i, c in enumerate(text[:idx]):
            got = completion[i]
            if c == GAP:
                if not "\u3400" <= got <= "\u9fff" and not "\U00020000" <= got <= "\U0002ffff":
                    return ""
            elif c != got:
                return ""
        return completion[:idx] + text[idx:]

    def matches(s, value):
        return bool(value and not rejected_equivalent(s, value))

    async def recall(model, s, text):
        start = text.index(GAP)
        end = text.rindex(GAP) + 1
        prefix = text[:start]
        messages = [{"role": "user", "content": build_prompt(s)}]
        if prefix:
            messages.append({"role": "assistant", "content": prefix})
        # A length stop is acceptable only if all masked characters were generated.
        data = {
            "model": model.model,
            "messages": messages,
            "max_tokens": min(1408, round(1.6 * (end - start)) + 12),
            "temperature": 0,
            "stop": ["<|im_end|>"],
        }
        if prefix:
            data.update(continue_final_message=True, add_generation_prompt=False)
        try:
            result = await model.client.post("chat/completions", json=data)
            result.raise_for_status()
            choice = result.json()["choices"][0]
            if choice["finish_reason"] not in ("stop", "length"):
                return ""
            raw = choice["message"]["content"]
            if not isinstance(raw, str) or not raw.strip():
                return ""
            if "<think>" in raw:
                raw = final_text(raw)
            return restore(text, prefix + raw.removeprefix("\ufeff"))
        except (*MODEL_ERRORS, KeyError, IndexError, TypeError, ValueError):
            return ""

    class SpanVerse:
        async def on_preview(self, state):
            text = layout(state)
            if not text or state["events"]:
                return await super().on_preview(state)
            try:
                async with asyncio.timeout(max(0.01, state["remaining"] - 0.23)):
                    result = await recall(self.model, state, text)
            except TimeoutError:
                return
            if result:
                self.memory[self.key(state)] = result

        async def answer(self, s):
            text = layout(s)
            if not text:
                return await super().answer(s)
            prior = self.memory.get(self.key(s), "")
            if not matches(s, prior) and not s.get("hint"):
                prior = self.memory.get(self.key(dict(s, events=[])), "")
            if matches(s, prior) and restore(text, prior) == prior:
                return prior
            if any(x["action"] == "wrong" for x in s["events"]):
                return await super().answer(s)
            start = asyncio.get_running_loop().time()
            try:
                async with asyncio.timeout(max(0.01, min(7.35, s["remaining"] - 0.9))):
                    guess = await recall(self.model, s, text)
                    if matches(s, guess):
                        return guess
            except TimeoutError:
                pass
            elapsed = asyncio.get_running_loop().time() - start
            result = await super().answer(dict(s, remaining=max(0, s["remaining"] - elapsed)))
            repaired = restore(text, result)
            return repaired if matches(s, repaired) else result

    return _Namespace(
        GAP=GAP, SpanVerse=SpanVerse, layout=layout, matches=matches, recall=recall, restore=restore
    )


_m_verse14 = _init_verse14()
del _init_verse14


def _init_segment14():
    """Keep an aligned partial passage across the preview boundary, never submit a fragment."""

    import asyncio
    import re

    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    build_prompt = _m_student_agent.build_prompt
    final_text = _m_student_agent.final_text
    GAP = _m_verse14.GAP
    layout = _m_verse14.layout
    matches = _m_verse14.matches
    restore = _m_verse14.restore

    def substantial(text):
        return bool(text and text.rindex(GAP) - text.index(GAP) >= 180)

    def clue(text):
        return " / ".join(t for t in re.split("＿+", text) if re.search(r"[\u3400-\u9fff]", t))[
            :240
        ]

    def question(s, text, focus):
        request = build_prompt(s)
        if not focus:
            return request
        visible = clue(text)
        return (
            "已知《诗经》原文中的片段："
            + visible
            + "。请由已知句辨别篇目，从首句开始，核对各章的句长和标点。\n"
            + request
        )

    def aligned(text, completion):
        stop = text.rindex(GAP) + 1
        size = min(stop, len(completion))
        index = max((i + 1 for i, v in enumerate(text[:size]) if v == GAP), default=0)
        if index == 0 or not restore(text[:index], completion):
            return ""
        # Extend only across public punctuation and unmasked words.
        end = text.find(GAP, index)
        return completion[:index] + text[index : end if end >= 0 else None]

    async def part(model, s, text, prefix, focus, limit, deadline):
        if len(prefix) >= text.rindex(GAP) + 1:
            return restore(text, prefix)
        messages = [{"role": "user", "content": question(s, text, focus)}]
        data = {
            "model": model.model,
            "messages": messages,
            "temperature": 0,
            "stop": ["<|im_end|>"],
            "max_tokens": limit,
        }
        if prefix:
            messages.append({"role": "assistant", "content": prefix})
            data.update(continue_final_message=True, add_generation_prompt=False)
        try:
            async with asyncio.timeout_at(deadline):
                r = await model.client.post("chat/completions", json=data)
                r.raise_for_status()
                item = r.json()["choices"][0]
                if item["finish_reason"] not in ("length", "stop"):
                    return ""
                answer = item["message"]["content"]
                if not isinstance(answer, str) or not answer:
                    return ""
                if "<think>" in answer:
                    answer = final_text(answer)
                result = aligned(text, prefix + answer.removeprefix("\ufeff"))
                return result if len(result) > len(prefix) else ""
        except (*MODEL_ERRORS, ValueError, KeyError, TypeError, IndexError):
            return ""

    async def finish(model, s, text, prefix, focus, end):
        cap = min(1408, round((text.rindex(GAP) + 1 - len(prefix)) * 1.6) + 18)
        value = await part(model, s, text, prefix, focus, cap, end)
        return restore(text, value)

    class SegmentVerse:
        async def reset(self):
            await super().reset()
            self.fragment = {}

        async def on_preview(self, s):
            text = layout(s)
            if not substantial(text) or s["events"]:
                return await super().on_preview(s)
            clock = asyncio.get_running_loop().time
            end = clock() + s["remaining"] - 0.27
            start = text[: text.index(GAP)]
            key = self.key(s)
            for focus in (False, True):
                if clock() >= end - 0.20:
                    break
                value = await part(self.model, s, text, start, focus, 186, end)
                if not value:
                    continue
                if restored := restore(text, value):
                    self.memory[key] = restored
                    return
                self.fragment = {key: (value, focus)}
                if clock() >= end - 0.2:
                    return
                answer = await finish(self.model, s, text, value, focus, end)
                if answer:
                    self.memory[key] = answer
                return

        async def answer(self, s):
            text = layout(s)
            if not substantial(text) or any(r["action"] == "wrong" for r in s["events"]):
                return await super().answer(s)
            key = self.key(s)
            prior = self.memory.get(key, "")
            if matches(s, prior) and restore(text, prior) == prior:
                return prior
            clock = asyncio.get_running_loop().time
            start = clock()
            end = start + s["remaining"] - 0.57
            if end - start <= 0.35:
                return await super().answer(s)
            prefix = text[: text.index(GAP)]
            resume, focus = self.fragment.get(key, (prefix, False))
            if hasattr(self, "record14"):
                self.record14["resume"] = len(resume) - len(prefix)
            main = asyncio.create_task(finish(self.model, s, text, resume, focus, end))
            other = asyncio.create_task(finish(self.model, s, text, prefix, not focus, end))
            try:
                for task in (main, other):
                    value = await task
                    if matches(s, value):
                        if hasattr(self, "record14"):
                            self.record14["alternative"] = task is other
                        return value
            finally:
                main.cancel()
                other.cancel()
                await asyncio.gather(main, other, return_exceptions=True)
            return await super().answer(dict(s, remaining=max(0, s["remaining"] - clock() + start)))

    return _Namespace(SegmentVerse=SegmentVerse, finish=finish, substantial=substantial)


_m_segment14 = _init_segment14()
del _init_segment14


def _init_continuation15():
    """Carry the aligned portion of *this* preview through cancellation and optional help."""

    import asyncio
    import json

    substantial = _m_segment14.substantial
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    build_prompt = _m_student_agent.build_prompt
    GAP = _m_verse14.GAP
    layout = _m_verse14.layout
    matches = _m_verse14.matches
    restore = _m_verse14.restore

    def prefix_of(text, value):
        if not text or GAP not in text:
            return ""
        start = text.index(GAP)
        if not value.startswith(text[:start]):
            return ""
        i = start
        while i < min(len(value), len(text)):
            expected = text[i]
            got = value[i]
            if expected == GAP:
                if not ("\u3400" <= got <= "\u9fff" or "\U00020000" <= got <= "\U0002ffff"):
                    break
            elif got != expected:
                break
            i += 1
        # Only append characters actually visible in the current question.
        j = text.find(GAP, i)
        return value[:i] + text[i : (j if j >= 0 else None)]

    def key(s):
        return (s["number"], s["prompt"], s["team"])

    def packets(model, state, text, prefix):
        messages = [{"role": "user", "content": build_prompt(state)}]
        if prefix:
            messages.append({"role": "assistant", "content": prefix})
        request = {
            "model": model.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": min(1640, 2 * (text.rindex(GAP) + 1 - len(prefix)) + 16),
            "stop": ["<|im_end|>"],
            "stream": True,
        }
        if prefix:
            request.update(continue_final_message=True, add_generation_prompt=False)
        return request

    async def stream(model, state, text, prefix, deadline, remember):
        data = packets(model, state, text, prefix)
        assembled = prefix
        stop = text.rindex(GAP) + 1
        last = len(prefix)
        try:
            async with asyncio.timeout_at(deadline):
                async with model.client.stream("POST", "chat/completions", json=data) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        body = line[5:].strip()
                        if body == "[DONE]":
                            break
                        chunk = json.loads(body)
                        if not chunk.get("choices"):
                            continue
                        delta = chunk["choices"][0].get("delta") or {}
                        piece = delta.get("content")
                        if not isinstance(piece, str) or not piece:
                            continue
                        assembled += piece.removeprefix("\ufeff") if assembled == prefix else piece
                        if len(assembled) < stop and len(assembled) - last < 8:
                            continue
                        last = len(assembled)
                        aligned = prefix_of(text, assembled)
                        if len(aligned) > len(prefix):
                            remember(aligned)
                        if len(aligned) >= stop:
                            return restore(text, aligned)
                        if len(aligned) < len(assembled):
                            # A wrong visible character can be repaired from the public
                            # template. Never reuse the continuation after a mismatch.
                            break
        except (*MODEL_ERRORS, RuntimeError):
            return ""
        aligned = prefix_of(text, assembled)
        if len(aligned) > len(prefix):
            remember(aligned)
        return restore(text, aligned)

    class ContinueVerse:
        async def reset(self):
            self._fragment = None
            await super().reset()

        def remember(self, state, value):
            old = getattr(self, "_fragment", None)
            if old is None or old[0] != key(state) or len(value) > len(old[1]):
                self._fragment = (key(state), value)

        def safe_prefix(self, s, text):
            prefix = text[: text.index(GAP)]
            old = getattr(self, "_fragment", None)
            if old and old[0] == key(s):
                candidate = prefix_of(text, old[1])
                if len(candidate) > len(prefix):
                    return candidate
            return prefix

        async def on_preview(self, s):
            text = layout(s)
            if not substantial(text) or s["events"] or s["remaining"] < 0.35:
                return await super().on_preview(s)
            self._fragment = None
            start = asyncio.get_running_loop().time()
            value = await stream(
                self.model,
                s,
                text,
                text[: text.index(GAP)],
                start + s["remaining"] - 0.25,
                lambda x: self.remember(s, x),
            )
            if matches(s, value):
                self.memory[self.key(s)] = value

        async def answer(self, s):
            text = layout(s)
            if (
                not substantial(text)
                or s["remaining"] < 1.25
                or any(e["action"] in ("wrong", "answer") for e in s["events"])
            ):
                return await super().answer(s)
            prefix = self.safe_prefix(s, text)
            if restore(text, prefix) and matches(s, prefix):
                return prefix
            loop = asyncio.get_running_loop()
            begin = loop.time()
            cutoff = begin + s["remaining"] - 0.62
            if hasattr(self, "record14"):
                self.record14["resumed"] = len(prefix) - text.index(GAP)

            async def continue_from_prefix():
                part = prefix
                for _ in range(2):
                    value = await stream(
                        self.model, s, text, part, cutoff, lambda x: self.remember(s, x)
                    )
                    if matches(s, value):
                        return value
                    next_part = self.safe_prefix(s, text)
                    if len(next_part) <= len(part) or loop.time() >= cutoff - 0.2:
                        break
                    part = next_part
                return ""

            # The previous submission path runs independently, also when no preview was received.
            aux = asyncio.create_task(continue_from_prefix())
            main = asyncio.create_task(super().answer(s))
            pending = {main, aux}
            try:
                while pending:
                    ready, pending = await asyncio.wait(
                        pending, return_when=asyncio.FIRST_COMPLETED
                    )
                    for job in (main, aux):
                        if job not in ready or job.cancelled():
                            continue
                        try:
                            result = job.result()
                        except (*MODEL_ERRORS, RuntimeError):
                            continue
                        if matches(s, result) and restore(text, result) == result:
                            if hasattr(self, "record14"):
                                self.record14["continued"] = job is aux
                            return result
                if not main.cancelled() and not main.exception() and matches(s, main.result()):
                    return main.result()
                raise RuntimeError("未得到完整的诗文")
            finally:
                for t in (main, aux):
                    t.cancel()
                await asyncio.gather(main, aux, return_exceptions=True)

    return _Namespace(
        ContinueVerse=ContinueVerse, key=key, packets=packets, prefix_of=prefix_of, stream=stream
    )


_m_continuation15 = _init_continuation15()
del _init_continuation15


def _init_format15():
    """Constrain only public punctuation and lengths. The model still generates every missing character."""

    import asyncio
    import re

    ContinueVerse = _m_continuation15.ContinueVerse
    packets = _m_continuation15.packets
    substantial = _m_segment14.substantial
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    GAP = _m_verse14.GAP
    layout = _m_verse14.layout
    matches = _m_verse14.matches
    restore = _m_verse14.restore

    def expression(text, prefix):
        if not text or GAP not in text:
            return ""
        end = text.rindex(GAP) + 1
        if len(prefix) >= end:
            return ""
        span = text[len(prefix) : end]
        if len(span) > 790 or not re.fullmatch(
            "[\u3400-\u9fff\U00020000-\U0002ffff，。！？：；＿、\n]+", span
        ):
            return ""
        pattern = re.sub(
            "＿+",
            lambda m: "[\u3400-\u9fff\U00020000-\U0002ffff]{" + str(len(m[0])) + "}",
            span,
        )
        return pattern.replace("\n", r"\n")

    async def guarded(model, s, text, prefix, end):
        rx = expression(text, prefix)
        if not rx:
            return ""
        request = packets(model, s, text, prefix)
        request.pop("stream")
        request["structured_outputs"] = {"regex": rx}
        try:
            async with asyncio.timeout_at(end):
                response = await model.client.post("chat/completions", json=request)
                response.raise_for_status()
                choice = response.json()["choices"][0]
                raw = choice["message"]["content"]
                if choice["finish_reason"] == "stop" and re.fullmatch(rx, raw):
                    return restore(text, prefix + raw)
        except (*MODEL_ERRORS, RuntimeError):
            pass
        return ""

    class Formatted(ContinueVerse):
        async def answer(self, s):
            text = layout(s)
            if (
                not substantial(text)
                or s["remaining"] < 2
                or any(x["action"] in ("wrong", "answer") for x in s["events"])
            ):
                return await super().answer(s)
            prefix = self.safe_prefix(s, text)
            if restore(text, prefix) and matches(s, prefix):
                return prefix
            if not expression(text, prefix):
                return await super().answer(s)
            if hasattr(self, "record14"):
                self.record14["resumed"] = len(prefix) - text.index(GAP)
            start = asyncio.get_running_loop().time()
            # Run the original R14 route in parallel. No answer is ever padded or truncated.
            basic = asyncio.create_task(super(ContinueVerse, self).answer(s))
            guarded_task = asyncio.create_task(
                guarded(self.model, s, text, prefix, start + s["remaining"] - 0.72)
            )
            pending = {basic, guarded_task}
            try:
                while pending:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for job in (basic, guarded_task):
                        if job not in done or job.cancelled():
                            continue
                        try:
                            answer = job.result()
                        except (*MODEL_ERRORS, RuntimeError):
                            continue
                        if matches(s, answer) and restore(text, answer) == answer:
                            if hasattr(self, "record14"):
                                self.record14["guided"] = job is guarded_task
                            return answer
                if not basic.cancelled() and not basic.exception() and matches(s, basic.result()):
                    return basic.result()
                raise RuntimeError("未得到完整的诗文")
            finally:
                basic.cancel()
                guarded_task.cancel()
                await asyncio.gather(basic, guarded_task, return_exceptions=True)

    return _Namespace(Formatted=Formatted, expression=expression, guarded=guarded)


_m_format15 = _init_format15()
del _init_format15
