"""Candidate rechecking and constraints for the current round."""

from types import SimpleNamespace as _Namespace
from .candidates import _m_assist14
from .candidates import _m_blocks17
from .programs import _m_countercase30
from .verse import _m_format15
from .candidates import _m_grid14
from .candidates import _m_jury14
from . import core as _m_student_agent
from .verse import _m_verse14
from .candidates import _m_word_review


def _init_canvas17():
    "A small matrix API. Only execute a command actually proposed by the assigned model.\n\nArguments are limited to the query grid, public example dimensions and (for a\npalette command) literal correspondences shown in these examples. No dynamic code.\n"

    import asyncio
    import json

    matrices = _m_grid14.matrices
    shape = _m_grid14.shape
    transform = _m_grid14.transform
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    grid = _m_student_agent.grid
    rejected_equivalent = _m_student_agent.rejected_equivalent

    TOOLS = {
        "A": "左右翻转",
        "B": "上下翻转",
        "C": "转置",
        "D": "顺时针旋转90度",
        "E": "逆时针旋转90度",
        "F": "旋转180度",
        "G": "沿副对角线翻转",
        "H": "逐色替换",
        "I": "整图重复平铺",
        "J": "放大每格",
        "K": "裁去全零外边",
        "L": "取左上角",
        "M": "取右上角",
        "N": "取左下角",
        "O": "取右下角",
        "P": "向右镜像拼接",
        "Q": "向下镜像拼接",
        "R": "每列非零向下靠拢",
        "S": "每行非零向左靠拢",
        "T": "四象限镜像拼接",
        "U": "最常见颜色单格",
        "V": "最少见颜色单格",
        "W": "每个非零格换成原图,零格换成等大零块",
        "X": "其余或不确定",
    }
    HEADER = "调用一项网格操作。根据输入到输出的例子选择指令，仅返回字母。"
    PREFIX = "指令："

    def command_prompt(mats, reverse=False):
        entries = list(TOOLS.items())
        if reverse:
            entries.reverse()
        table = " ".join(k + "=" + v for k, v in entries)
        pairs = list(zip(mats[:-1:2], mats[1:-1:2], strict=True))
        if reverse:
            pairs.reverse()
        lines = [HEADER, table]
        used = 0
        for a, b in pairs:
            desc = []
            for m in (a, b):
                h, w = shape(m)
                desc.append(
                    str(h) + "x" + str(w) + "\n" + "\n".join("".join(map(str, row)) for row in m)
                )
            block = "输入" + " 输出".join(desc).replace(" 输出", "\n输出")
            if used + len(block) > 4950:
                continue
            used += len(block)
            lines.append(block)
        # The tool selection is a function of demonstrations alone.
        return "\n".join(lines) if used else ""

    def parameters(key, pairs):
        if key == "H":
            palette = {}
            for a, b in pairs:
                if shape(a) != shape(b):
                    return None
                for ar, br in zip(a, b, strict=True):
                    for x, y in zip(ar, br, strict=True):
                        if palette.setdefault(x, y) != y:
                            return None
            if not any(x != y for x, y in palette.items()):
                return None
            return palette
        if key in ("I", "J"):
            scales = set()
            for a, b in pairs:
                h, w = shape(a)
                r, c = shape(b)
                if r % h or c % w:
                    return None
                scales.add((r // h, c // w))
            return scales.pop() if len(scales) == 1 and (1, 1) not in scales else None
        if key in ("L", "M", "N", "O"):
            sizes = {shape(b) for _, b in pairs}
            return sizes.pop() if len(sizes) == 1 else None
        return ()

    def operate(key, m, args):
        h, w = shape(m)
        if key == "A":
            return [r[::-1] for r in m]
        if key == "B":
            return m[::-1]
        if key == "C":
            return transform(m, "transpose")
        if key in ("D", "E"):
            return transform(m, "rotate", key == "E")
        if key == "F":
            return [r[::-1] for r in m[::-1]]
        if key == "G":
            return transform([r[::-1] for r in m[::-1]], "transpose")
        if key == "H":
            if any(x not in args for row in m for x in row):
                return None
            return [[args[x] for x in row] for row in m]
        if key in ("I", "J"):
            dh, dw = args
            if h * dh > 30 or w * dw > 30:
                return None
            if key == "I":
                return [row * dw for row in m] * dh
            return [[x for x in row for _ in range(dw)] for row in m for _ in range(dh)]
        if key == "K":
            nz = [(i, j) for i, row in enumerate(m) for j, x in enumerate(row) if x]
            if not nz:
                return None
            rows, cols = zip(*nz, strict=True)
            return [row[min(cols) : max(cols) + 1] for row in m[min(rows) : max(rows) + 1]]
        if key in ("L", "M", "N", "O"):
            r, c = args
            if r > h or c > w:
                return None
            start = h - r if key in ("N", "O") else 0
            col = w - c if key in ("M", "O") else 0
            return [row[col : col + c] for row in m[start : start + r]]
        if key in ("P", "T"):
            rows = [row + row[::-1] for row in m]
            return rows if key == "P" else rows + rows[::-1]
        if key == "Q":
            return m + m[::-1]
        if key == "R":
            cols = [[0] * col.count(0) + [x for x in col if x] for col in zip(*m, strict=True)]
            return transform(cols, "transpose")
        if key == "S":
            return [[x for x in row if x] + [0] * row.count(0) for row in m]
        if key in ("U", "V"):
            flat = [x for row in m for x in row]
            count = {x: flat.count(x) for x in set(flat)}
            value = (max if key == "U" else min)(count.values())
            top = [x for x, v in count.items() if v == value]
            return [top] if len(top) == 1 else None
        if key == "W" and h * h <= 30 and w * w <= 30:
            return [[x if n else 0 for n in row for x in sub] for row in m for sub in m]
        return None

    def execute(mats, key):
        if key not in TOOLS or key == "X" or len(mats) < 5 or len(mats) % 2 != 1:
            return ""
        pairs = list(zip(mats[:-1:2], mats[1:-1:2], strict=True))
        if len({tuple(map(tuple, a)) for a, _ in pairs}) < 2 or all(a == b for a, b in pairs):
            return ""
        args = parameters(key, pairs)
        if args is None or any(operate(key, a, args) != b for a, b in pairs):
            return ""
        result = operate(key, mats[-1], args)
        return json.dumps(result, separators=(",", ":")) if grid(result) else ""

    async def call(model, mats, end, twice=True):
        prompts = [command_prompt(mats, v) for v in ([False, True] if twice else [False])]
        if not all(prompts):
            return []
        payload = {
            "model": model.model,
            "max_tokens": 1,
            "temperature": 0,
            "prompt": [
                "<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n" + PREFIX
                for p in prompts
            ],
        }
        async with asyncio.timeout_at(end):
            resp = await model.client.post("completions", json=payload)
            resp.raise_for_status()
            replies = sorted(resp.json()["choices"], key=lambda x: x["index"])
            if [r["index"] for r in replies] != list(range(len(prompts))):
                return []
            return [str(r["text"]).strip() for r in replies]

    def checked(mats, commands):
        # A proposed tool must reproduce the full public examples. Never enumerate alternatives.
        valid = {x for k in commands if (x := execute(mats, k))}
        return valid.pop() if len(valid) == 1 else ""

    async def predict(model, state, end):
        mats = matrices(state["prompt"])
        if len(mats) < 5:
            return "", []
        try:
            commands = await call(model, mats, end)
            answer = checked(mats, commands)
            if answer and not rejected_equivalent(state, answer):
                return answer, commands
            return "", commands
        except (*MODEL_ERRORS, RuntimeError):
            return "", []

    return _Namespace(
        HEADER=HEADER,
        MODEL_ERRORS=MODEL_ERRORS,
        PREFIX=PREFIX,
        TOOLS=TOOLS,
        asyncio=asyncio,
        call=call,
        checked=checked,
        command_prompt=command_prompt,
        execute=execute,
        grid=grid,
        json=json,
        matrices=matrices,
        operate=operate,
        parameters=parameters,
        predict=predict,
        rejected_equivalent=rejected_equivalent,
        shape=shape,
        transform=transform,
    )


_m_canvas17 = _init_canvas17()
del _init_canvas17


def _init_safety15():
    """Use a completed preview only on the identical first attempt if final review stalls."""

    import asyncio

    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    clean = _m_student_agent.clean
    layout = _m_verse14.layout
    restore = _m_verse14.restore

    def usable(state, draft):
        if not isinstance(draft, str) or not draft.strip() or len(draft) > 32000:
            return ""
        if state["kind"] == "poem":
            return restore(layout(state), draft)
        return clean(state, draft)

    class CompletedPreview:
        async def answer(self, state):
            if (
                state.get("hint")
                or state["events"]
                or state["turn"] != 1
                or state["kind"] not in {"arc", "math", "picture", "riddle", "poem", "code"}
                or not self.memory
            ):
                return await super().answer(state)
            loop = asyncio.get_running_loop()
            end = loop.time() + state["remaining"] - 0.35
            candidate = usable(state, self.memory.get(self.key(state)))
            if not candidate:
                return await super().answer(state)
            try:
                if loop.time() < end:
                    async with asyncio.timeout_at(end):
                        answer = await super().answer(state)
                    if isinstance(answer, str) and answer.strip() and len(answer) <= 32000:
                        return answer
            except (*MODEL_ERRORS, RuntimeError, RecursionError):
                pass
            # The WebSocket handler owns revision validation. Its external cancellation
            # must always propagate, including while this deadline is being handled.
            if hasattr(self, "record14"):
                self.record14["used_preview15"] = True
            return candidate

    return _Namespace(CompletedPreview=CompletedPreview, usable=usable)


_m_safety15 = _init_safety15()
del _init_safety15


def _init_routing17():
    """Question-local tools. All optional work belongs to the current SDK callback."""

    import asyncio

    blocks17 = _m_blocks17
    canvas17 = _m_canvas17
    usable = _m_safety15.usable
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS

    def first_grid(s):
        return s["kind"] == "arc" and not s["events"] and not s.get("hint") and s["turn"] <= 1

    async def finish(*tasks):
        for job in tasks:
            job.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    class ToolGrid:
        use_command = True
        use_sections = True

        async def reset(self):
            await super().reset()
            self._grid_decision = None

        async def _predict_grid(self, state, limit):
            commands = await canvas17.predict(self.model, state, limit)
            result, keys = commands
            if keys:
                self._grid_decision = (self.key(state), result)
                self.record14["keys17"] = keys
                self.record14["verified17"] = bool(result)
            return result

        async def on_preview(self, state):
            if not self.use_command or not first_grid(state) or state["remaining"] < 0.45:
                return await super().on_preview(state)
            end = asyncio.get_running_loop().time() + min(1.1, state["remaining"] - 0.25)
            original = asyncio.create_task(super().on_preview(state))
            try:
                answer = await self._predict_grid(state, end)
                if not answer:
                    return await original
            finally:
                await finish(original)
            self.memory[self.key(state)] = answer

        async def answer(self, state):
            if not first_grid(state) or state["remaining"] < 0.8:
                return await super().answer(state)
            start = asyncio.get_running_loop().time()
            key = self.key(state)
            known = getattr(self, "_grid_decision", None)
            seen = bool(known and known[0] == key)
            if seen and known[1]:
                return known[1]
            command = self.use_command and not seen
            reserve = (
                self.use_sections
                and len(state["prompt"]) > 3000
                and not usable(state, self.memory.get(key))
                and state["remaining"] > 2
            )
            if not command and not reserve:
                return await super().answer(state)
            end = start + state["remaining"] - 0.4
            direct = asyncio.create_task(super().answer(state))
            jobs = [direct]
            backup = None
            try:
                if command:
                    value = await self._predict_grid(state, min(start + 0.92, end))
                    if value:
                        return value
                if reserve and not (
                    direct.done()
                    and not direct.cancelled()
                    and not direct.exception()
                    and direct.result()
                ):
                    backup = asyncio.create_task(blocks17.collect(self.model, state, end - 0.18))
                    jobs.append(backup)
                try:
                    async with asyncio.timeout_at(end):
                        result = await direct
                    if result:
                        return result
                except (*MODEL_ERRORS, RuntimeError):
                    pass
                if backup and (value := await backup):
                    self.record14["section17"] = True
                    return value
                raise RuntimeError("本题未能取得完整矩阵")
            finally:
                await finish(*jobs)

    return _Namespace(ToolGrid=ToolGrid, finish=finish, first_grid=first_grid)


_m_routing17 = _init_routing17()
del _init_routing17


def _init_numbers26():
    """Order-balanced numerical help turns. Keep independently solved drafts when supported."""

    import asyncio
    import re
    from decimal import Decimal

    ballot = _m_jury14.ballot
    pooled = _m_jury14.pooled
    finish = _m_routing17.finish
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    match_choice = _m_student_agent.match_choice
    prefixed = _m_student_agent.prefixed
    rejected_equivalent = _m_student_agent.rejected_equivalent

    NUMBER = r"[+-]?(?:\d{1,15}(?:\.\d{1,12})?|\.\d{1,12})"
    PAIR = re.compile(rf"(?m)^[ \t]*[（(]?([A-D])[.)、：:）][ \t]*({NUMBER})°?[ \t]*$")

    def options(s):
        hint = s.get("hint")
        if (
            s["kind"] != "math"
            or not isinstance(hint, str)
            or not 1 <= len(hint) <= 3000
            or s["turn"] != 1
            or s["remaining"] < 3.2
            or any(e.get("action") != "help" for e in s["events"])
        ):
            return {}
        pairs = PAIR.findall(hint)
        if (
            len(pairs) != 4
            or {k for k, _ in pairs} != set("ABCD")
            or len({Decimal(v) for k, v in pairs}) != 4
        ):
            return {}
        if re.search(r"(?m)^[ \t]*[（(]?[E-Z][.)、：:）]", hint):
            return {}
        return dict(pairs)

    def question(text):
        q = text.replace("<|", "＜|").strip().splitlines()
        if (
            len(q) > 1
            and len(q[-1]) <= 56
            and re.match(r"^(?:请)?(?:按题意求解，)?(?:仅|只)(?:回答|输出|写)", q[-1])
        ):
            q.pop()
        return "\n".join(q)

    async def reason(model, s, values):
        prompt = (
            question(s["prompt"])
            + "\n可选的数值为 "
            + "、".join(values)
            + "。根据图片核查数据和单位，先列一个简短计算过程，最后一行用“结果：”加唯一的数值，不要字母或单位。"
        )
        response = await prefixed(model, prompt, "计算：", image=s.get("image", ""), cap=136)
        m = re.search(rf"\n结果[：:]\s*({NUMBER})°?\s*[。]?$", response)
        return match_choice(s, m[1]) if m else ""

    async def evidence(model, s, pairs, end):
        values = sorted(pairs.values(), key=Decimal)
        query = (
            question(s["prompt"])
            + "\n根据图中数据计算，比较所有数值选项，选出题目所求的值。只输出对应字母。"
        )

        async def one(index):
            try:
                async with asyncio.timeout_at(end):
                    if index == 4:
                        return await reason(model, s, values)
                    row = await ballot(
                        model, query, values[index:] + values[:index], s.get("image", "")
                    )
                    return {k: row[v] for k, v in pairs.items()} if row else {}
            except (
                *MODEL_ERRORS,
                RuntimeError,
                IndexError,
                AttributeError,
                RecursionError,
            ):
                return "" if index == 4 else {}

        *rows, calc = await asyncio.gather(*(one(i) for i in range(5)))
        scores = pooled(rows, "log") if all(rows) else {}
        best = max(scores, key=scores.get) if scores else ""
        return {
            "top": best,
            "prob": scores.get(best, 0),
            "count": sum(bool(r) and max(r, key=r.get) == best for r in rows),
            "calculated": calc,
        }

    def revise(info, rule):
        initial = info["original"]
        best = info["top"]
        if not best or best == initial or rule == "keep":
            return initial
        if info["draft"] == initial and initial:
            return initial
        if info["calculated"] and info["calculated"] != best:
            return initial
        if info["count"] < 3:
            return initial
        if rule == "dual":
            return best if info["calculated"] == best and info["prob"] >= 0.45 else initial
        if rule == "stable":
            return best if info["prob"] >= 0.6 or info["calculated"] == best else initial
        raise ValueError(rule)

    class Numbers:
        number_rule = "keep"
        inspect26 = False

        async def answer(self, s):
            pairs = options(s)
            if not pairs or (self.number_rule == "keep" and not self.inspect26):
                return await super().answer(s)
            before = dict(s, hint=None, events=[])
            draft = match_choice(s, self.memory.get(self.key(before), ""))
            loop = asyncio.get_running_loop()
            end = loop.time() + s["remaining"] - 0.58
            job = asyncio.create_task(
                evidence(self.model, s, pairs, min(loop.time() + 2.45, end - 0.25))
            )
            try:
                initial = ""
                try:
                    async with asyncio.timeout_at(end):
                        initial = await super().answer(s)
                except (*MODEL_ERRORS, RuntimeError, RecursionError):
                    pass
                if loop.time() < end:
                    info = await job
                    info.update(original=initial, draft=draft)
                    if self.inspect26:
                        self.record14["numbers26"] = info
                    picked = revise(info, self.number_rule)
                    if picked in pairs and not rejected_equivalent(s, picked):
                        self.record14["changed26"] = picked != initial
                        return picked
                if initial:
                    return initial
                raise RuntimeError("未获得完整选项")
            finally:
                await finish(job)

    return _Namespace(Numbers=Numbers, options=options, question=question)


_m_numbers26 = _init_numbers26()
del _init_numbers26


def _init_recheck22():
    """Optional second recitation for incomplete drafts. Only the visible text is fixed."""

    import asyncio
    import re

    expression = _m_format15.expression
    guarded = _m_format15.guarded
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    GAP = _m_verse14.GAP
    layout = _m_verse14.layout
    matches = _m_verse14.matches
    restore = _m_verse14.restore

    def highlight(mask):
        # Include a few intact phrases without adjoining words across a hole.
        spans = re.findall(r"[\u3400-\u9fff\U00020000-\U0002ffff]{2,}", mask)
        focus = sorted(dict.fromkeys(spans), key=lambda v: -len(v))[:6]
        return "、".join(focus)[:72]

    class Recheck:
        async def answer(self, s):
            text = layout(s)
            prefix = text.partition(GAP)[0]
            if (
                not text
                or s["turn"] != 1
                or s["events"]
                or s.get("hint")
                or s["remaining"] < 3
                or text.count(GAP) < 12
                or not expression(text, prefix)
                or restore(text, self.memory.get(self.key(s), ""))
            ):
                return await super().answer(s)
            # Keep the original request identical. Never override a full, aligned answer.
            clue = highlight(text)
            prompt = ("根据原诗中可见的词句「" + clue + "」辨别篇目。\n" if clue else "") + s[
                "prompt"
            ]
            end = asyncio.get_running_loop().time() + s["remaining"] - 0.78
            task = asyncio.create_task(
                guarded(self.model, dict(s, prompt=prompt), text, prefix, end)
            )
            try:
                try:
                    result = await super().answer(s)
                except (*MODEL_ERRORS, RuntimeError):
                    result = ""
                if result and restore(text, result) == result and matches(s, result):
                    return result
                revised = await task
                if revised and restore(text, revised) == revised and matches(s, revised):
                    self.record14["fixed22"] = True
                    return revised
                if result:
                    return result
                raise RuntimeError("无法取得完整诗文")
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    return _Namespace(Recheck=Recheck, highlight=highlight)


_m_recheck22 = _init_recheck22()
del _init_recheck22


def _init_symbols22():
    """Accept alternate single-character blanks only under an explicit fixed-width contract."""

    import re

    MARKERS = "_□○"

    def convert(text):
        header, sep, body = text.partition("\n")
        if not sep or "诗经" not in header or len(header) > 160 or not 1 <= body.count("\n") <= 120:
            return text
        if not re.fullmatch(
            r"[\u3400-\u9fff\U00020000-\U0002ffff，。！？；：、‘’“”《》\n\r_□○]+", body
        ):
            return text
        used = [c for c in MARKERS if c in body]
        if len(used) != 1 or not any(c.isalnum() for c in body):
            return text
        mark = used[0]
        if re.search(
            "不一定|不代表|若干|多个字|不等长|不表示|未必|并非|不止|不只|不对应|不是|并不|不能|长度不",
            header,
        ):
            return text
        pattern = (
            r"(?:每个|每一处|一个|每处|每一个)\s*[「“]?"
            + re.escape(mark)
            + r"[」”]?\s*(?:均|都|恰好|只)?(?:表示|对应|代表|占|代替|遮住)(?:一|1)(?:个)?(?:汉)?字"
        )
        if not re.search(pattern, header):
            return text
        return header + sep + body.replace(mark, "＿")

    def adapted(s):
        if s["kind"] != "poem":
            return s
        field = "hint" if s.get("hint") else "prompt"
        current = s[field]
        edited = convert(current)
        return s if edited == current else dict(s, **{field: edited})

    class Symbols:
        def key(self, s):
            return super().key(adapted(s))

        async def answer(self, state):
            return await super().answer(adapted(state))

        async def on_preview(self, state):
            return await super().on_preview(adapted(state))

        async def should_help(self, state):
            return await super().should_help(adapted(state))

    return _Namespace(Symbols=Symbols, adapted=adapted)


_m_symbols22 = _init_symbols22()
del _init_symbols22


def _init_words33():
    """Question-conditioned clues, independent phrase completion and order-balanced contrast."""

    import asyncio
    import math
    import re
    from collections import Counter

    ballot = _m_jury14.ballot
    pooled = _m_jury14.pooled
    finish = _m_routing17.finish
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    clean = _m_student_agent.clean
    prefixed = _m_student_agent.prefixed
    rejected_equivalent = _m_student_agent.rejected_equivalent
    parse = _m_word_review.parse

    def acceptable(s, text):
        if not text:
            return ""
        value = parse(s, text) if s["kind"] == "riddle" else clean(s, text)
        if (
            not value
            or len(value) > 24
            or re.search(r"[<>：:？?【】]|答案|选项", value)
            or rejected_equivalent(s, value)
        ):
            return ""
        if s["kind"] == "picture" and (
            (s.get("hint") and len(s["hint"]) == 1 and not value.startswith(s["hint"]))
            or not re.fullmatch(r"[\u3400-\u9fff]{4}", value)
        ):
            return ""
        return value

    def prompt(s):
        if s["kind"] == "riddle":
            line = re.sub(r"^脑筋急转弯[：:]\s*", "", s["prompt"])
            return re.split(r"\s+(?:只|请只|请简短)", line)[0].strip().replace("<|", "＜|")
        h = s.get("hint")
        return s["prompt"].replace("<|", "＜|") + (
            " 已知首字是" + h + "。" if h and len(h) == 1 else ""
        )

    async def idioms(model, s, q):
        img = s.get("image", "")
        text = await prefixed(
            model,
            "逐个识别画面上的四个符号，用四个短词按顺序描述，逗号分隔。不要猜成语。",
            "图标：",
            image=img,
            cap=52,
        )
        if not text or len(text) > 98 or "\n" in text or "<" in text:
            return []
        key = s.get("hint") or ""

        async def complete(which):
            context = (
                "请把上述图标翻译成成语，留意谐音。只返回四个汉字。"
                if which
                else "四幅图共同暗示的四字熟语是什么？"
            )
            start = "谜底：" + key
            answer = await prefixed(
                model,
                text + "\n" + context + "\n" + q,
                start,
                image=img if which else "",
                cap=20,
            )
            return acceptable(s, answer.removeprefix("谜底："))

        return await asyncio.gather(*(complete(i) for i in range(2)))

    async def completions(model, s, q):
        prompts = [
            "趣味问答\n问：" + q + "\n答：",
            "脑筋急转弯大全\n题目：" + q + "\n答案：",
            "谜面：" + q + "\n谜底：",
        ]
        response = await model.client.post(
            "completions",
            json={
                "model": model.model,
                "prompt": prompts,
                "temperature": 0,
                "max_tokens": 36,
                "stop": ["\n", "<|endoftext|>", "<|im_end|>", "。"],
            },
        )
        response.raise_for_status()
        choices = response.json()["choices"]
        if len(choices) != len(prompts):
            return []
        return [acceptable(s, r["text"]) for r in choices if r.get("finish_reason") == "stop"]

    async def clues(model, s, end):
        q = prompt(s)
        puzzle = s["kind"] == "riddle"

        async def one(which):
            try:
                async with asyncio.timeout_at(end):
                    if which == 0:
                        if puzzle:
                            return await completions(model, s, q)
                        return await idioms(model, s, q)
                    if puzzle:
                        lead = "问：" + q + "\n"
                        task = (
                            "按最平常的用语回答上面的疑问，只给出常见事物或最简理由。"
                            if which == 1
                            else "写出流传最广的脑筋急转弯标准答案，保留笑点。只写谜底。"
                        )
                    else:
                        lead = q + "\n"
                        task = (
                            "把每个图标替换为一个汉字，按原来次序念一遍，写出四字谜底。"
                            if which == 1
                            else "从画面提炼人物、动作和关键含义，用最贴切的四字成语概括。"
                        )
                    prefix = "答：" if puzzle else ("成语：" + (s.get("hint") or ""))
                    out = await prefixed(
                        model, lead + task, prefix, image=s.get("image", ""), cap=45
                    )
                    return [acceptable(s, out.removeprefix("成语："))]
            except (
                *MODEL_ERRORS,
                RuntimeError,
                AttributeError,
                IndexError,
                RecursionError,
            ):
                return []

        guesses = await asyncio.gather(*(one(i) for i in range(3)))
        return [item for group in guesses for item in group if item]

    async def preference(model, s, options, end):
        query = "下面哪个候选能准确回答问题并解释全部关键线索？只选一个字母。\n"

        async def one(visible, reverse):
            names = options[::-1] if reverse else options
            label = prompt(s) if visible or s["kind"] == "picture" else "脑筋急转弯"
            try:
                async with asyncio.timeout_at(end):
                    return await ballot(
                        model, query + label, names, s.get("image", "") if visible else ""
                    )
            except (*MODEL_ERRORS, RuntimeError, RecursionError):
                return {}

        rows = await asyncio.gather(*(one(i, j) for i in (True, False) for j in (False, True)))
        if not all(rows):
            return {}
        evidence = pooled(rows[:2], "log")
        prior = pooled(rows[2:], "log")
        return {k: (evidence[k], prior[k], min(row[k] for row in rows[:2])) for k in options}

    def select(regular, items, table):
        if not items or not table or regular not in table:
            return regular
        counts = Counter(items)

        def score(k):
            p, q, _ = table[k]
            return math.log(0.015 + p) - 0.45 * math.log(0.015 + q) + 0.5 * math.log(1 + counts[k])

        best = max(table, key=score)
        strength, _, low = table[best]
        if best == regular or score(best) - score(regular) < 1 or strength < 0.58 or low < 0.33:
            return regular
        if counts[regular] and counts[best] <= counts[regular]:
            return regular
        return best

    class Clues:
        review27 = frozenset()
        inspect27 = False

        async def answer(self, s):
            k = s["kind"]
            if (
                k not in self.review27
                or s["turn"] != 1
                or s["remaining"] < 3.8
                or any(e["action"] != "help" for e in s["events"])
            ):
                return await super().answer(s)
            if k == "picture" and (
                not s.get("image")
                or not re.search("四字|四个字", s["prompt"])
                or len(s.get("hint") or "") > 1
            ):
                return await super().answer(s)
            loop = asyncio.get_running_loop()
            start = loop.time()
            stop = start + s["remaining"] - 0.65
            job = asyncio.create_task(clues(self.model, s, min(stop - 0.85, start + 2.1)))
            try:
                initial = await super().answer(s)
                if not initial or loop.time() + 0.2 > stop:
                    return initial
                items = await job
                vals = list(dict.fromkeys([initial, *items]))
                if len(vals) <= 1:
                    return initial
                table = await preference(self.model, s, vals, min(stop, loop.time() + 0.95))
                candidate = select(initial, items, table)
                if self.inspect27:
                    self.record14["clues27"] = {
                        "original": initial,
                        "items": items,
                        "table": table,
                    }
                self.record14["changed27"] = initial != candidate
                return candidate
            finally:
                await finish(job)

    return _Namespace(clues=clues)


_m_words33 = _init_words33()
del _init_words33


def _init_rebound46():
    """Second answers. Separate the previous submission from the independent proposal prompts."""

    import asyncio
    import json
    from collections import Counter
    from decimal import Decimal, InvalidOperation

    bounded = _m_assist14.bounded
    dimensions = _m_blocks17.dimensions
    patch_imports = _m_countercase30.patch_imports
    expression = _m_format15.expression
    guarded = _m_format15.guarded
    matrices = _m_grid14.matrices
    ballot = _m_jury14.ballot
    pooled = _m_jury14.pooled
    options = _m_numbers26.options
    question = _m_numbers26.question
    highlight = _m_recheck22.highlight
    finish = _m_routing17.finish
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    clean = _m_student_agent.clean
    grid = _m_student_agent.grid
    match_choice = _m_student_agent.match_choice
    rejected_equivalent = _m_student_agent.rejected_equivalent
    adapted = _m_symbols22.adapted
    GAP = _m_verse14.GAP
    layout = _m_verse14.layout
    restore = _m_verse14.restore
    clues = _m_words33.clues

    def allowed46(state):
        pairs = options(dict(state, turn=1, events=[]))
        if not pairs:
            return {}
        skip = set()
        for e in state["events"]:
            if e["action"] != "answer":
                continue
            raw = str(e.get("value") or "").strip()[:90]
            letter = clean(state, raw)
            if letter in pairs:
                skip.add(letter)
            numeric = clean(dict(state, hint=None), raw)
            if numeric:
                try:
                    skip.update(k for k, v in pairs.items() if Decimal(v) == Decimal(numeric))
                except InvalidOperation:
                    pass
        return {k: v for k, v in pairs.items() if k not in skip}

    async def select46(model, state, prior):
        values = allowed46(state)
        if not values:
            return "", False
        draft = match_choice(state, prior)
        q = (
            question(state["prompt"])
            + "\nList the correct numerical result by option letter. Read the diagram carefully and check units."
        )
        names = list(values.values())
        if len(names) == 1:
            return next(iter(values)), True
        rows = await asyncio.gather(
            *(
                ballot(model, q, names[i:] + names[:i], state.get("image", ""))
                for i in range(len(names))
            )
        )
        scores = pooled(rows, "log")
        if not scores:
            return (draft if draft in values else next(iter(values))), False
        best = max(values, key=lambda k: scores[values[k]])
        agree = sum(bool(row) and max(row, key=row.get) == values[best] for row in rows)
        solid = (agree == len(rows) and scores[values[best]] >= 0.66) or (
            draft == best and agree >= 2
        )
        return best, solid

    def spatial46(state):
        # A final estimate for shape-changing grids. Use only the demo outputs and test input.
        mats = matrices(state["prompt"])
        if not mats or len(mats) > 15:
            return ""
        gold = mats[1:-1:2]
        h, w = dimensions(mats) or Counter((len(m), len(m[0])) for m in gold).most_common(1)[0][0]
        if not (1 <= h <= 30 and 1 <= w <= 30):
            return ""
        query = mats[-1]

        def resize(m):
            return [[m[i * len(m) // h][j * len(m[0]) // w] for j in range(w)] for i in range(h)]

        def distance(pair):
            a, _ = pair
            return abs(len(a) - len(query)) + abs(len(a[0]) - len(query[0]))

        training = sorted(zip(mats[:-1:2], gold, strict=True), key=distance)
        for value in [resize(query), *(resize(b) for a, b in training)]:
            s = json.dumps(value, separators=(",", ":"))
            if grid(value) and not rejected_equivalent(state, s):
                return s
        return ""

    async def proposals46(model, state, end, preview):
        k = state["kind"]
        neutral = dict(state, events=[], turn=1)
        if k == "arc":
            return spatial46(state), False
        if k == "math" and state.get("hint"):
            return await select46(model, state, preview)
        if k == "poem":
            s = adapted(neutral)
            text = layout(s)
            prefix = text.partition(GAP)[0]
            if expression(text, prefix):
                prompt = (
                    "请根据已知诗句「"
                    + highlight(text)
                    + "」按原序默写，保持标点和段落。\n"
                    + s["prompt"]
                )
                value = await guarded(model, dict(s, prompt=prompt), text, prefix, end)
                if (
                    value
                    and restore(text, value) == value
                    and not rejected_equivalent(state, value)
                ):
                    return value, True
            return "", False
        if k in ("picture", "riddle"):
            guesses = await clues(model, state, end)
        else:
            styles = ("guard", "simple") if k == "code" else ("guard", "note")
            guesses = await asyncio.gather(
                *(bounded(model, neutral, style, end) for style in styles)
            )
        accepted = []
        for x in guesses:
            if k == "code" and x:
                x = patch_imports(neutral, x)
            if x and not rejected_equivalent(state, x):
                accepted.append(x)
        if not accepted:
            return "", False
        best, count = Counter(accepted).most_common(1)[0]
        return best, count >= 2

    class Rebound46:
        prefer46 = frozenset(("picture", "riddle", "math", "poem"))
        supported46 = frozenset(("picture", "riddle", "math", "poem", "arc", "code"))
        diagnostics46 = False

        async def answer(self, state):
            k = state["kind"]
            if k not in self.supported46 or state["turn"] != 2 or state["remaining"] < 1.25:
                return await super().answer(state)
            actions = {e["action"] for e in state["events"]}
            if "wrong" not in actions:
                if "timeout" in actions and "answer" not in actions:
                    return await super().answer(
                        dict(
                            state,
                            turn=1,
                            events=[e for e in state["events"] if e["action"] == "help"],
                        )
                    )
                return await super().answer(state)

            model = self._handles34.get(k, self.model)
            t = asyncio.get_running_loop().time()
            cap = {"code": 6.5, "math": 2.7, "poem": 7.6, "arc": 0.20}.get(k, 2.1)
            end = t + min(cap, state["remaining"] - 0.95)
            prior = self.memory.get(self.key(dict(state, turn=1, hint=None, events=[])), "")

            async def another():
                try:
                    async with asyncio.timeout_at(end):
                        return await proposals46(model, state, end, prior)
                except (
                    *MODEL_ERRORS,
                    RuntimeError,
                    ValueError,
                    RecursionError,
                    KeyError,
                    IndexError,
                    TypeError,
                    ArithmeticError,
                    AttributeError,
                ):
                    return "", False

            task = asyncio.create_task(another())
            try:
                try:
                    first = await super().answer(state)
                except (*MODEL_ERRORS, RuntimeError, RecursionError):
                    first = ""
                options46 = allowed46(state) if k == "math" and state.get("hint") else {}
                if first and (
                    rejected_equivalent(state, first) or (options46 and first not in options46)
                ):
                    first = ""
                backup, solid = await task
                if self.diagnostics46:
                    self.record14["base46"] = first
                    self.record14["alt46"] = backup
                    self.record14["solid46"] = solid
                aligned = first and k == "poem" and restore(layout(adapted(state)), first) == first
                better = k in self.prefer46 and solid and not aligned
                if backup and (not first or better) and not rejected_equivalent(state, backup):
                    self.record14["used46"] = "replace" if first else "rescue"
                    return backup
                if first:
                    return first
                raise RuntimeError("No valid non-repeated response")
            finally:
                await finish(task)

    return _Namespace(Rebound46=Rebound46, allowed46=allowed46)


_m_rebound46 = _init_rebound46()
del _init_rebound46


def _init_different46():
    """If a second attempt converges to the rejected answer, request a different legal string."""

    import asyncio
    import re
    from decimal import Decimal

    Rebound46 = _m_rebound46.Rebound46
    allowed46 = _m_rebound46.allowed46
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    build_prompt = _m_student_agent.build_prompt
    clean = _m_student_agent.clean
    rejected_equivalent = _m_student_agent.rejected_equivalent
    parse = _m_word_review.parse

    def except46(text, ranges, lo, hi):
        # Build a finite alternation without negative lookahead. No untrusted regex fragments.
        def symbol(skip=None):
            spans = []
            for a, b in ranges:
                if skip is None or not a <= skip <= b:
                    spans.append(a + "-" + b)
                else:
                    if a < skip:
                        spans.append(a + "-" + chr(ord(skip) - 1))
                    if skip < b:
                        spans.append(chr(ord(skip) + 1) + "-" + b)
            return "[" + "".join(spans) + "]"

        def repeat(a, b):
            return "" if b == 0 else symbol() + "{" + str(a) + "," + str(b) + "}"

        if not lo <= len(text) <= hi or not re.fullmatch(repeat(lo, hi), text):
            return repeat(lo, hi)
        opts = []
        if lo < len(text):
            opts.append(repeat(lo, len(text) - 1))
        if len(text) < hi:
            opts.append(text + repeat(1, hi - len(text)))
        for i, c in enumerate(text):
            opts.append(text[:i] + symbol(c) + repeat(max(0, lo - i - 1), hi - i - 1))
        return "(" + "|".join(opts) + ")"

    def different46(s):
        kind = s["kind"]
        bad = next((e.get("value") or "" for e in s["events"] if e["action"] == "answer"), "")
        if kind == "math":
            if s.get("hint"):
                keys = allowed46(s)
                return ("答案：", "[" + "".join(keys) + "]") if keys else ("", "")
            n = clean(s, bad)
            if n and len(n) <= 15 and Decimal(n) == int(Decimal(n)):
                target = str(abs(int(Decimal(n))))
                whole = except46(target, [("0", "9")], 1, 9)
                suffix = r"(\.[0-9]{1,5})?"
                return "答案：", "-?" + whole + suffix
            return "答案：", r"-?[0-9]{1,8}(\.[0-9]{1,5})?"
        chars = [("一", "鿿")]
        if kind == "picture":
            h = s.get("hint") or ""
            prefix = h if re.fullmatch("[一-鿿]", h) else ""
            lo, hi = (4, 4) if "四字" in s["prompt"] else (2, 10)
            return "答案：" + prefix, except46(
                clean(s, bad).removeprefix(prefix),
                chars,
                lo - len(prefix),
                hi - len(prefix),
            )
        if kind == "riddle":
            return "谜底：", except46(parse(s, bad), chars + [("0", "9")], 1, 14)
        return "", ""

    async def retry46(model, state):
        prefix, rx = different46(state)
        if not rx:
            return ""
        current = dict(state, events=[])
        prompt = (
            build_prompt(current).replace("<|", "＜|")
            + "\n上一队已经答错。换一种理解，重新作答。给出不同的简短答案。"
        )
        parts = [{"type": "text", "text": prompt}]
        if state.get("image"):
            parts.append({"type": "image_url", "image_url": {"url": state["image"]}})
        response = await model.client.post(
            "chat/completions",
            json={
                "model": model.model,
                "messages": [
                    {"role": "user", "content": parts},
                    {"role": "assistant", "content": prefix},
                ],
                "temperature": 0,
                "max_tokens": 50,
                "structured_outputs": {"regex": rx},
                "continue_final_message": True,
                "add_generation_prompt": False,
            },
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        text = choice["message"]["content"]
        if choice["finish_reason"] != "stop" or not re.fullmatch(rx, text):
            return ""
        if state["kind"] == "picture":
            text = prefix.removeprefix("答案：") + text
        value = clean(state, text)
        return value if value and not rejected_equivalent(state, value) else ""

    class Different46(Rebound46):
        async def answer(self, state):
            if (
                state["kind"] not in ("riddle", "picture", "math")
                or state["turn"] != 2
                or not any(e["action"] == "wrong" for e in state["events"])
            ):
                return await super().answer(state)
            loop = asyncio.get_running_loop()
            end = loop.time() + state["remaining"] - 0.65
            try:
                return await super().answer(state)
            except RuntimeError:
                if loop.time() + 0.15 < end:
                    try:
                        async with asyncio.timeout_at(end):
                            model = self._handles34.get(state["kind"], self.model)
                            extra = await retry46(model, state)
                            if extra:
                                self.record14["different46"] = True
                                return extra
                    except (
                        *MODEL_ERRORS,
                        ArithmeticError,
                        ValueError,
                        KeyError,
                        IndexError,
                        AttributeError,
                        TypeError,
                        RuntimeError,
                    ):
                        pass
                raise

    return _Namespace(Different46=Different46, except46=except46)


_m_different46 = _init_different46()
del _init_different46
