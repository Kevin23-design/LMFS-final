"""Candidate generation and voting across task-specific representations."""

from types import SimpleNamespace as _Namespace
from . import core as _m_student_agent


def _init_grid14():
    """Re-express the current public grid. Candidates are always whole predictions from our model."""

    import json
    import re
    from collections import Counter

    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    clean = _m_student_agent.clean
    compact_input = _m_student_agent.compact_input
    grid = _m_student_agent.grid
    rejected_equivalent = _m_student_agent.rejected_equivalent

    VIEWS = ("compact", "transpose", "reverse", "colors", "flip", "rotate", "native")

    def matrices(text):
        if "--Test Input--" not in text or len(text) > 75000:
            return []
        try:
            values = [json.loads(x) for x in re.findall(r"(?m)^[ \t]*(\[\[.*?\]\])[ \t]*$", text)]
        except (ValueError, RecursionError):
            return []
        return (
            values
            if 3 <= len(values) <= 31 and len(values) % 2 and all(grid(g) for g in values)
            else []
        )

    def transform(m, view, undo=False):
        if view == "transpose":
            return [list(row) for row in zip(*m, strict=True)]
        if view == "colors":
            return [[10 - x if x else 0 for x in row] for row in m]
        if view == "flip":
            return [row[::-1] for row in m]
        if view == "rotate":
            return [
                list(row) for row in (zip(*m, strict=True) if undo else zip(*m[::-1], strict=True))
            ][:: (-1 if undo else 1)]
        return m

    def prepare(mats, view):
        if not mats or view not in VIEWS:
            return ""
        arr = [transform(m, view) for m in mats]
        pairs = list(zip(arr[:-1:2], arr[1:-1:2], strict=True))
        if view == "reverse":
            pairs.reverse()

        def fmt(m):
            return json.dumps(m, separators=(",", ":"))

        text = "根据输入输出示例推断变换规律。只返回测试输入对应的 JSON 二维数字矩阵。\n--Training Examples--\n"
        for i, (a, b) in enumerate(pairs):
            text += f"--Example {i}--\nINPUT:\n{fmt(a)}\nOUTPUT:\n{fmt(b)}\n"
        text += (
            "--End of Training Examples--\n--Test Input--\n"
            + fmt(arr[-1])
            + "\n--End of Test Input--"
        )
        return text if view in ("native", "reverse", "transpose") else compact_input(text)

    def unview(s, raw, view):
        candidate = clean(s, raw)
        if not candidate:
            return ""
        restored = transform(json.loads(candidate), view, True)
        text = json.dumps(restored, separators=(",", ":"))
        return "" if rejected_equivalent(s, text) else text

    def shape(g):
        return len(g), len(g[0])

    def structural(mats):
        if not mats:
            return set()
        given = list(zip(mats[:-1:2], mats[1:-1:2], strict=True))
        if len(given) < 2:
            return set()
        proposals = set()
        for swap in (False, True):

            def dims(m, flip=swap):
                h, w = shape(m)
                return (w, h) if flip else (h, w)

            if all(dims(a) == shape(b) for a, b in given):
                proposals.add(dims(mats[-1]))
            dh, dw = zip(*[(shape(b)[0] - dims(a)[0], shape(b)[1] - dims(a)[1]) for a, b in given])
            if len(set(dh)) == len(set(dw)) == 1:
                h, w = dims(mats[-1])
                proposals.add((h + dh[0], w + dw[0]))
        fixed = {shape(b) for a, b in given}
        if len(fixed) == 1:
            proposals.update(fixed)
        return {(h, w) for h, w in proposals if 0 < h <= 30 and 0 < w <= 30}

    def medoid(candidates, expected, mode):
        # Prefer a complete predicted grid. No per-cell synthesis or hard-coded answer.
        valid = [x for x in candidates if x]
        if not valid:
            return ""
        if mode == "mode":
            return Counter(valid).most_common(1)[0][0]
        matrices = {v: json.loads(v) for v in valid}
        options = [v for v in valid if shape(matrices[v]) in expected] or valid
        if mode == "repair":
            return options[0]
        if mode == "shape":
            return Counter(options).most_common(1)[0][0]
        if mode != "medoid":
            raise ValueError(mode)

        def similarity(a, b):
            if a == b:
                return 1
            if shape(a) != shape(b):
                return 0
            h, w = shape(a)
            same = sum(x == y for ar, br in zip(a, b) for x, y in zip(ar, br))
            return 0.65 * same / (h * w)

        return max(
            options,
            key=lambda x: sum(similarity(matrices[x], matrices[y]) for y in options),
        )

    async def predict(model, s, mats, view):
        q = prepare(mats, view)
        if not q or len(q) > 14500:
            return ""
        try:
            result = await model.generate(q, text_only=True, max_tokens=1050, temperature=0)
            return unview(s, result, view)
        except (*MODEL_ERRORS, ValueError):
            return ""

    return _Namespace(
        matrices=matrices,
        predict=predict,
        prepare=prepare,
        shape=shape,
        structural=structural,
        transform=transform,
        unview=unview,
    )


_m_grid14 = _init_grid14()
del _init_grid14


def _init_word_review():
    """Optional R4 riddle review. Use only a completed short answer within the budget."""

    import asyncio
    import re

    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    build_prompt = _m_student_agent.build_prompt
    clean = _m_student_agent.clean
    prefixed = _m_student_agent.prefixed

    def parse(state, raw):
        value = clean(state, raw)
        text = re.split(r"解析|解释|因为|[（(。！；]", value)[0].strip("*， 、\t\n“”")
        text = re.sub(r"^(?:答案是|谜底是|是：|答：|谜底：|答案：|答案:|答:)", "", text)
        return text if text and len(text) <= 27 and "<" not in text else ""

    async def review(model, state, seconds=3.8):
        try:
            async with asyncio.timeout(seconds):
                raw = await prefixed(model, build_prompt(state), "<think>\n", cap=192)
                if "</think>" in raw:
                    return parse(state, raw.rsplit("</think>", 1)[1])
        except MODEL_ERRORS:
            pass
        return ""

    class WordReview:
        async def answer(self, state):
            if (
                state["kind"] != "riddle"
                or state.get("hint")
                or state["events"]
                or state.get("turn") != 1
                or state["remaining"] < 2
            ):
                return await super().answer(state)
            task = asyncio.create_task(
                review(self.model, state, min(3.8, state["remaining"] - 0.8))
            )
            try:
                try:
                    regular = await super().answer(state)
                except RuntimeError:
                    regular = ""
                answer = await task or regular
                if not answer:
                    raise RuntimeError("限时内没有得到完整谜底")
                return answer
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    return _Namespace(parse=parse)


_m_word_review = _init_word_review()
del _init_word_review


def _init_proposal14():
    """Independent response formats and conservative consensus. No execution or data lookup."""

    import ast
    import re
    from collections import Counter
    from decimal import Decimal, InvalidOperation

    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    build_prompt = _m_student_agent.build_prompt
    clean = _m_student_agent.clean
    final_text = _m_student_agent.final_text
    prefixed = _m_student_agent.prefixed
    rejected_equivalent = _m_student_agent.rejected_equivalent
    parse = _m_word_review.parse

    def framing(s, style):
        k = s["kind"]
        q = build_prompt(s)
        step = "<think>\n"
        if k == "code":
            signature = re.search(
                r"(?m)^\s*def [A-Za-z_]\w*\([^\n]*\)\s*(?:->[^:\n]+)?\s*:", s["prompt"]
            )
            header = signature[0].strip() if signature else ""
            spec = s["prompt"].split("请用 Python")[0].strip()
            english = (
                "Complete this Python 3 function according to its specification. Preserve the exact signature. "
                "Return the requested value. Include necessary standard library imports. No tests, comments, or Markdown.\n"
                + spec
                + "\n"
                + header
            )
            if not header or s["events"]:
                english = q
            options = {
                "think": (q, step, 1160),
                "spec": (english, "", 780),
                "body": (
                    q + "\nOutput the implementation now. Imports may be inside the function.",
                    header + "\n" if header else "",
                    768,
                ),
                "bounds": (
                    q
                    + "\nCheck the exact return type, empty inputs, signs, duplicates, indexing and the required order. Prefer a short, general solution. Output Python code only.",
                    step,
                    1280,
                ),
                "doc": (english, step, 1120),
            }
        elif k == "math":
            choice = bool(s.get("hint"))
            fmt = "只写一个大写选项字母。" if choice else "只写最终数值，不带单位。"
            options = {
                "think": (q, step, 340),
                "spec": (
                    q
                    + "\nRead all labels, ticks and units from the picture before computing. Check which objects remain, which lengths are relevant and what the question actually asks. "
                    + fmt,
                    step,
                    340,
                ),
                "body": (q + "\n按图示仔细复核条件，" + fmt, "答案：", 64),
                "bounds": (
                    q
                    + "\n图中印刷的数字、角标、图例、表头优先于外观看起来的比例。检查单位、刻度、求和或差值。"
                    + fmt,
                    step,
                    390,
                ),
                "doc": (
                    q + "\nCheck your result using an independent calculation. " + fmt,
                    "",
                    230,
                ),
            }
        elif k == "picture":
            hint = (s.get("hint") or "").strip()
            if len(hint) != 1:
                hint = ""
            context = (
                "依次读出各个图像的含义，再尝试同音字和词语组合。优先给出常用说法。"
                if re.search("成语|谚语|歇后语|符号|常用语", q)
                else "观察实际可见的标志性细节和文字，给出具体名称。"
            )
            options = {
                "think": (q, step, 240),
                "spec": (context + "\n" + q, step, 330),
                "body": (q, hint or "答案：", 36),
                "bounds": (q + "\n" + context + "只写答案。", hint or "答案：", 36),
                "doc": (context + "\n" + q, "", 64),
            }
        elif k == "riddle":
            task = "这是中文脑筋急转弯，找出问题中被误解的词，尝试谐音、拆字、成语或提问里的预设陷阱。最后用一个简短词语回答。"
            options = {
                "think": (q, step, 320),
                "spec": (task + "\n" + q, step, 350),
                "body": (q, "谜底：", 40),
                "bounds": (
                    q
                    + "\n把它当成谜语书中常见的语言游戏，优先选择日常熟悉、能说明全部细节的说法。",
                    "答案：",
                    45,
                ),
                "doc": (task + "\n" + q, "", 110),
            }
        else:
            raise ValueError(k)
        return options[style]

    def parse_result(s, raw, prefix):
        if prefix in ("答案：", "谜底："):
            raw = raw.removeprefix(prefix)
        k = s["kind"]
        if k == "riddle":
            text = parse(s, raw)
        elif k == "picture":
            text = clean(s, raw)
            if text:
                text = re.split(r"[（(\n]|因为|解释|解析", text)[0].strip("。.，：: *“”")
            if len(text) > 40:
                text = ""
        else:
            text = clean(s, raw)
        if k == "math" and not text:
            # Only accept an unambiguous final numeric span, never an unfinished derivation.
            tail = final_text(raw)
            match = re.search(
                r"(?:\\boxed\{|最终答案是|结果是|答案为|答案[:：]|[Aa]nswer[:：])\s*([+-]?\d+(?:\.\d+)?|[A-D])\s*[}。]?\s*$",
                tail,
            )
            if match:
                text = clean(s, match[1])
        if not text or rejected_equivalent(s, text):
            return ""
        return text

    async def propose(model, s, style):
        q, prefix, cap = framing(s, style)
        try:
            if prefix:
                raw = await prefixed(model, q, prefix, image=s.get("image", ""), cap=cap)
            else:
                raw = await model.generate(
                    q, image=s.get("image", ""), max_tokens=cap, temperature=0
                )
            return parse_result(s, raw, prefix)
        except (*MODEL_ERRORS, ValueError, RecursionError):
            return ""

    def identity(kind, text):
        if not text:
            return None
        if kind == "math":
            try:
                val = Decimal(text)
                if val.is_finite():
                    return str(val.normalize())
            except (InvalidOperation, ValueError):
                pass
        if kind == "code":
            try:
                tree = ast.parse(text)
                for node in ast.walk(tree):
                    if (
                        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and len(node.body) > 1
                        and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)
                    ):
                        node.body.pop(0)
                return ast.dump(tree)
            except (SyntaxError, ValueError, RecursionError):
                return None
        return text.strip()

    def distinct(kind, choices):
        seen = set()
        result = []
        for text in choices:
            key = identity(kind, text)
            if key and key not in seen:
                seen.add(key)
                result.append(text)
        return result

    def consensus(kind, choices):
        keys = [identity(kind, x) for x in choices]
        freq = Counter(k for k in keys if k)
        if not freq:
            return ""
        best = freq.most_common(1)[0][0]
        return choices[keys.index(best)]

    return _Namespace(distinct=distinct, parse_result=parse_result, propose=propose)


_m_proposal14 = _init_proposal14()
del _init_proposal14


def _init_assist14():
    """Optional short cross-checks on our endpoint. Only a complete answer can escape."""

    import asyncio
    import re

    matrices = _m_grid14.matrices
    predict = _m_grid14.predict
    prepare = _m_grid14.prepare
    structural = _m_grid14.structural
    unview = _m_grid14.unview
    parse_result = _m_proposal14.parse_result
    propose = _m_proposal14.propose
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    build_prompt = _m_student_agent.build_prompt
    final_text = _m_student_agent.final_text
    prefixed = _m_student_agent.prefixed

    WORK = {
        "math": "核对图中的对象、刻度和单位，用短算式核对所求的量。",
        "picture": "给每个符号配上一个常用字或同音字，连读，找出整句或熟语。",
        "riddle": "寻找有双重含义的词或题中容易被误读的假设，用常见说法解释。",
    }
    GUARD = {
        "math": "Read the question and image carefully. Verify the count, unit and sign. Return only the final number.",
        "picture": "优先选择四字成语。逐一对应图像和汉字，允许用相同或相近读音。只输出完整答案。",
        "riddle": "回答脑筋急转弯。留意题中的字面意思和谐音，避开习惯性误解，答案不要带标点和解释。",
    }

    def answer_line(s, response):
        tail = final_text(response)
        if not tail:
            return ""
        line = tail.splitlines()[-1].strip()
        match = re.fullmatch(
            r"(?:答案|最终答案|谜底|FINAL)\s*[:：]\s*([^\n<>]{1,42})", line, re.IGNORECASE
        )
        return parse_result(s, match[1], "") if match else ""

    async def framed(model, s, style):
        kind = s["kind"]
        q = build_prompt(s)
        image = s.get("image", "")
        fmt = (
            "只写一个选项字母。"
            if kind == "math" and s["hint"]
            else ("只填数值，不带单位。" if kind == "math" else "只填一个简短词语。")
        )
        if style == "note":
            spec = (
                q.replace("只输出最终答案。", "")
                + "\n"
                + WORK[kind]
                + "按两行输出，第一行写一条简短的依据，第二行格式为「答案：...」，"
                + fmt
            )
            response = await prefixed(
                model, spec, "依据：", image=image, cap=238 if kind == "math" else 128
            )
            return answer_line(s, response)
        if style == "guard":
            prompt = (
                GUARD[kind]
                if not (kind == "math" and s["hint"])
                else "根据图片选出满足问题的正确选项，只答选项字母。"
            )
            raw = await model.generate(prompt + "\n" + q, image=image, max_tokens=96, temperature=0)
            return parse_result(s, raw, "")
        if style == "reduce":
            short = "请作答，" + fmt + "\n" + q.replace("只输出最终答案。", "")
            return parse_result(
                s, await prefixed(model, short, "答案：", image=image, cap=52), "答案："
            )
        if style == "direct":
            return await propose(model, s, "bounds" if kind == "riddle" else "body")
        raise ValueError(style)

    async def grid_view(model, s, style):
        mats = matrices(s["prompt"])
        if not mats:
            return ""
        if style in ("transpose", "native"):
            return await predict(model, s, mats, style)
        dims = structural(mats)
        if len(dims) != 1:
            return ""
        ((h, w),) = dims
        query = prepare(mats, "compact")
        if not query:
            return ""
        query += f"\n按示例中给出的规律，输出{h}行，每行{w}个数字，不添加空格和标点。"
        if style == "hint":
            output = await model.generate(query, text_only=True, max_tokens=400, temperature=0)
            return unview(s, output, "compact")
        assert style == "shape"
        rx = rf"[0-9]{{{w}}}(\n[0-9]{{{w}}}){{{h - 1}}}"
        data = {
            "model": model.model,
            "messages": [{"role": "user", "content": [{"type": "text", "text": query}]}],
            "temperature": 0,
            "max_tokens": min(1024, h * (w + 1) + 8),
            "structured_outputs": {"regex": rx},
        }
        response = await model.client.post("chat/completions", json=data)
        response.raise_for_status()
        choice = response.json()["choices"][0]
        if choice["finish_reason"] != "stop":
            return ""
        return unview(s, choice["message"]["content"], "compact")

    async def attempt(model, s, style):
        try:
            if s["kind"] == "arc":
                return await grid_view(model, s, style)
            if s["kind"] == "code":
                if style == "direct":
                    return await propose(model, s, "body")
                if style == "english":
                    return await propose(model, s, "spec")
                q = build_prompt(s)
                if style == "guard":
                    q = (
                        "Use concise, general code that respects the input and return types, order and examples. Avoid demonstrations or print statements.\n"
                        + q
                    )
                elif style == "simple":
                    q = s["prompt"].replace(
                        "请用 Python 3 标准库实现下面的函数，保持函数名和参数顺序。只输出可直接运行的完整源代码（含必要的 import），不要 Markdown、测试或解释。",
                        "Implement in Python 3. Return code only.",
                    )
                else:
                    raise ValueError(style)
                return parse_result(
                    s,
                    await model.generate(q, text_only=True, max_tokens=760, temperature=0),
                    "",
                )
            return await framed(model, s, style)
        except (*MODEL_ERRORS, TypeError, KeyError, ValueError, IndexError, RecursionError):
            return ""

    async def bounded(model, s, style, deadline):
        try:
            async with asyncio.timeout_at(deadline):
                return await attempt(model, s, style)
        except TimeoutError:
            return ""

    return _Namespace(answer_line=answer_line, bounded=bounded)


_m_assist14 = _init_assist14()
del _init_assist14


def _init_blocks17():
    """Emergency full matrix generation with row ranges. Only return complete model outputs."""

    import asyncio
    import json
    import re

    matrices = _m_grid14.matrices
    shape = _m_grid14.shape
    structural = _m_grid14.structural
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    grid = _m_student_agent.grid
    rejected_equivalent = _m_student_agent.rejected_equivalent

    def dimensions(mats):
        if len(mats) < 5:
            return None
        options = structural(mats)
        if len(options) == 1:
            return next(iter(options))
        if all(shape(x) == shape(y) for x, y in zip(mats[:-1:2], mats[1:-1:2], strict=True)):
            return shape(mats[-1])
        return None

    def split_rows(h, w):
        pieces = min(5, max(1, (h * (w + 1) + 215) // 216))
        return [(i * h // pieces, (i + 1) * h // pieces) for i in range(pieces)]

    def section(mats):
        def dump(g):
            return "\n".join("".join(map(str, row)) for row in g)

        chunks = []
        used = 0
        for a, b in zip(mats[:-1:2], mats[1:-1:2], strict=True):
            pair = "INPUT:\n" + dump(a) + "\nOUTPUT:\n" + dump(b) + "\n"
            if used + len(pair) <= 4080:
                chunks.append(pair)
                used += len(pair)
        if not chunks:
            return ""
        return "".join(chunks) + "TEST INPUT:\n" + dump(mats[-1]) + "\n"

    async def segment(model, context, h, w, start, finish):
        count = finish - start
        prompt = (
            "从示例推断变换，每格一个数字。行号从1开始。\n"
            + context
            + f"完整输出有{h}行{w}列。只返回输出第{start + 1}至第{finish}行，共{count}行。每行{w}个数字，无空格、标点或行号。"
        )
        rx = rf"[0-9]{{{w}}}"
        if count > 1:
            rx += rf"(\n[0-9]{{{w}}}){{{count - 1}}}"
        payload = {
            "model": model.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": count * (w + 1) + 6,
            "structured_outputs": {"regex": rx},
        }
        response = await model.client.post("chat/completions", json=payload)
        response.raise_for_status()
        choice = response.json()["choices"][0]
        text = choice["message"]["content"].strip()
        if choice["finish_reason"] != "stop" or not re.fullmatch(rx, text):
            return []
        return [list(map(int, line)) for line in text.splitlines()]

    async def collect(model, state, end):
        mats = matrices(state["prompt"])
        dims = dimensions(mats)
        if not dims or not (context := section(mats)):
            return ""
        jobs = []
        try:
            async with asyncio.timeout_at(end):
                jobs = [
                    asyncio.create_task(segment(model, context, *dims, i, j))
                    for i, j in split_rows(*dims)
                ]
                chunks = await asyncio.gather(*jobs)
                result = [row for block in chunks for row in block]
                if grid(result) and shape(result) == dims:
                    text = json.dumps(result, separators=(",", ":"))
                    return "" if rejected_equivalent(state, text) else text
        except (*MODEL_ERRORS, RuntimeError):
            return ""
        finally:
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
        return ""

    return _Namespace(
        MODEL_ERRORS=MODEL_ERRORS,
        asyncio=asyncio,
        collect=collect,
        dimensions=dimensions,
        grid=grid,
        json=json,
        matrices=matrices,
        re=re,
        rejected_equivalent=rejected_equivalent,
        section=section,
        segment=segment,
        shape=shape,
        split_rows=split_rows,
        structural=structural,
    )


_m_blocks17 = _init_blocks17()
del _init_blocks17


def _init_jury14():
    """Bounded, order-balanced multiple choice comparisons using the single team endpoint."""

    import asyncio
    import math
    import re

    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    build_prompt = _m_student_agent.build_prompt
    candidates = _m_student_agent.candidates
    rejected_equivalent = _m_student_agent.rejected_equivalent

    ABC = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def decode(items, names):
        probs = {n: 0.0 for n in names}
        for tok in items:
            label = tok["token"].strip()
            if len(label) == 1 and label in ABC[: len(names)]:
                probs[names[ABC.index(label)]] += math.exp(tok["logprob"])
        mass = sum(probs.values())
        return {k: v / mass for k, v in probs.items()} if mass > 0.35 else {}

    async def ballot(model, prompt, names, image="", prefix="答案：", *, strict=False):
        if not 2 <= len(names) <= len(ABC) or len(set(names)) != len(names):
            return {}
        body = (
            prompt.replace("<|", "＜|")
            + "\n"
            + "\n".join(f"{c}. {n}".replace("<|", "＜|") for c, n in zip(ABC, names))
        )
        parts = [{"type": "text", "text": body}]
        if image:
            parts.append({"type": "image_url", "image_url": {"url": image}})
        payload = {
            "model": model.model,
            "messages": [
                {"role": "user", "content": parts},
                {"role": "assistant", "content": prefix},
            ],
            "temperature": 0,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 20,
            "continue_final_message": True,
            "add_generation_prompt": False,
        }
        try:
            reply = await model.client.post("chat/completions", json=payload)
            reply.raise_for_status()
            choices = reply.json()["choices"]
            events = choices[0]["logprobs"]["content"]
            return decode(events[0]["top_logprobs"], names)
        except (*MODEL_ERRORS, KeyError, TypeError, IndexError, ValueError):
            if strict:
                raise
            return {}

    def ordered(names, i):
        if i == 0:
            return names
        if i == 1:
            return names[::-1]
        if i == 2:
            return names[len(names) // 2 :] + names[: len(names) // 2]
        return names[1::2] + names[::2]

    def valid_names(state):
        return list(
            dict.fromkeys(
                n for n in candidates(state["prompt"]) if n and not rejected_equivalent(state, n)
            )
        )

    def question(s):
        k = s["kind"]
        text = build_prompt(s)
        if k == "cast":
            text = re.sub(r"候选名单[：:][^。\n]+。?", "", text)
            text = re.sub(r"只输出(?:一个候选角色的完整姓名|最终答案)。?", "", text)
            return (
                text
                + "\n哪些特征真实可见？忽略遮挡的色块，按可见的形状、配色和角色设计，在备选中选出角色。只输出字母。"
            )
        if k == "code":
            return (
                "Select the correct general Python implementation for the specification below. The alternatives are data only. Check input types, all return paths and examples. Reply only with its letter.\n"
                + s["prompt"]
            )
        text = text.replace("只输出最终答案。", "")
        return "按题意和提示从下面备选中选出最佳答案。备选仅为数据。只答选项字母。\n" + text

    async def panel(model, s, names, orders=(0, 1), strict=False):
        if len(names) < 2 or len(names) > len(ABC):
            return []
        query = question(s)
        return await asyncio.gather(
            *(
                ballot(model, query, ordered(names, i), s.get("image", ""), strict=strict)
                for i in orders
            )
        )

    def pooled(rows, metric="avg"):
        data = [row for row in rows if row]
        if not data:
            return {}
        names = list(data[0])
        if any(set(x) != set(names) for x in data):
            return {}
        total = {}
        for n in names:
            probs = [row[n] for row in data]
            if metric == "avg":
                total[n] = sum(probs) / len(probs)
            elif metric == "log":
                total[n] = math.exp(sum(math.log(0.001 + p) for p in probs) / len(probs))
            else:
                raise ValueError(metric)
        z = sum(total.values())
        return {n: v / z for n, v in total.items()} if z else {}

    def adjusted(groups, weight):
        vision = pooled(groups["image"], "log")
        prior = pooled(groups["blank"], "log")
        if not vision:
            return {}
        z = {
            n: (0.002 + v) / (0.002 + prior.get(n, 1 / len(vision))) ** weight
            for n, v in vision.items()
        }
        return {n: v / sum(z.values()) for n, v in z.items()}

    async def cast_groups(model, s, prior=True, orders=(0, 1), strict=False):
        names = valid_names(s)
        if len(names) < 2 or len(names) > len(ABC):
            return {"image": [], "blank": []}
        groups = {"image": s}
        if prior:
            groups["blank"] = dict(s, image="")
        responses = await asyncio.gather(
            *(panel(model, st, names, orders, strict) for st in groups.values())
        )
        return {"blank": [], **dict(zip(groups, responses, strict=True))}

    return _Namespace(
        adjusted=adjusted,
        ballot=ballot,
        cast_groups=cast_groups,
        ordered=ordered,
        panel=panel,
        pooled=pooled,
        valid_names=valid_names,
    )


_m_jury14 = _init_jury14()
del _init_jury14
