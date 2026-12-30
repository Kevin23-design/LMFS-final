"""Restricted arithmetic and the parallel chart-expression adapter."""

from types import SimpleNamespace as _Namespace
from .review import _m_numbers26
from .review import _m_routing17
from . import core as _m_student_agent


def _init_calculator18():
    """Bounded, exact arithmetic for a formula independently proposed by the contest model."""

    import ast
    import asyncio
    import re
    from collections import Counter
    from fractions import Fraction
    from statistics import median

    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    clean = _m_student_agent.clean
    match_choice = _m_student_agent.match_choice
    prefixed = _m_student_agent.prefixed
    rejected_equivalent = _m_student_agent.rejected_equivalent

    def bounded(x):
        if max(x.denominator.bit_length(), abs(x.numerator).bit_length()) > 92:
            raise ValueError("Arithmetic budget exceeded")
        return x

    def calculate(text):
        if not isinstance(text, str) or not 1 <= len(text) <= 196:
            return ""
        text = (
            text.strip()
            .replace("×", "*")
            .replace("÷", "/")
            .replace("−", "-")
            .replace("，", ",")
            .replace("（", "(")
            .replace("）", ")")
        )
        if not re.fullmatch(r"[0-9. +*/()a-z,<>=-]+", text):
            return ""

        def visit(node, level=0):
            if level > 18:
                raise ValueError()

            def get(n):
                return bounded(visit(n, level + 1))

            if type(node) is ast.Constant and type(node.value) in (int, float):
                value = text[node.col_offset : node.end_col_offset]
                if not re.fullmatch(r"(?:[0-9]{1,12}(?:\.[0-9]{1,8})?|\.[0-9]{1,8})", value):
                    raise ValueError()
                return Fraction(value)
            if isinstance(node, ast.UnaryOp):
                if type(node.op) is ast.USub:
                    return -get(node.operand)
                if type(node.op) is ast.UAdd:
                    return get(node.operand)
            if isinstance(node, ast.BinOp):
                a, b = get(node.left), get(node.right)
                if type(node.op) is ast.Add:
                    return a + b
                if type(node.op) is ast.Sub:
                    return a - b
                if type(node.op) is ast.Mult:
                    return a * b
                if type(node.op) is ast.Div:
                    return a / b
                if (
                    type(node.op) is ast.Pow
                    and b.denominator == 1
                    and 0 <= b <= 4
                    and not a == b == 0
                ):
                    return a ** int(b)
            if isinstance(node, ast.Compare) and len(node.ops) == 1:
                a, b = get(node.left), get(node.comparators[0])
                return Fraction(
                    int(
                        {
                            ast.Lt: a < b,
                            ast.Gt: a > b,
                            ast.LtE: a <= b,
                            ast.GtE: a >= b,
                            ast.Eq: a == b,
                        }[type(node.ops[0])]
                    )
                )
            if (
                isinstance(node, ast.Call)
                and type(node.func) is ast.Name
                and not node.keywords
                and 1 <= len(node.args) <= 24
            ):
                fn = node.func.id
                args = [get(a) for a in node.args]
                if fn == "abs" and len(args) == 1:
                    return abs(args[0])
                if fn == "sum":
                    return sum(args)
                if fn == "avg":
                    return sum(args) / len(args)
                if fn == "median":
                    return median(args)
                if fn == "min":
                    return min(args)
                if fn == "max":
                    return max(args)
            raise ValueError()

        try:
            tree = ast.parse(text, mode="eval")
            if sum(1 for _ in ast.walk(tree)) > 120:
                return ""
            value = bounded(visit(tree.body))
            for digits in range(9):
                if 10**digits % value.denominator == 0:
                    scaled = value.numerator * 10**digits // value.denominator
                    if not digits:
                        return str(scaled)
                    number = str(abs(scaled)).zfill(digits + 1)
                    return ("-" if scaled < 0 else "") + number[:-digits] + "." + number[-digits:]
        except (
            ArithmeticError,
            KeyError,
            TypeError,
            SyntaxError,
            ValueError,
            RecursionError,
        ):
            return ""
        return ""

    def formula(output):
        if len(output) > 500:
            return ""
        line = output.strip().splitlines()[-1] if output.strip() else ""
        line = re.sub(r"^(?:算式|公式|expr|expression)[：:=]\s*", "", line, flags=re.IGNORECASE)
        if not line or not any(c in line for c in "+-/*÷×("):
            return ""
        return calculate(line)

    def accepted(state, number):
        if not number or rejected_equivalent(dict(state, hint=None), number):
            return ""
        value = match_choice(state, number) if state.get("hint") else clean(state, number)
        return value if value and not rejected_equivalent(state, value) else ""

    def task(state, style):
        q = state["prompt"].replace("<|", "＜|")
        if style == "eng":
            return (
                "Use a calculator to solve the question in the figure. Translate the required quantity into one arithmetic formula made of numbers read from the chart. Use + - * / abs(...) max(...) min(...) sum(...) avg(...) median(...). Give just the expression, no result, variables or units.\n"
                + q
                + "\nWrite the formula only.",
                "expr:",
            )
        intro = "从图中提取数据，根据最后一个问题写出算式。运算符可用 + - * / 和括号，可用 abs、max、min、sum、avg、median，多项用逗号分开。比较表达式为真时取 1，假时取 0。"
        if style == "work":
            return (
                q
                + "\n"
                + intro
                + "第一行简记有关读数和单位。第二行以“算式：”开头，仅列出使用读数的算式，不写等号和结果。",
                "读数：",
            )
        return (
            intro
            + "直接返回一个只含数字、运算和上述函数的算式，无结果、变量和单位。\n"
            + q
            + "\n仅给出求值表达式。",
            "算式：",
        )

    async def solicit(model, state, end):
        async def one(style):
            text, lead = task(state, style)
            try:
                async with asyncio.timeout_at(end):
                    out = await prefixed(
                        model,
                        text,
                        lead,
                        image=state["image"],
                        cap=135 if style == "work" else 78,
                    )
                    if style == "work" and "\n" not in out:
                        return ""
                    return accepted(state, formula(out))
            except (*MODEL_ERRORS, RuntimeError, RecursionError):
                return ""

        return await asyncio.gather(*(one(s) for s in ("direct", "eng", "work")))

    def decide(initial, values, rule):
        pool = Counter(x for x in values if x)
        if not pool or rule == "keep":
            return initial
        best, count = pool.most_common(1)[0]
        if initial and initial in pool:
            return initial
        if sum(c == count for c in pool.values()) > 1:
            return initial
        if not initial or count >= rule:
            return best
        return initial

    return _Namespace(
        Counter=Counter,
        Fraction=Fraction,
        MODEL_ERRORS=MODEL_ERRORS,
        accepted=accepted,
        ast=ast,
        asyncio=asyncio,
        bounded=bounded,
        calculate=calculate,
        clean=clean,
        decide=decide,
        formula=formula,
        match_choice=match_choice,
        median=median,
        prefixed=prefixed,
        re=re,
        rejected_equivalent=rejected_equivalent,
        solicit=solicit,
        task=task,
    )


_m_calculator18 = _init_calculator18()
del _init_calculator18


def _init_form49():
    """Shared text format for the two numeric chart specialists."""

    question = _m_numbers26.question

    def query49(text, detail):
        cue = (
            "先逐一抄录各系列按图表顺序的读数，用另起一行的算式计算。"
            if detail
            else "直接列出表示答案的算式。"
        )
        return (
            "根据图表提取数据。"
            + cue
            + "可用加减乘除、比较（真为1）、sum、min、max、abs、avg、median。不写等号或最终结果。\n问题："
            + question(text)
        )

    return _Namespace(query49=query49)


_m_form49 = _init_form49()
del _init_form49


def _init_chart49():
    """An independent image-to-arithmetic check within a limited part of the answer budget."""

    import asyncio
    import re
    from copy import copy

    accepted = _m_calculator18.accepted
    formula = _m_calculator18.formula
    query49 = _m_form49.query49
    finish = _m_routing17.finish
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    prefixed = _m_student_agent.prefixed

    def suitable49(s):
        if (
            s.get("kind") != "math"
            or s.get("turn") != 1
            or not s.get("image")
            or s.get("remaining", 0) < 4.5
            or any(e.get("action") != "help" for e in s["events"])
        ):
            return False
        q = s["prompt"].splitlines()[0][:850].lower()
        if re.search(
            r"角度|直径|长度|三角|圆|方程|图形|面积|周长|体积|颜色|几何|\b(?:triangle|angle|degree|area|perimeter|length|cube|sphere|ball|cylinder|objects?|radius|diameter|volume|polygon|equation)\b",
            q,
        ):
            return False
        return bool(
            re.search(
                r"项|值|比较|高于|低于|组|超|总|大于|少于|多于|加|排行|差|求和|合计|多少|减去|相加|中位|平均|最大|最小|之和|\b(?:top|sum|total|average|median|mean|difference|minimum|maximum|more|less|add|increased?|gap|range|how many|how much|highest|lowest|greater|fewer|exceed\w*|combined|subtract|values?|figures?|sales|chart|graph|table|data)\b",
                q,
            )
        )

    def select49(original, options, mode):
        if mode == "agree":
            return (
                options.get("work")
                if options.get("work") and options.get("work") == options.get("direct")
                else original
            )
        return options.get(mode) or original

    async def alternative49(model, s, tag, end):
        copy49 = copy(model)
        copy49.model = "r49-" + tag
        details = tag == "work"
        try:
            async with asyncio.timeout_at(end):
                answer = await prefixed(
                    copy49,
                    query49(s["prompt"], details),
                    "读数：" if details else "算式：",
                    image=s["image"],
                    cap=185 if details else 120,
                )
                if details and "\n算式：" not in answer:
                    return ""
                value = formula(answer)
                return accepted(s, value)
        except (*MODEL_ERRORS, RuntimeError, RecursionError, ArithmeticError):
            return ""

    class Chart49:
        inspect49 = False
        mode49 = "keep"
        checks49 = ("direct", "work")

        async def answer(self, state):
            if not suitable49(state):
                return await super().answer(state)
            start = asyncio.get_running_loop().time()
            end = start + min(3.1, state["remaining"] - 1.55)
            tasks = [
                asyncio.create_task(alternative49(self.model, state, k, end)) for k in self.checks49
            ]
            try:
                initial = await super().answer(state)
                options = dict(zip(self.checks49, await asyncio.gather(*tasks), strict=True))
                selected = select49(initial, options, self.mode49)
                if self.inspect49:
                    self.record14["review49"] = {"base": initial, "formulas": options}
                self.record14["used49"] = initial != selected
                self.record14["coverage49"] = sum(bool(x) for x in options.values())
                return selected
            finally:
                await finish(*tasks)

    return _Namespace(suitable49=suitable49)


_m_chart49 = _init_chart49()
del _init_chart49


def _init_operator49():
    """Only consult an expression LoRA if an arithmetic operation is actually requested."""

    import asyncio
    import re
    from copy import copy

    accepted = _m_calculator18.accepted
    formula = _m_calculator18.formula
    suitable49 = _m_chart49.suitable49
    query49 = _m_form49.query49
    finish = _m_routing17.finish
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    prefixed = _m_student_agent.prefixed

    def operator49(s):
        if not suitable49(s):
            return ""
        q = s["prompt"].splitlines()[0].lower()
        if re.search(
            r"\b(which|when|where|ratio|percentile|factor|percentage change|year was|what year|what month|what time|year did|in what)\b|哪|何时|时间|几倍|比例|比率|百分|增幅|增速|年度为",
            q,
        ):
            return ""
        if re.search("中位|median", q):
            return "median"
        if re.search(r"平均|\b(?:average|mean)\b", q):
            return "avg"
        comparison = bool(
            re.search(
                "多于|少于|超过|小于|大于|不少|不多|低于|高于|大过|exceed|greater|at most|at least|higher|more|fewer|below|above|less|over ",
                q,
            )
        )
        if comparison and re.search(
            r"多少(?:组|项|个|年|次|条|种)|几(?:组|项|个|年|次|条|种)|\bhow many\b", q
        ):
            return "count"
        if re.search(
            r"相差|差值|绝对差|最大.*最小|减去|之差|之間的差|\b(?:subtract|difference|range|minus|gap|apart)\b",
            q,
        ):
            return "difference"
        if re.search(
            r"合计|合在一起|加在一起|总和|总量|总数|之和|加起来|求和|\b(?:sum|combined|add|total)\b",
            q,
        ):
            return "total"
        return ""

    def consistent49(op, code):
        if not op:
            return False
        if op == "count":
            return ("sum(" in code or "+" in code) and len(re.findall("[<>]", code)) >= 2
        if re.search("[<>=]", code):
            return False
        if op == "difference":
            return "-" in code and not code.lstrip().startswith("-")
        if op == "total":
            return "+" in code or "sum(" in code
        return op in ("avg", "median") and op + "(" in code

    async def expression49(model, s, op):
        client = copy(model)
        client.model = "r49-direct"
        try:
            async with asyncio.timeout(2.55):
                response = await prefixed(
                    client, query49(s["prompt"], False), "算式：", image=s["image"], cap=120
                )
                text = response.removeprefix("算式：").strip().replace(" ", "")
                if "\n" not in text and consistent49(op, text):
                    return accepted(s, formula(response))
        except (*MODEL_ERRORS, RuntimeError, ArithmeticError, RecursionError):
            pass
        return ""

    class Match49:
        checks49 = ("direct",)

        async def answer(self, s):
            op = operator49(s)
            if not op:
                return await super().answer(s)
            job = asyncio.create_task(expression49(self.model, s, op))
            try:
                regular = await super().answer(s)
                candidate = await job
                self.record14["op49"] = op
                if candidate and candidate != regular:
                    self.record14["before49"] = regular
                    return candidate
                return regular
            finally:
                await finish(job)

    return _Namespace(
        Match49=Match49, consistent49=consistent49, expression49=expression49, operator49=operator49
    )


_m_operator49 = _init_operator49()
del _init_operator49
