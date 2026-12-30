"""Non-repeated yes/no questions and final action checks."""

from types import SimpleNamespace as _Namespace
from .evidence import _m_facets
from .routing import _m_final37
from .objects import _m_recall
from .turns import _m_search_agent
from . import core as _m_student_agent
from .turns import _m_value_agent


def _init_pace38():
    """Post-check question utility using public attributes and current-round votes."""

    import re

    local_view = _m_final37.local_view
    evidence = _m_recall.evidence
    options = _m_search_agent.options
    legal_object = _m_student_agent.legal_object
    equivalent = _m_value_agent.equivalent

    def aspect(text):
        """Only coalesce narrow paraphrases. Keep negations and extra qualifiers."""
        q = equivalent(text).removeprefix("常")
        q = re.sub(r"^(?:是不是|是|有|以)", "", q)
        q = re.sub(r"(?:为主|为主要原料|的)$", "", q)
        m = re.fullmatch(
            r"(?:呈|带有|具有|带|口味偏|味道偏|味道|明显的)?([甜咸酸辣])(?:味|味道|口味)?",
            q,
        )
        if m:
            return "味道" + m[1]
        for pattern, tag in (
            (r"(?:作为|被当作|当作|作)?主食(?:食用)?", "主食"),
            (r"(?:作为|被当作|当作|作)?零食(?:食用)?", "零食"),
            (r"(?:明[显确]的)?馅(?:料|儿)?", "馅料"),
            (r"(?:主要原料是|由)?(?:小麦粉|面粉)(?:制作|制成)?", "面粉"),
            (r"哺乳(?:类|动物|类动物)", "哺乳"),
            (r"(?:以植物为食|食草动物|草食性动物|植食性动物|吃草|植物为食)", "素食"),
            (r"(?:在水中生活|生活在水中|水生动物)", "水生"),
            (r"(?:可供人食用|能吃|可食用|可以吃)", "食用"),
            (r"(?:常年|四季|一年四季)常青", "常青"),
            (
                r"(?:常见的)?(?:木本|草本)植物",
                q.removesuffix("植物").removeprefix("常见的"),
            ),
        ):
            if re.fullmatch(pattern, q):
                return tag
        return equivalent(text)

    def decide38(state, trace, question, fast):
        topic, clues, _ = evidence(state)
        seen = {aspect(e["value"]) for e in state["events"] if e["action"] == "ask"}
        duplicate = aspect(question) in seen
        order = trace.get("ranked") or []
        t = state["turn"]
        if fast and order and t >= 7 and len(clues) >= 4 and trace.get("reason") != "fallback":
            score, name, conflicts = order[0]
            gap = score - order[1][0] if len(order) > 1 else 0
            fresh = trace.get("fresh", {}).get(name, 0)
            strong = fresh >= 1.7 or gap >= 0.4 or trace.get("previous") == name
            if (
                not conflicts
                and (strong or duplicate or t >= 12)
                and legal_object(state, "answer", name)
            ):
                trace["pace38"] = "take"
                return "answer", name
        if duplicate:
            for candidate in options(state, topic, clues):
                if aspect(candidate) not in seen and legal_object(state, "ask", candidate):
                    trace["pace38"] = "repeat"
                    return "ask", candidate
        return "ask", question

    class Pace:
        fast38 = False

        async def ask_or_guess(self, state):
            action, text = await super().ask_or_guess(state)
            if action != "ask":
                return action, text
            return decide38(local_view(state), self.trace, text, self.fast38)

    return _Namespace(Pace=Pace, aspect=aspect)


_m_pace38 = _init_pace38()
del _init_pace38


def _init_reserve38():
    """Final wire checks and a synchronous fallback for the object game."""

    import asyncio
    import re

    POOLS = _m_facets.POOLS
    local_view = _m_final37.local_view
    aspect = _m_pace38.aspect
    evidence = _m_recall.evidence
    options = _m_search_agent.options
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    legal_object = _m_student_agent.legal_object
    public_evidence = _m_student_agent.public_evidence

    def key38(q):
        base = aspect(q)
        if re.fullmatch(r"(?:的?原料是|是用|用)(?:小麦粉|面粉)(?:做的|制成的)?", base):
            return "面粉"
        taste = re.fullmatch(r"(?:的味道偏|是以|味道是)([甜酸咸辣])(?:味为主的|味|的)?", base)
        if taste:
            return "味道" + taste[1]
        if base in ("当主食吃", "当成主食吃"):
            return "主食"
        return base

    def seen38(state):
        return {key38(e.get("value") or "") for e in state["events"] if e["action"] == "ask"}

    def public_topic38(state):
        return state

    def safe38(raw, view, op, text):
        if (
            op not in ("ask", "answer")
            or not isinstance(text, str)
            or not legal_object(raw, op, text)
        ):
            return False
        if op == "answer":
            return legal_object(view, op, text)
        return legal_object(view, op, text) and key38(text) not in seen38(view)

    def backup38(state, view, trace, prior):
        topic, clues, _ = evidence(view)
        candidates = [n for _, n, _ in trace.get("ranked", ())]
        candidates.extend(trace.get("support", {}))
        candidates.extend(prior)
        answer = next((n for n in candidates if safe38(state, view, "answer", n)), None)
        if answer and state["turn"] >= 16:
            return "answer", answer
        asks = options(view, topic, clues) if topic in POOLS or topic == "动植物" else []
        for q in asks:
            if safe38(state, view, "ask", q):
                return "ask", q
        if answer:
            return "answer", answer
        for q in (
            "它通常生活在陆地上吗？",
            "它通常是人工制造的吗？",
            "人们在日常生活中经常见到它吗？",
            "它通常可以用一只手拿起来吗？",
        ):
            if safe38(state, view, "ask", q):
                return "ask", q
        raise RuntimeError("No legal fallback left")

    class Reserve38:
        async def ask_or_guess(self, state):
            start = asyncio.get_running_loop().time()
            view = public_topic38(local_view(state))
            topic, _, _ = evidence(view)
            prior = self.remembered(view, topic) if getattr(self, "_context", None) else {}
            self.trace = {}
            left = state["remaining"]
            end = start + max(0, left - min(0.8, 0.22 + left * 0.16))
            if left > 0.36:
                try:
                    async with asyncio.timeout_at(end):
                        raw = (
                            state
                            if state["prompt"] == view["prompt"]
                            else dict(state, prompt=view["prompt"])
                        )
                        op, text = await super().ask_or_guess(raw)
                        if safe38(state, view, op, text):
                            return op, text
                        self.trace["reserve38"] = "validation"
                except (*MODEL_ERRORS, OSError, RuntimeError, RecursionError) as exc:
                    self.trace["reserve38"] = type(exc).__name__
            else:
                self.trace["reserve38"] = "short"
            return backup38(state, view, self.trace, prior)

    return _Namespace(Reserve38=Reserve38, safe38=safe38)


_m_reserve38 = _init_reserve38()
del _init_reserve38


def _init_triala38():
    """Marker-preserving semantic and timing trial."""

    previous = _m_final37.build
    Pace = _m_pace38.Pace

    def build(rule):
        class Early(Pace, previous(rule)):
            fast38 = rule in ("arena", "practice")

        return Early

    return _Namespace(build=build)


_m_triala38 = _init_triala38()
del _init_triala38


def _init_triale38():
    """Get a concrete ingredient, habitat or use early. No target-name lists."""

    POOLS = _m_facets.POOLS
    local_view = _m_final37.local_view
    aspect = _m_pace38.aspect
    evidence = _m_recall.evidence
    previous = _m_triala38.build
    permits = _m_value_agent.permits

    def branch38(topic, clues):
        yes = {key for key, text in POOLS[topic].items() if (text, "yes") in clues}
        if topic == "食品":
            if "喝" in yes:
                return "乳甜冷发植热"
            if "主" in yes:
                return "面米肉馅汤蒸多"
            if "肉" in yes:
                return "菜辣汤馅主多"
            if "甜" in yes:
                return "喝乳面烤零植冷"
            if "菜" in yes:
                return "肉植海豆辣汤"
            return "肉甜主喝菜植豆海面乳调"
        if topic == "动物":
            if "乳" in yes:
                return "养大素水猎尾蹄"
            if "羽" in yes:
                return "飞水养猎小"
            if "虫" in yes:
                return "飞群素鸣"
            if "水" in yes:
                return "海鳍壳猎"
            return "乳水羽虫小养"
        if "食" in yes:
            return "果菜粮叶地调籽"
        if "花" in yes:
            return "红白黄香盆春"
        return "食木花高盆园材"

    def build(rule):
        class Split(previous(rule)):
            async def ask_or_guess(self, state):
                view = local_view(state)
                topic, clues, _ = evidence(view)
                if topic in POOLS and state["turn"] <= 7 and len(clues) < 6:
                    seen = {aspect(r["value"]) for r in view["events"] if r["action"] == "ask"}
                    for key in branch38(topic, clues):
                        q = POOLS[topic][key]
                        if permits(view, q) and aspect(q) not in seen:
                            self.trace = {"reason": "split38"}
                            return "ask", q
                return await super().ask_or_guess(state)

        return Split

    return _Namespace(build=build)


_m_triale38 = _init_triale38()
del _init_triale38


def _init_final38():
    """R38. Development winner with a deadline guard around object actions."""

    Reserve38 = _m_reserve38.Reserve38
    previous = _m_triale38.build

    def build(rule):
        class Selected(Reserve38, previous(rule)):
            pass

        return Selected

    return _Namespace(build=build)


_m_final38 = _init_final38()
del _init_final38
