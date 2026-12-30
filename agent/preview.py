"""Preview scheduling and candidate selection."""

from types import SimpleNamespace as _Namespace
from .evidence import _m_batch_facts
from .evidence import _m_clue_text
from .evidence import _m_facets
from .candidates import _m_grid14
from .candidates import _m_jury14
from .objects import _m_recall
from .turns import _m_search_agent
from . import core as _m_student_agent
from .turns import _m_trail_agent
from .turns import _m_value_agent
from .candidates import _m_word_review


def _init_timing14():
    """Competition decisions restricted to public facts and this agent's recent proposals."""

    import asyncio
    import math

    fill = _m_batch_facts.fill
    POOLS = _m_facets.POOLS
    evidence = _m_recall.evidence
    options = _m_search_agent.options
    pick = _m_search_agent.pick
    legal_object = _m_student_agent.legal_object
    public_evidence = _m_student_agent.public_evidence
    Trail = _m_trail_agent.Trail

    def flatten(order, counts, factor):
        return sorted(
            (
                (score - factor * math.log(0.35 + counts[name]), name, errors)
                for score, name, errors in order
            ),
            reverse=True,
        )

    class Discount(Trail):
        # Correlated prompts often repeat a common name while contradicting later clues.
        async def hypotheses(self, state, topic, clues):
            order = await super().hypotheses(state, topic, clues)
            self.trace["ordinary_leader"] = order[0][1] if order else None
            return flatten(order, self.trace["support"], 0.55)

    def stop(s, tr, op, patient):
        order = tr.get("ranked", [])
        if s["turn"] >= 19 or not order or tr.get("reason") == "fallback":
            return op
        best, name, c = order[0]
        gap = best - order[1][0] if len(order) > 1 else 0
        clues, missed = public_evidence(s)
        mine = [i for _, i, team in missed if team == s["team"]]
        stable = tr.get("previous") == name
        strong = tr["fresh"].get(name, 0)
        # Pulse is independent of which domain or which word the model proposed.
        certain = not c and strong >= 2.2 and gap >= 1.1 and (stable or strong >= 4.5)
        if patient and op == "answer" and s["turn"] < 15:
            if len(clues) < 6 or not certain or mine:
                return "ask"
        if op == "answer" or s["turn"] < 13:
            return op
        if c or (mine and len(clues) - mine[-1] < 1):
            return op
        if s["turn"] >= 17 and (stable or gap >= 0.35 or strong >= 2.5):
            return "answer"
        if len(mine) < 2 and stable and gap >= 0.4 and strong >= 0.9:
            return "answer"
        if not patient and len(mine) < 2 and gap > 0.5 and strong >= 1.0:
            return "answer"
        return op

    class Patient(Discount):
        patient = True
        ask_width = 10

        async def ask_or_guess(self, state):
            started = asyncio.get_running_loop().time()
            action, content = await super().ask_or_guess(state)
            topic, clues, _ = evidence(state)
            if topic not in POOLS or state["turn"] >= 19:
                return action, content
            new = stop(state, self.trace, action, self.patient)
            if new == action:
                return action, content
            order = self.trace["ranked"]
            if new == "answer":
                candidate = order[0][1]
                if legal_object(state, "answer", candidate):
                    self.trace["reason"] = "advance"
                    return "answer", candidate
            else:
                choices = options(state, topic, clues)[: self.ask_width]
                if choices:
                    left = state["remaining"] - (asyncio.get_running_loop().time() - started) - 1.2
                    if left > 0.15:
                        try:
                            async with asyncio.timeout(min(0.85, left)):
                                await fill(
                                    self.model,
                                    [(n, q) for _, n, _ in order[:5] for q in choices],
                                    self._cache,
                                )
                        except TimeoutError:
                            pass
                    self.trace["reason"] = "defer"
                    return "ask", pick(choices, order, self._cache, state)
            return action, content

    class Press(Patient):
        patient = False
        ask_width = 7

    return _Namespace(Discount=Discount, Patient=Patient)


_m_timing14 = _init_timing14()
del _init_timing14


def _init_sprint14():
    """Additional chances for the no-wrong-penalty practice rule only."""

    POOLS = _m_facets.POOLS
    evidence = _m_recall.evidence
    legal_object = _m_student_agent.legal_object
    public_evidence = _m_student_agent.public_evidence
    Discount = _m_timing14.Discount

    def overtake(s, tr):
        t = s["turn"]
        ranked = tr.get("ranked", [])
        if t < 9 or t >= 19 or not ranked or tr.get("reason") == "fallback":
            return ""
        value, name, conflicts = ranked[0]
        if not legal_object(s, "answer", name):
            return ""
        # No guess penalty. Asking on the last two opportunities gives the opponent the same evidence first.
        if t >= 16:
            return name
        facts, wrong = public_evidence(s)
        mine = [n for _, n, team in wrong if team == s["team"]]
        if conflicts or len(facts) < 6 or (mine and len(facts) == mine[-1]):
            return ""
        if t >= 13 or name == tr.get("previous"):
            return name
        if len(ranked) > 1 and value - ranked[1][0] >= 0.45:
            return name
        return ""

    class Sprint(Discount):
        async def ask_or_guess(self, state):
            action, value = await super().ask_or_guess(state)
            if action == "ask" and evidence(state)[0] in POOLS:
                name = overtake(state, self.trace)
                if name:
                    self.trace["reason"] = "overtake"
                    return "answer", name
            return action, value

    return _Namespace(Sprint=Sprint)


_m_sprint14 = _init_sprint14()
del _init_sprint14


def _init_ideas15():
    """Elicit concrete names from the assigned model, without referents from other games."""

    import asyncio
    from collections import Counter

    compact = _m_clue_text.compact
    summary = _m_clue_text.summary
    evidence = _m_recall.evidence
    generate = _m_recall.generate

    ANGLES = {
        "食品": (
            "回想超市、菜场、早餐摊和便利店的具体商品，既考虑现制也考虑包装食物。",
            "按主要食材、加工方法和成品形态分别联想。写成品全称，避免重复同一道菜的不同做法。",
            "想一想节日餐桌、家常小菜、地方点心和各国饮食。给出具体菜名或食品名。",
        ),
        "植物": (
            "区分可食用部位、叶形和果实类型，回想菜场或果园里能认出来的植物。",
            "从室内盆栽、花市、园林绿化和野外生境回忆常见种类，不要只列一种花的品种。",
            "结合生活型、季节和用途回想小学自然课本、古诗中出现过的植物。",
        ),
        "动物": (
            "从行动方式、覆盖体表的结构和食性联想不同科属，避免重复同种动物的品种。",
            "按栖息地和体型分别联想，在动物园、农场、自然纪录片里找符合条件的动物。",
            "想想小学科普读物、寓言和传统文化中常出现的动物。",
        ),
    }

    ROUTES = (
        "scene",
        "trait",
        "culture",
        "plain",
        "short",
        "long",
        "residual",
        "partition",
    )

    def present(topic, clues, bad):
        yes = [compact(q) for q, v in clues if v == "yes"]
        no = [compact(q) for q, v in clues if v == "no"]
        positive = "、".join(yes[::-1])
        deny = "、".join(no[::-1])
        attrs = ("它具有这些特点：" + positive + "。" if positive else "") + (
            "这些特征都不符合：" + deny + "。" if deny else ""
        )
        return (
            "猜一种" + topic + "。" + attrs + ("已经排除：" + "、".join(bad) + "。" if bad else "")
        )

    def variants(state):
        topic, clues, bad = evidence(state)
        if topic not in ANGLES:
            return {}
        summary_text = summary(topic, clues, bad)
        natural = present(topic, clues, bad)
        request = "只列举六个符合条件且互不重复的常用中文名称，顿号分隔。"
        result = {}
        for key, hint in zip(ROUTES[:3], ANGLES[topic], strict=True):
            result[key] = (natural + hint + request, "例如：", 0.55)
        result["plain"] = (natural + "词语联想题。" + request, "答案：", 0.18)
        for key, form in (
            ("short", "两个汉字的常用名"),
            ("long", "三到五个汉字的具体名称"),
        ):
            result[key] = (
                summary_text + "\n按" + form + "的范围举例，排除泛称。" + request,
                "备选词：",
                0.48,
            )
        result["residual"] = (
            summary_text
            + "\n候选容易遗漏不典型但人人听过的名称。交叉检查最后两条线索，列六个这样的"
            + topic
            + "。",
            "补充：",
            0.71,
        )
        result["partition"] = (
            natural + "先按不同细分类别考虑，各取一个最典型的实例，不输出类别名。" + request,
            "名称：",
            0.4,
        )
        return result

    async def collect(model, state, keys=ROUTES):
        prompts = variants(state)
        if not prompts:
            return {}
        rows = await asyncio.gather(*(generate(model, state, prompts[k]) for k in keys))
        return dict(zip(keys, rows, strict=True))

    def support(rows):
        result = Counter()
        for values in rows.values():
            for j, n in enumerate(values):
                result[n] += 1 / (1 + 0.32 * j)
        return result

    return _Namespace(
        ANGLES=ANGLES,
        Counter=Counter,
        ROUTES=ROUTES,
        asyncio=asyncio,
        collect=collect,
        compact=compact,
        evidence=evidence,
        generate=generate,
        present=present,
        summary=summary,
        support=support,
        variants=variants,
    )


_m_ideas15 = _init_ideas15()
del _init_ideas15


def _init_order15():
    """Candidate scores depend only on public facts and this model's outputs."""

    import math
    from statistics import median

    def outsider(w, probabilities, joint):
        conflicts = sum(v < 0.22 for v in probabilities)
        score = math.log(w + 0.35) - 0.55 * math.log(0.35 + w)
        score += 0.72 * sum(math.log(0.14 + 0.86 * v) for v in probabilities)
        score += 0.7 * math.log(0.2 + 0.8 * joint)
        return score, conflicts

    def features(order, weights, new, logp, facts, verdicts, count):
        # Carry the original order intact for ablation or a transport fallback.
        scored = {n: (s, c) for s, n, c in order}
        others = [n for n in new if n not in scored][:count]
        for n in others:
            x = facts[n]
            matches = [
                v if label == "yes" else 1 - v
                for v, label in zip(x["facts"], verdicts, strict=True)
            ]
            scored[n] = outsider(max(0.08, weights[n]), matches, x["full"])
        values = {}
        available = [n for n in scored if n in logp]
        center = median(logp[n][0] for n in available) if available else 0
        prior = median(logp[n][1] for n in available) if available else 0
        for n, (s, c) in scored.items():
            actual, base = logp.get(n, (center, prior))
            activity = math.log1p(weights.get(n, 0))
            values[n] = (s, c, activity, actual - center, base - prior)
        return values

    def combine(data, alpha, beta, bonus):
        return sorted(
            [
                (s + alpha * max(-5, min(5, actual - beta * base)) + bonus * activity, n, c)
                for n, (s, c, activity, actual, base) in data.items()
            ],
            reverse=True,
        )

    return _Namespace(
        combine=combine, features=features, math=math, median=median, outsider=outsider
    )


_m_order15 = _init_order15()
del _init_order15


def _init_wide15():
    """Optional expansion of the live hypothesis set, with an independent deadline."""

    import asyncio

    ideas15 = _m_ideas15
    order15 = _m_order15
    fill = _m_batch_facts.fill
    tests = _m_search_agent.tests
    trim = _m_search_agent.trim
    Sprint = _m_sprint14.Sprint
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    Patient = _m_timing14.Patient

    class Wide:
        limit = 5.55

        async def hypotheses(self, state, topic, clues):
            budget = min(self.limit, state["remaining"] - 2.05)
            if topic not in ideas15.ANGLES or budget <= 0.55:
                return await super().hypotheses(state, topic, clues)
            deadline = asyncio.get_running_loop().time() + budget
            proposals = asyncio.create_task(ideas15.collect(self.model, state))
            try:
                order = await super().hypotheses(state, topic, clues)
                if asyncio.get_running_loop().time() >= deadline:
                    return order
                try:
                    async with asyncio.timeout_at(deadline):
                        weights = ideas15.support(await proposals)
                        base = self.trace["support"]
                        more = [
                            n
                            for n in trim(state, dict(weights.most_common()), topic)
                            if n not in base
                        ][:12]
                        # New facts can be discarded after a failed request. Keep the old
                        # candidates and all their original confidence estimates intact.
                        cache = dict(self._cache)
                        await fill(
                            self.model,
                            tests(more, clues, topic, self.rule),
                            cache,
                            strict=True,
                        )
                        facts = {
                            n: {
                                "facts": [cache.get((n, q), 0.5) for q, _ in clues],
                                "full": cache.get((n, tuple(clues), topic), 0.5),
                            }
                            for n in more
                        }
                        data = order15.features(
                            order, weights, more, {}, facts, [v for _, v in clues], 12
                        )
                        ranked = order15.combine(data, 0, 0, 0.27)
                        self._cache = cache
                        adds = {n: 0.55 * weights[n] for n in more}
                        base.update(adds)
                        self.trace["fresh"].update(adds)
                        self.trace["generated"] = list(
                            dict.fromkeys([*self.trace["generated"], *more])
                        )
                        self.trace["expanded"] = more
                        return ranked
                except (*MODEL_ERRORS, KeyError, IndexError, TypeError, TimeoutError):
                    self.trace["expanded"] = None
                    return order
            finally:
                if not proposals.done():
                    proposals.cancel()
                await asyncio.gather(proposals, return_exceptions=True)

    class Broad(Wide, Sprint):
        pass

    class Cautious(Wide, Patient):
        pass

    return _Namespace(Broad=Broad, Cautious=Cautious)


_m_wide15 = _init_wide15()
del _init_wide15


def _init_window15():
    """A finite window to guess before offering more evidence to the other player."""

    legal_object = _m_student_agent.legal_object
    public_evidence = _m_student_agent.public_evidence

    def evidence_level(state, trace):
        ranked = trace.get("ranked", [])
        if not ranked or trace.get("reason") == "fallback":
            return None
        top, name, conflicts = ranked[0]
        clues, wrong = public_evidence(state)
        own = [k for _, k, side in wrong if side == state["team"]]
        if (
            len(clues) < 5
            or (own and len(clues) <= own[-1])
            or not legal_object(state, "answer", name)
        ):
            return None
        gap = top - ranked[1][0] if len(ranked) > 1 else 0
        support = trace["fresh"].get(name, 0)
        stable = trace.get("previous") == name
        # Count independent signs of agreement, not the surface form of the answer.
        strength = (
            int(stable)
            + int(support >= 1.2)
            + int(gap >= 0.25)
            + int(gap >= 0.75)
            - min(2, conflicts)
        )
        return (name, strength, len(own), len(clues))

    def can_try(info, turn, earliest, minimum, cap):
        if not info or turn < earliest or turn >= 19:
            return False
        _, strength, count, clues = info
        return count < cap and strength >= minimum + (turn < 14) and clues >= min(earliest - 2, 9)

    return _Namespace(can_try=can_try, evidence_level=evidence_level)


_m_window15 = _init_window15()
del _init_window15


def _init_counter15():
    """Balance an informative public question against the opening it creates for a rival."""

    import asyncio
    import math

    fill = _m_batch_facts.fill
    POOLS = _m_facets.POOLS
    evidence = _m_recall.evidence
    options = _m_search_agent.options
    Sprint = _m_sprint14.Sprint
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    Patient = _m_timing14.Patient
    entropy = _m_value_agent.entropy
    Broad = _m_wide15.Broad
    Cautious = _m_wide15.Cautious
    can_try = _m_window15.can_try
    evidence_level = _m_window15.evidence_level

    def score_question(q, order, cache, index, turn):
        # Hedge against correlated estimates by evaluating a larger proposal set.
        top = order[:10]
        weights = [math.exp(0.48 * (score - top[0][0])) for score, _, _ in top]
        total = sum(weights)
        probs = [cache.get((name, q), 0.5) for _, name, _ in top]
        weights = [0.75 * x / total + 0.25 / len(top) for x in weights]
        expected = sum(w * p for w, p in zip(weights, probs, strict=True))
        gain = entropy(expected) - sum(w * entropy(p) for w, p in zip(weights, probs, strict=True))
        # Increase the penalty when either response is likely to leave just one
        # convincing name. A rival acts before we can exploit our own question.
        sizes = [sum(p > 0.67 for p in probs), sum(p < 0.33 for p in probs)]
        leak = sum(p for p, n in zip([expected, 1 - expected], sizes, strict=True) if n == 1)
        recovery = (
            (1 - abs(expected - 0.5) * 2) * sum(abs(0.5 - p) > 0.24 for p in probs) / len(top)
        )
        return gain + 0.08 * recovery - (0.40 if turn >= 9 else 0.12) * leak - 0.007 * index

    class Window:
        paid = True
        redirect = False

        async def ask_or_guess(self, state):
            loop = asyncio.get_running_loop()
            start = loop.time()
            old = await super().ask_or_guess(state)
            if old[0] != "ask" or not 4 <= state["turn"] <= 18:
                return old
            topic, clues, _ = evidence(state)
            if topic not in POOLS:
                return old
            rank = self.trace.get("ranked", [])
            if not rank or self.trace.get("reason") == "fallback":
                return old
            info = evidence_level(state, self.trace)
            rule = (14, 1, 2) if self.paid else (10, 0, 2)
            if can_try(info, state["turn"], *rule):
                self.trace["reason"] = "window"
                return "answer", info[0]
            if not self.redirect or len(rank) < 4:
                return old
            qs = list(dict.fromkeys([old[1], *options(state, topic, clues)[:14]]))
            left = min(start + state["remaining"] - 1.2, start + 6.7) - loop.time()
            if left < 0.25 or len(qs) < 2:
                return old
            try:
                async with asyncio.timeout(min(1.12, left)):
                    requests = [(n, q) for _, n, _ in rank[:10] for q in qs]
                    await fill(self.model, requests, self._cache, strict=True)
                values = [
                    score_question(q, rank, self._cache, i, state["turn"]) for i, q in enumerate(qs)
                ]
                best = max(range(len(qs)), key=values.__getitem__)
                if values[best] > values[0] + 0.035:
                    self.trace["reason"] = "redirect"
                    return "ask", qs[best]
            except MODEL_ERRORS:
                self.trace["redirect_failed"] = True
            return old

    class Early(Window, Sprint):
        paid = False

    class Saver(Window, Patient):
        pass

    class Curved(Early):
        redirect = True

    class Guided(Saver):
        redirect = True

    class Plural(Window, Broad):
        paid = False
        redirect = True

    class Prudent(Window, Cautious):
        redirect = True

    return _Namespace(
        Curved=Curved, Early=Early, Guided=Guided, Plural=Plural, Prudent=Prudent, Saver=Saver
    )


_m_counter15 = _init_counter15()
del _init_counter15


def _init_pattern15():
    """Alternative plain-text completion prompts for two tasks with low direct coverage."""

    import asyncio
    import json
    import math
    import re
    from collections import Counter

    matrices = _m_grid14.matrices
    shape = _m_grid14.shape
    structural = _m_grid14.structural
    transform = _m_grid14.transform
    ballot = _m_jury14.ballot
    pooled = _m_jury14.pooled
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    clean = _m_student_agent.clean
    rejected_equivalent = _m_student_agent.rejected_equivalent
    parse = _m_word_review.parse

    def phrasing(s):
        question = s["prompt"].split("脑筋急转弯：", 1)[-1]
        question = (
            re.split("只写|只输出|注意：|提示：", question)[0].strip().replace("<|", "＜|")[:300]
        )
        if not question:
            return []
        return [
            "经典脑筋急转弯大全及答案\n1、" + question + "\n答案：",
            "问：" + question + "\n答：",
            "脑筋急转弯：" + question + "——",
            "有趣的脑筋急转弯（附答案）\n题目：" + question + "\n谜底：",
            "儿童益智问答\n问题：" + question + "\n答案是",
            "脑筋急转弯\n【题目】" + question + "\n【答案】",
            "以下是汉语脑筋急转弯，谜底需要拐个弯来想。\nQ：" + question + "\nA：",
            "笑话问答：\n" + question + "\n参考答案：",
        ]

    def puzzle(s):
        mats = matrices(s["prompt"])
        if not mats:
            return []

        def format_grid(g, notation):
            if notation == "json":
                return json.dumps(g, separators=(",", ":"))
            sep = " " if notation == "spaced" else ""
            return "\n".join(sep.join(str(v) for v in row) for row in g)

        prompts = []
        modes = [
            ("flat", "native"),
            ("flat", "transpose"),
            ("flat", "rotate"),
            ("flat", "flip"),
            ("spaced", "native"),
            ("json", "native"),
        ]
        for notation, view in modes:
            groups = [format_grid(transform(g, view), notation) for g in mats]
            sequence = [
                f"INPUT:\n{groups[i]}\nOUTPUT:\n{groups[i + 1]}"
                for i in range(0, len(groups) - 1, 2)
            ]
            sequence.append("INPUT:\n" + groups[-1] + "\nOUTPUT:\n")
            text = "\n\n".join(sequence)
            if len(text) < 9400:
                prompts.append((text, view, notation))
        return prompts

    def result(s, text, mode):
        if not isinstance(text, str) or not text.strip():
            return ""
        if s["kind"] == "riddle":
            answer = parse(s, re.split(r"[\n【]|答案解析|---", text.strip())[0])
            if len(answer) > 22 or any(
                v in answer for v in ("答：", "答案：", "？", "题目", "http", "<|")
            ):
                return ""
        else:
            text = text.strip()
            if mode[2] == "spaced":
                text = text.replace(" ", "")
            answer = clean(s, text)
            if answer:
                answer = json.dumps(
                    transform(json.loads(answer), mode[1], True), separators=(",", ":")
                )
        return "" if not answer or rejected_equivalent(s, answer) else answer

    async def sample(model, s, deadline):
        words = s["kind"] == "riddle"
        modes = [(q, "direct", "short") for q in phrasing(s)] if words else puzzle(s)
        if not modes:
            return []
        stops = ["\n", "<|im_end|>"] if words else ["\n\n", "INPUT:", "OUTPUT:", "<|im_end|>"]
        payload = {
            "model": model.model,
            "prompt": [v[0] for v in modes],
            "temperature": 0,
            "max_tokens": 38 if words else 420,
            "stop": stops,
            "logprobs": 1,
        }
        try:
            async with asyncio.timeout_at(deadline):
                response = await model.client.post("completions", json=payload)
                response.raise_for_status()
                answers = sorted(response.json()["choices"], key=lambda x: x["index"])
                if [r["index"] for r in answers] != list(range(len(modes))):
                    return []
                selected = []
                for entry, mode in zip(answers, modes, strict=True):
                    if entry.get("finish_reason") != "stop":
                        continue
                    value = result(s, entry.get("text"), mode)
                    if value:
                        log = [
                            v
                            for v in entry["logprobs"]["token_logprobs"]
                            if isinstance(v, (int, float)) and math.isfinite(v)
                        ]
                        selected.append(
                            {
                                "answer": value,
                                "confidence": math.exp(sum(log) / len(log)) if log else 0.0,
                            }
                        )
                return selected
        except (*MODEL_ERRORS, RuntimeError, RecursionError):
            return []

    async def vote(model, s, initial, entries, until):
        if not entries:
            return []
        c = Counter(e["answer"] for e in entries)
        candidates = list(
            dict.fromkeys(([initial] if initial else []) + [n for n, _ in c.most_common(5)])
        )
        if not 2 <= len(candidates) <= 6 or sum(map(len, candidates)) > 2500:
            return []
        if s["kind"] == "arc":
            if len(s["prompt"]) > 6400:
                return []
            query = (
                s["prompt"]
                + "\n逐个核对矩阵变换、尺寸、方向和所有颜色。现在改为选择题，忽略原作答格式，只写最佳答案的字母。"
            )
        else:
            query = (
                "这是经典的中文趣味问答。优先选择既符合题目陷阱又最像常见谜底的短语。"
                + s["prompt"]
                + "\n改为选择题，只写正确选项字母。"
            )
        try:
            async with asyncio.timeout_at(until):
                return await asyncio.gather(
                    *(ballot(model, query, n) for n in (candidates, candidates[::-1]))
                )
        except MODEL_ERRORS:
            return []

    def choose(s, initial, entries, votes, threshold=2, trust=0, weight=0.35):
        valid = Counter(
            e["answer"] for e in entries if e["answer"] and not rejected_equivalent(s, e["answer"])
        )
        if not valid:
            return initial
        dims = structural(matrices(s["prompt"])) if s["kind"] == "arc" else set()
        probs = pooled(votes, "log") if votes and all(votes) else {}
        allowed = set(valid)
        if len(dims) == 1:
            allowed = {v for v in valid if shape(json.loads(v)) in dims}
        if not allowed:
            return initial
        scores = {}
        for n, count in valid.items():
            if n not in allowed:
                continue
            confidence = max(e["confidence"] for e in entries if e["answer"] == n)
            if (
                count >= threshold
                and confidence >= trust
                and (not weight or probs.get(n, 0) >= weight)
            ):
                scores[n] = (count + confidence) * (1 + probs.get(n, 0))
        if not scores:
            return initial or next(v for v in valid if v in allowed)
        best = max(scores, key=scores.get)
        if initial and valid.get(initial, 0) >= valid[best]:
            return initial
        return best

    return _Namespace(
        Counter=Counter,
        MODEL_ERRORS=MODEL_ERRORS,
        asyncio=asyncio,
        ballot=ballot,
        choose=choose,
        clean=clean,
        json=json,
        math=math,
        matrices=matrices,
        parse=parse,
        phrasing=phrasing,
        pooled=pooled,
        puzzle=puzzle,
        re=re,
        rejected_equivalent=rejected_equivalent,
        result=result,
        sample=sample,
        shape=shape,
        structural=structural,
        transform=transform,
        vote=vote,
    )


_m_pattern15 = _init_pattern15()
del _init_pattern15


def _init_extra15():
    """Run extra language or grid prompts in parallel; bound every optional request."""

    import asyncio
    from typing import ClassVar

    pattern15 = _m_pattern15
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    rejected_equivalent = _m_student_agent.rejected_equivalent

    class Extra:
        completion_rules: ClassVar[dict] = {}
        trace_candidates = False

        async def answer(self, s):
            k = s["kind"]
            args = self.completion_rules.get(k)
            if not args or k not in ("riddle", "arc") or s["remaining"] < 2 or s["events"]:
                return await super().answer(s)
            loop = asyncio.get_running_loop()
            start = loop.time()
            end = start + s["remaining"] - 0.65
            task = asyncio.create_task(
                pattern15.sample(
                    self.model, s, min(end - 0.2, start + (5.3 if k == "arc" else 1.75))
                )
            )
            original = ""
            try:
                try:
                    async with asyncio.timeout_at(end):
                        original = await super().answer(s)
                except (*MODEL_ERRORS, RuntimeError):
                    pass
                values = await task
                ballots = []
                if args[2] or self.trace_candidates:
                    ballots = await pattern15.vote(
                        self.model, s, original, values, min(end, loop.time() + 1.0)
                    )
                candidate = pattern15.choose(s, original, values, ballots, *args)
                if self.trace_candidates:
                    self.record14["extra15"] = {
                        "original": original,
                        "proposals": values,
                        "votes": ballots,
                    }
                if candidate and not rejected_equivalent(s, candidate):
                    self.record14["changed15"] = candidate != original
                    return candidate
                if original:
                    return original
                raise RuntimeError("未获得完整答案")
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    return _Namespace(Extra=Extra)


_m_extra15 = _init_extra15()
del _init_extra15
