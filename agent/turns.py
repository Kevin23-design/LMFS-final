"""Decision policies for repeated clue and answer turns."""

from types import SimpleNamespace as _Namespace
from .evidence import _m_batch_facts
from .objects import _m_branches
from .evidence import _m_clue_text
from .objects import _m_diversify
from .evidence import _m_facets
from .objects import _m_long_grid
from .objects import _m_object_agent
from .objects import _m_recall
from .objects import _m_shortlist
from . import core as _m_student_agent


def _init_stop_agent():
    """Shared-evidence stopping policy for an alternating twenty-turn game."""

    import asyncio
    from collections import Counter

    base = _m_object_agent
    LongGridAgent = _m_long_grid.LongGridAgent
    legal_object = _m_student_agent.legal_object
    normalized_action = _m_student_agent.normalized_action
    public_evidence = _m_student_agent.public_evidence

    def isolates_leader(ranked, q, cache):
        """A yes/no answer could leave the next player just our leading candidate."""
        probs = [cache.get((n, q), 0.5) for _, n, _ in ranked[:5]]
        if len(probs) < 2:
            return False
        return (probs[0] > 0.72 and max(probs[1:]) < 0.28) or (
            probs[0] < 0.28 and min(probs[1:]) > 0.72
        )

    def decide(state, ranked, fresh, previous, original, reveal):
        """One extra early opportunity. After a miss, wait for new public facts."""
        if not ranked:
            return "ask"
        turn = state["turn"]
        if turn >= 19:
            return "final"
        clues, missed = public_evidence(state)
        mine = [k for _, k, team in missed if team == state["team"]]
        score, leader, errors = ranked[0]
        if original:
            return "base"
        if errors or len(clues) < 4:
            return "ask"
        if mine and len(clues) - mine[-1] < 2:
            return "ask"
        weight = fresh.get(leader, 0)
        gap = score - ranked[1][0] if len(ranked) > 1 else 0
        stable = leader == previous
        if turn >= 17 and weight >= 1 and (stable or gap >= 0.6):
            return "late"
        if mine:
            return "ask"
        if stable and weight >= 1 and (gap >= 0.45 or weight >= 2):
            return "steady"
        if weight >= 1 and gap >= 1.25:
            return "clear"
        if reveal and weight >= 1.5 and gap >= 0.35:
            return "reveal"
        return "ask"

    class TempoAgent(LongGridAgent):
        """Keep the R5 candidate proposals, verifier and prompts for a timing ablation."""

        width = 8
        ask_width = 4
        options = staticmethod(base.options)
        order = staticmethod(base.rank)
        pick = staticmethod(base.split_question)
        stop = staticmethod(decide)

        async def reset(self):
            await super().reset()
            self._leader = None
            self.trace = {}

        async def propose(self, state, final):
            return await asyncio.gather(
                base.candidates(self.model, state),
                base.suggest(self.model, state) if not final else asyncio.sleep(0, result=""),
            )

        def insert(self, state, choices, extra, support):
            if (
                extra
                and not any(normalized_action(n) in extra for n in support)
                and extra not in choices
            ):
                choices.insert(1, extra)

        async def ask_or_guess(self, state):
            self.trace = {}
            loop = asyncio.get_running_loop()
            deadline = loop.time() + state["remaining"] - 0.65
            key = state["number"], state["prompt"], state["team"]
            if getattr(self, "_key", None) != key or state["turn"] <= 2:
                self._key, self._cache, self._prior, self._leader = key, {}, {}, None
            previous = (
                self._leader[1] if self._leader and self._leader[0] == state["turn"] - 2 else None
            )
            self._leader = None
            choices = self.options(state)
            clues, _ = public_evidence(state)
            final = state["turn"] >= 19
            if not final and len(clues) < 2:
                if choices:
                    return "ask", choices[0]
                return await self.guarded_object(state, deadline)
            support = {}
            cache = self._cache
            sem = asyncio.Semaphore(9)

            async def check(n, q):
                if (n, q) not in cache:
                    async with sem:
                        cache[n, q] = await base.belief(self.model, n, q)

            ranked = []
            chosen = ""
            try:
                async with asyncio.timeout_at(min(deadline - 0.45, loop.time() + 4.5)):
                    fresh, extra = await self.propose(state, final)
                    support = fresh.copy()
                    for n, weight in self._prior.items():
                        if legal_object(state, "answer", n):
                            support[n] = support.get(n, 0) + min(0.85, weight * 0.45)
                    support = dict(Counter(support).most_common(self.width))
                    self.insert(state, choices, extra, support)
                    await asyncio.gather(*(check(n, q) for n in support for q, _ in clues[-10:]))
                    ranked = self.order(support, clues, cache)
                    self._prior = {n: support[n] for _, n, k in ranked[:4] if not k}
                    if ranked and not ranked[0][2]:
                        self._leader = (state["turn"], ranked[0][1])
                    original = base.guess_now(state, ranked, support)
                    reason = self.stop(state, ranked, fresh, previous, original, False)
                    if reason == "ask" and choices and not final:
                        await asyncio.gather(
                            *(
                                check(n, q)
                                for _, n, _ in ranked[:5]
                                for q in choices[: self.ask_width]
                            )
                        )
                        chosen = self.pick(choices[: self.ask_width], ranked, cache, state)
                        reason = self.stop(
                            state,
                            ranked,
                            fresh,
                            previous,
                            original,
                            isolates_leader(ranked, chosen, cache),
                        )
                    self.trace.update(reason=reason, previous=previous)
                    if reason != "ask" and ranked:
                        return "answer", ranked[0][1]
            except TimeoutError:
                self.trace.update(reason="fallback")
            if final and support:
                return "answer", self.order(support, clues, cache)[0][1]
            if not final and choices:
                return "ask", chosen or self.pick(choices[: self.ask_width], ranked, cache, state)
            return await self.guarded_object(state, deadline)

    PLAYERS = {"tempo": TempoAgent}
    return _Namespace(TempoAgent=TempoAgent, decide=decide, isolates_leader=isolates_leader)


_m_stop_agent = _init_stop_agent()
del _init_stop_agent


def _init_tactical_agent():
    """R9 challenger. Reuse R5 generation and verification with a different stopping rule."""

    import asyncio
    from collections import Counter

    ObjectAgent = _m_object_agent.ObjectAgent
    belief = _m_object_agent.belief
    candidates = _m_object_agent.candidates
    guess_now = _m_object_agent.guess_now
    options = _m_object_agent.options
    rank = _m_object_agent.rank
    split_question = _m_object_agent.split_question
    suggest = _m_object_agent.suggest
    legal_object = _m_student_agent.legal_object
    normalized_action = _m_student_agent.normalized_action
    public_evidence = _m_student_agent.public_evidence

    def first_shot(state, ranked):
        """Take one earlier shot only on a clear, uncontradicted leader."""
        if len(ranked) < 2 or ranked[0][2]:
            return False
        clues, misses = public_evidence(state)
        if len(clues) < 3 or any(team == state["team"] for _, _, team in misses):
            return False
        margin = ranked[0][0] - ranked[1][0]
        return margin >= (1.5 if len(clues) == 3 else 1.0)

    def informative(questions, ranked, cache):
        """Discard unanimous questions only if a measured alternative splits the field."""
        splits = []
        for q in questions:
            probs = [cache.get((name, q), 0.5) for _, name, _ in ranked[:5]]
            if probs and min(probs) < 0.35 and max(probs) > 0.65:
                splits.append(q)
        return splits

    def stable_shot(state, ranked, previous, support):
        if len(ranked) < 2:
            return False
        score, name, conflicts = ranked[0]
        clues, misses = public_evidence(state)
        return (
            name == previous
            and not conflicts
            and len(clues) >= 5
            and score - ranked[1][0] >= 0.5
            and support[name] >= 2
            and not any(team == state["team"] for _, _, team in misses)
        )

    class TacticalAgent(ObjectAgent):
        question_options = staticmethod(options)

        def allow_extra(self, ranked, previous, fresh):
            return True

        def novel(self, state, question):
            return True

        async def reset(self):
            await super().reset()
            self._leader = None

        async def ask_or_guess(self, state):
            loop = asyncio.get_running_loop()
            deadline = loop.time() + state["remaining"] - 0.65
            key = (state["number"], state["prompt"], state["team"])
            previous = None
            if self._leader and self._leader[:2] == (key, state["turn"] - 2):
                previous = self._leader[2]
            self._leader = None
            if getattr(self, "_key", None) != key or state["turn"] <= 2:
                self._key, self._cache, self._prior = key, {}, {}
            choices = self.question_options(state)
            clues, _ = public_evidence(state)
            final = state["turn"] >= 19
            if not final and len(clues) < 2 and choices:
                return "ask", choices[0]
            if not final and len(clues) < 2 and not choices:
                return await self.guarded_object(state, deadline)
            support = {}
            cache = self._cache
            sem = asyncio.Semaphore(9)

            async def check(name, q):
                if (name, q) not in cache:
                    async with sem:
                        cache[name, q] = await belief(self.model, name, q)

            try:
                async with asyncio.timeout_at(min(deadline - 0.45, loop.time() + 4.5)):
                    support, extra = await asyncio.gather(
                        candidates(self.model, state),
                        suggest(self.model, state) if not final else asyncio.sleep(0, result=""),
                    )
                    fresh = support.copy()
                    # Keep plausible earlier proposals only within this question.
                    for n, weight in self._prior.items():
                        if legal_object(state, "answer", n):
                            support[n] = support.get(n, 0) + min(0.85, weight * 0.45)
                    support = dict(Counter(support).most_common(8))
                    if (
                        extra
                        and not any(normalized_action(n) in extra for n in support)
                        and extra not in choices
                        and self.novel(state, extra)
                    ):
                        choices.insert(1, extra)
                    await asyncio.gather(*(check(n, q) for n in support for q, _ in clues[-10:]))
                    ranked = rank(support, clues, cache)
                    self._prior = {n: support[n] for _, n, conflicts in ranked[:4] if not conflicts}
                    if ranked and not ranked[0][2]:
                        self._leader = (key, state["turn"], ranked[0][1])
                    extra_ok = self.allow_extra(ranked, previous, fresh)
                    if guess_now(state, ranked, support) or (
                        extra_ok and first_shot(state, ranked)
                    ):
                        return "answer", ranked[0][1]
                    if choices:
                        await asyncio.gather(
                            *(check(n, q) for _, n, _ in ranked[:5] for q in choices[:4])
                        )
                        splits = informative(choices[:4], ranked, cache)
                        if (
                            extra_ok
                            and not splits
                            and stable_shot(state, ranked, previous, support)
                        ):
                            return "answer", ranked[0][1]
                        if splits:
                            choices = splits
            except TimeoutError:
                if final and support:
                    return "answer", rank(support, clues, cache)[0][1]
            ranked = rank(support, clues, cache)
            if final and ranked:
                return "answer", ranked[0][1]
            if not final and choices:
                return "ask", split_question(choices[:4], ranked, cache, state)
            return await self.guarded_object(state, deadline)

    return _Namespace(TacticalAgent=TacticalAgent)


_m_tactical_agent = _init_tactical_agent()
del _init_tactical_agent


def _init_revised_agent():
    """R9b. Normalize equivalent public questions and separate foods from fruits."""

    import re

    options = _m_object_agent.options
    legal_object = _m_student_agent.legal_object
    normalized_action = _m_student_agent.normalized_action
    TacticalAgent = _m_tactical_agent.TacticalAgent

    FOOD = (
        ("主食", "它常被当作主食吗？"),
        ("动物|肉|鱼|奶|蛋", "它的主要原料来自动物吗？"),
        ("甜", "它通常以甜味为主吗？"),
        ("液体|饮用|喝", "它通常是液体吗？"),
        ("发酵", "制作它通常需要发酵吗？"),
        ("油炸|煎炸", "它通常需要油炸吗？"),
        ("加热|热食|趁热", "它通常趁热食用吗？"),
        ("手拿|拿在|用手", "它通常直接用手拿着吃吗？"),
        ("馅", "它通常有馅料吗？"),
        ("谷物|谷类", "它的主要原料是谷物吗？"),
    )

    def canonical(question):
        # Only strip grammatical wrappers. Preserve qualifiers, measurements and negation.
        text = re.sub(r"[？?。\s]+$", "", question.strip())
        text = re.sub(r"^(?:请问)?(?:目标物品|目标物|目标|这个物品|这种东西|该物品|它)", "", text)
        text = re.sub(r"(?:吗|呢)$", "", text)
        text = re.sub(r"^(?:是不是|是否属于|是否是|属于|是(?!否))(?:一种|一类|一个)?", "是", text)
        text = re.sub("^是否", "", text)
        return "它" + text + "吗？" if text else question

    def clean(state):
        return dict(
            state,
            events=[
                dict(e, value=canonical(e["value"]))
                if e["action"] == "ask" and e.get("value")
                else e
                for e in state["events"]
            ],
        )

    class RevisedAgent(TacticalAgent):
        def novel(self, state, question):
            key = normalized_action(canonical(question))
            return not any(
                e["action"] == "ask" and normalized_action(e.get("value") or "") == key
                for e in state["events"]
            )

        def question_options(self, state):
            topic = state["prompt"].splitlines()[0]
            if re.search("食品|食物|美食|菜肴|小吃", topic) and not re.search("水果|蔬菜", topic):
                history = " ".join(
                    e.get("value") or "" for e in state["events"] if e["action"] == "ask"
                )
                pool = [
                    q
                    for pattern, q in FOOD
                    if not re.search(pattern, history) and legal_object(state, "ask", q)
                ]
            else:
                pool = options(state)
            return [q for q in pool if self.novel(state, q)]

        async def ask_or_guess(self, state):
            return await super().ask_or_guess(clean(state))

    class ConfirmedAgent(RevisedAgent):
        """R9c. Extra early guesses require both persistence and fresh support."""

        def allow_extra(self, ranked, previous, fresh):
            # One generation contributes at most 1.25. Exclude carry-over votes.
            return bool(ranked and ranked[0][1] == previous and fresh.get(previous, 0) >= 2.0)

        async def ask_or_guess(self, state):
            # Keep free-form attribute questions intact for the verifier.
            def normalize_event(e):
                if e["action"] == "ask" and e.get("value"):
                    q = canonical(e["value"])
                    if q.startswith("它是") and not q.startswith(("它是不是", "它是否")):
                        return dict(e, value=q)
                return e

            normalized = dict(state, events=[normalize_event(e) for e in state["events"]])
            return await TacticalAgent.ask_or_guess(self, normalized)

        def novel(self, state, question):
            return super().novel(clean(state), question)

    return _Namespace(FOOD=FOOD, canonical=canonical)


_m_revised_agent = _init_revised_agent()
del _init_revised_agent


def _init_value_agent():
    """Rank the next question by the answers predicted for the current hypotheses."""

    import asyncio
    import math
    import re
    from collections import Counter

    base = _m_object_agent
    FOOD = _m_revised_agent.FOOD
    canonical = _m_revised_agent.canonical
    TempoAgent = _m_stop_agent.TempoAgent
    isolates_leader = _m_stop_agent.isolates_leader
    legal_object = _m_student_agent.legal_object
    normalized_action = _m_student_agent.normalized_action
    public_evidence = _m_student_agent.public_evidence

    # Only question templates. No object list, referee labels or task-specific lookup.
    TOOLS = (
        "它主要用来测量吗？",
        "它通常能改变物体的形状吗？",
        "它的工作部分通常有锋利的边缘吗？",
        "使用时通常需要用两只手吗？",
    )
    FUNCTIONS = (
        "它的主要用途是清洁吗？",
        "它的主要用途是存放或携带物品吗？",
        "它通常由柔软的材料制成吗？",
        "它通常与个人护理有关吗？",
        "它的主要用途是保护使用者吗？",
    )
    FOOD_QUESTIONS = (
        "它属于加工过的食品吗？",
        "通常在正餐中食用它吗？",
        "它主要由多种不同原料组合而成吗？",
        "它是西式食品吗？",
        "它通常需要烘烤吗？",
        "它一般需要冷藏保存吗？",
    )

    # Generic aspects for categories that would otherwise all share the same prompts.
    DOMAINS = (
        (
            "文具|办公",
            (
                "它主要用来书写或绘画吗？",
                "使用它会消耗内部的材料吗？",
                "它主要用于整理纸张吗？",
                "它通常能在纸上留下颜色吗？",
                "它主要用来固定东西吗？",
                "它通常带有刻度吗？",
            ),
        ),
        (
            "厨|餐具",
            (
                "它的主要用途是烹饪吗？",
                "它主要用来盛放食物吗？",
                "使用时它通常直接接触热源吗？",
                "用餐时会直接拿它取食吗？",
                "它主要用于处理食材吗？",
            ),
        ),
        (
            "体育|运动",
            (
                "它主要用于球类运动吗？",
                "它通常接近球形吗？",
                "使用时一般需要拿在手里吗？",
                "它可以直接用来击球吗？",
                "它主要用于室内运动吗？",
            ),
        ),
        (
            "家电|家用电器|电器",
            (
                "它主要用在厨房里吗？",
                "它主要用来加热吗？",
                "它的主要用途是清洁吗？",
                "它通常带有电动机吗？",
                "它通常需要加水吗？",
                "它常用来改变室内环境吗？",
            ),
        ),
        ("(?<!交通)工具", TOOLS),
    )

    def equivalent(q):
        return normalized_action(
            re.sub(
                "通常|一般|主要|常常|经常|用来|用于|被用|需要|可以|是否|会",
                "",
                canonical(q),
            )
        )

    def permits(state, q):
        if not legal_object(state, "ask", q) or re.search("名称|名字|字数|叫做|几个字", q):
            return False
        if any(
            e["action"] == "ask" and equivalent(e.get("value") or "") == equivalent(q)
            for e in state["events"]
        ):
            return False
        for old, flag in public_evidence(state)[0]:
            if flag == "yes":
                if re.search("主要在陆地|主要在公路", old) and re.search(
                    "主要在水|主要在海|主要在空", q
                ):
                    return False
                if "主要在水上" in old and re.search("轮子|车轮|轨道|公路|陆地", q):
                    return False
                if "通常能够飞行" in old and "翅膀" in q:
                    return False
            if flag == "no" and "主要用来盛" in old and "主要用来盛" in q:
                return False
        return True

    def options(state):
        topic = state["prompt"].splitlines()[0]
        default = base.options(state)
        general = [q for _, q in base.GENERAL]
        if re.search("食品|食物|美食|小吃|菜肴", topic) and not re.search("水果|蔬菜", topic):
            qs = [q for _, q in FOOD]
            pool = qs[:3] + list(FOOD_QUESTIONS[:3]) + qs[3:] + list(FOOD_QUESTIONS[3:])
        elif re.search("日常用品|日用品|生活用品", topic):
            pool = general[:2] + list(FUNCTIONS) + general[2:]
        else:
            specialized = next((qs for key, qs in DOMAINS if re.search(key, topic)), None)
            pool = list(specialized) + general if specialized else default
        return [q for q in dict.fromkeys(pool) if permits(state, q)]

    def entropy(p):
        p = min(0.999, max(0.001, p))
        return -p * math.log2(p) - (1 - p) * math.log2(1 - p)

    def value(question, ranked, cache):
        if len(ranked) < 2:
            return 0
        top = ranked[:5]
        # Flatten the prior: these are a small, noisy sample of an open set.
        mass = [math.exp(0.65 * (score - top[0][0])) for score, _, _ in top]
        total = sum(mass)
        weights = [0.8 * m / total + 0.2 / len(top) for m in mass]
        predictions = [cache.get((n, question), 0.5) for _, n, _ in top]
        mean = sum(w * p for w, p in zip(weights, predictions, strict=True))
        expected = sum(w * entropy(p) for w, p in zip(weights, predictions, strict=True))
        return entropy(mean) - expected

    def pick(choices, ranked, cache, state):
        def utility(i):
            q = choices[i]
            risk = isolates_leader(ranked, q, cache) and state["turn"] >= 5
            return value(q, ranked, cache) - 0.15 * risk - 0.015 * i

        return choices[max(range(len(choices)), key=utility)]

    _options, _pick = options, pick

    class ValueAgent(TempoAgent):
        options = staticmethod(_options)
        pick = staticmethod(_pick)
        ask_width = 6

        def insert(self, state, choices, extra, support):
            if extra and permits(state, extra):
                super().insert(state, choices, extra, support)

    def compress(state):
        clues, rejections = public_evidence(state)
        topic = state["prompt"].splitlines()[0]
        parts = [topic]
        for label, heading in (("yes", "符合"), ("no", "不符合")):
            facts = [re.sub(r"^它|吗[?？]?$", "", q) for q, k in clues if k == label]
            if facts:
                parts.append(heading + "：" + "；".join(facts))
        if rejections:
            parts.append("已排除：" + "、".join(n for n, _, _ in rejections))
        return "\n".join(parts)

    async def diversify(model, state):
        prefix = "备选："
        prompt = (
            compress(state)
            + "\n根据各项特征想出来自不同小类的六种常见目标，注意区分原料与成品、物品与用途。列举具体名称，顿号隔开。"
        )
        try:
            raw = await base.prefixed(model, prompt, prefix, cap=56, temperature=0.45)
            return base.parse_names(state, raw.removeprefix(prefix))
        except base.MODEL_ERRORS:
            return []

    class ExpandAgent(ValueAgent):
        width = 10

        async def propose(self, state, final):
            (support, extra), alternative = await asyncio.gather(
                super().propose(state, final), diversify(self.model, state)
            )
            merged = Counter(support)
            for i, name in enumerate(alternative):
                merged[name] += 1.08 / (1 + 0.17 * i)
            return dict(merged.most_common(self.width)), extra

    return _Namespace(
        ValueAgent=ValueAgent, entropy=entropy, equivalent=equivalent, permits=permits, value=value
    )


_m_value_agent = _init_value_agent()
del _init_value_agent


def _init_search_agent():
    """Open-category search using only proposals and attribute checks from our endpoint."""

    import asyncio
    from collections import Counter

    old = _m_object_agent
    fill = _m_batch_facts.fill
    branch = _m_branches.branch
    CORE = _m_diversify.CORE
    extend = _m_diversify.extend
    rank = _m_diversify.rank
    weight = _m_diversify.weight
    POOLS = _m_facets.POOLS
    ROOT_ASK = _m_facets.ROOT_ASK
    evidence = _m_recall.evidence
    sample = _m_recall.sample
    adjust = _m_shortlist.adjust
    ballot = _m_shortlist.ballot
    decide = _m_stop_agent.decide
    isolates_leader = _m_stop_agent.isolates_leader
    legal_object = _m_student_agent.legal_object
    public_evidence = _m_student_agent.public_evidence
    ValueAgent = _m_value_agent.ValueAgent
    permits = _m_value_agent.permits
    value = _m_value_agent.value

    def priorities(domain, clues):
        """Expand aspects of the category only when prior responses make them relevant."""
        answers = dict(clues)
        qs = POOLS[domain]
        first = []
        skip = set()

        def yes(key):
            return answers.get(qs[key]) == "yes"

        if domain == "动物":
            if yes("乳"):
                first.extend("素养猎大蹄角林尾群夜")
                skip.update("虫羽鳞多鳍")
            elif yes("羽"):
                first.extend("水飞养猎小群鸣尾")
                skip.update("虫蹄多鳍毛乳角")
            elif yes("虫"):
                first.extend("飞猎素群鸣毒夜")
                skip.update("羽乳大蹄角鳍")
            elif yes("水"):
                first.extend("海鳍鳞壳猎小食")
            elif answers.get(qs["乳"]) == "no":
                first.extend("羽水虫飞小壳鳞多")
        elif domain == "植物":
            if yes("木"):
                first.extend("果花绿高园香针春刺")
            elif yes("食"):
                first.extend("菜叶地粮调籽果藤")
            if yes("花"):
                first.extend("香红春夏黄白盆紫")
            if yes("菜"):
                first.extend("地叶调香藤")
        else:
            if yes("喝"):
                first.extend("甜乳发冷热酸中早")
                skip.update("馅片手长脆蒸炸")
            elif yes("主"):
                first.extend("面米馅汤蒸西早手咸发")
            elif yes("甜"):
                first.extend("乳零烤手脆冷中馅米")
            elif yes("菜"):
                first.extend("肉辣动中酸海豆植")
            elif yes("动"):
                first.extend("肉乳咸冷热菜海")
            else:
                first.extend("主甜动喝谷零菜中")
        return [qs[k] for k in dict.fromkeys([*first, *qs]) if k not in skip]

    def options(state, domain, clues):
        if domain == "动植物":
            return [ROOT_ASK] if permits(state, ROOT_ASK) else []
        return [q for q in priorities(domain, clues) if permits(state, q)]

    def pick(choices, ranked, cache, state):
        def utility(i):
            q = choices[i]
            penalty = 0.16 if state["turn"] >= 5 and isolates_leader(ranked, q, cache) else 0.0
            return value(q, ranked, cache) - penalty - 0.022 * i

        return choices[max(range(len(choices)), key=utility)]

    def trim(state, items, domain):
        return {
            n: float(w)
            for n, w in items.items()
            if n != domain and legal_object(state, "answer", n)
        }

    async def proposals(model, state, method):
        if method == "legacy":
            return await old.candidates(model, state)
        if method == "scout":
            routes, extra = await asyncio.gather(
                sample(model, state, CORE), branch(model, state, ("tail", "branch_yes"))
            )
            combined = weight(routes, CORE)
            combined.update(weight(extra, ("tail",)))
            # This branch is speculative, so it carries a weaker vote.
            for n, w in weight(extra, ("branch_yes",)).items():
                combined[n] += 0.65 * w
            return dict(combined)
        routes = await sample(model, state, CORE)
        if method == "extended":
            routes.update(await extend(model, state, routes))
        return dict(weight(routes, tuple(routes)))

    def tests(names, clues, topic, mode):
        pairs = []
        if mode not in ("vote", "joint"):
            pairs.extend((n, q) for n in names for q, v in clues)
        if mode in ("joint", "balanced"):
            pairs.extend((n, tuple(clues), topic) for n in names)
        return pairs

    class SearchAgent(ValueAgent):
        generator = "core"
        width = 16
        rule = "balanced"
        carry = 0.75
        ask_width = 7

        async def assemble(self, state, topic):
            new = trim(state, await proposals(self.model, state, self.generator), topic)
            self.trace.update(generated=list(new))
            counts = Counter(new)
            for name, s in trim(state, self._prior, topic).items():
                counts[name] += min(self.carry, 0.43 * s)
            support = dict(counts.most_common(self.width))
            return new, support

        async def hypotheses(self, state, topic, clues):
            new, support = await self.assemble(state, topic)
            self.trace.update(support=support, fresh=new)
            await fill(self.model, tests(support, clues, topic, self.rule), self._cache)
            return rank(support, clues, self._cache, topic, self.rule)

        async def ask_or_guess(self, state):
            topic, clues, _ = evidence(state)
            if topic not in POOLS and topic != "动植物":
                return await super().ask_or_guess(state)
            self.trace = {}
            loop = asyncio.get_running_loop()
            end = loop.time() + max(0.0, state["remaining"] - 0.8)
            t = state["turn"]
            final = t >= 19
            key = (state["number"], state["prompt"], state["team"])
            if key != getattr(self, "_key", None) or t <= 2:
                self._prior, self._cache, self._leader, self._key = {}, {}, None, key
            prev = self._leader[1] if self._leader and self._leader[0] == t - 2 else None
            self._leader = None
            questions = options(state, topic, clues)[: self.ask_width]
            if not final and len(public_evidence(state)[0]) < 2 and questions:
                self.trace["reason"] = "open"
                return "ask", questions[0]
            if topic == "动植物" and not final and questions:
                self.trace["reason"] = "root"
                return "ask", questions[0]
            if topic == "动植物" and not final:
                # A rejected root question carries no type information.
                return await super().ask_or_guess(state)
            ranked = []
            try:
                async with asyncio.timeout_at(min(end - 0.35, loop.time() + 6.3)):
                    ranked = await self.hypotheses(state, topic, clues)
                    self.trace.update(ranked=ranked, previous=prev)
                    support = self.trace["support"]
                    self._prior = {n: support[n] for _, n, k in ranked[:5] if not k}
                    if ranked and not ranked[0][2]:
                        self._leader = (t, ranked[0][1])
                    # Recalibrate proposal votes to the scale of the four baseline routes.
                    norm = {"legacy": 1.0, "core": 0.75, "extended": 0.60, "scout": 0.62}[
                        self.generator
                    ]
                    counts = {n: w * norm for n, w in support.items()}
                    fresh = {n: w * norm for n, w in self.trace["fresh"].items()}
                    base = old.guess_now(state, ranked, counts)
                    reason = decide(state, ranked, fresh, prev, base, False)
                    question = None
                    if reason == "ask" and not final and questions:
                        keys = [(n, q) for _, n, _ in ranked[:5] for q in questions]
                        await fill(self.model, keys, self._cache)
                        question = pick(questions, ranked, self._cache, state)
                        reason = decide(
                            state,
                            ranked,
                            fresh,
                            prev,
                            base,
                            isolates_leader(ranked, question, self._cache),
                        )
                    self.trace.update(base=base, reason=reason)
                    if ranked and (reason != "ask" or final):
                        return "answer", ranked[0][1]
                    if question:
                        return "ask", question
            except TimeoutError:
                self.trace["reason"] = "fallback"
            if questions and not final:
                return "ask", questions[0]
            fallback = self.trace.get("support") or trim(state, self._prior, topic)
            if fallback:
                order = rank(fallback, clues, self._cache, topic, self.rule)
                return "answer", order[0][1]
            return await self.guarded_object(state, end)

    class Control(SearchAgent):
        generator = "legacy"
        width = 8
        carry = 0.85
        rule = "r12"

    class Extended(SearchAgent):
        generator = "extended"

    class Scout(SearchAgent):
        generator = "scout"

        async def hypotheses(self, state, topic, clues):
            order = await super().hypotheses(state, topic, clues)
            self.trace["initial"] = order
            try:
                async with asyncio.timeout(0.75):
                    votes = await ballot(self.model, state, [n for _, n, _ in order])
            except TimeoutError:
                return order
            return adjust(order, votes, 0.3)

    return _Namespace(
        Scout=Scout, options=options, pick=pick, proposals=proposals, tests=tests, trim=trim
    )


_m_search_agent = _init_search_agent()
del _init_search_agent


def _init_trail_agent():
    """Bounded memory of this game's model proposals. No inter-game candidate reuse."""

    import asyncio
    from collections import Counter

    summary = _m_clue_text.summary
    evidence = _m_recall.evidence
    generate = _m_recall.generate
    Scout = _m_search_agent.Scout
    proposals = _m_search_agent.proposals
    trim = _m_search_agent.trim

    def signature(state):
        return tuple(
            (r.get("team"), r.get("turn"), r.get("action"), r.get("value")) for r in state["events"]
        )

    async def unseen(model, state, prior):
        if not prior:
            return []
        topic, clues, wrong = evidence(state)
        body = summary(topic, clues, wrong)
        discussed = "、".join(list(prior)[:8])
        text = (
            body
            + "\n已经考虑过"
            + discussed
            + "。再从没讨论过的品种或近似事物中补充六个符合线索的具体名称，用顿号隔开。"
        )
        return await generate(model, state, (text, "还有：", 0.60))

    class Trail(Scout):
        async def reset(self):
            await super().reset()
            self._trail = {}
            self._context = None

        def remembered(self, state, topic):
            if self._context is None:
                return {}
            key, t, history = self._context
            if (state["number"], state["prompt"], state["team"]) != key or state["turn"] != t + 2:
                return {}
            if signature(state)[: len(history)] != history:
                return {}
            return trim(state, self._trail, topic)

        async def assemble(self, state, topic):
            prior = self.remembered(state, topic)
            raw, extra = await asyncio.gather(
                proposals(self.model, state, self.generator),
                unseen(self.model, state, prior),
            )
            for i, n in enumerate(extra):
                raw[n] = raw.get(n, 0) + 0.66 / (1 + 0.32 * i)
            new = trim(state, raw, topic)
            counts = Counter(new)
            for n, v in prior.items():
                counts[n] += min(0.92, 0.8 * v)
            shortlist = dict(counts.most_common(self.width))
            # Revisit up to three of the strongest dropped hypotheses. They must
            # pass the same public yes/no tests as fresh names before consideration.
            saved = [n for n in prior if n not in shortlist][:3]
            shortlist.update({n: counts[n] for n in saved})
            self.trace.update(generated=list(new), recovered=saved)
            return new, shortlist

        async def hypotheses(self, state, topic, clues):
            previous = self.remembered(state, topic)
            ranked = await super().hypotheses(state, topic, clues)
            fresh = self.trace["fresh"]
            self._trail = {}
            for i, (_, name, conflicts) in enumerate(ranked):
                if conflicts >= 2:
                    continue
                # Old votes fade. Repeating a popular word cannot grow its prior forever.
                credit = min(1.0, 0.6 * fresh.get(name, 0) + 0.55 * previous.get(name, 0))
                if name in fresh:
                    credit = max(credit, 0.78 / (1 + 0.09 * i))
                if conflicts:
                    credit *= 0.63
                if credit >= 0.2:
                    self._trail[name] = credit
                if len(self._trail) == 12:
                    break
            self._context = (
                (state["number"], state["prompt"], state["team"]),
                state["turn"],
                signature(state),
            )
            return ranked

    return _Namespace(Trail=Trail, signature=signature)


_m_trail_agent = _init_trail_agent()
del _init_trail_agent
