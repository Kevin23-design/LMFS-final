"""Rechecking candidate answers and visual votes."""

from types import SimpleNamespace as _Namespace
from .candidates import _m_blocks17
from .charts import _m_calculator18
from .review import _m_canvas17
from .evidence import _m_clue_text
from .programs import _m_contract18
from .evidence import _m_facets
from .selection import _m_final15
from .candidates import _m_grid14
from .candidates import _m_jury14
from .evidence import _m_reason15
from .objects import _m_recall
from .review import _m_recheck22
from .review import _m_routing17
from .review import _m_safety15
from .turns import _m_search_agent
from .preview import _m_sprint14
from . import core as _m_student_agent
from .review import _m_symbols22
from .preview import _m_timing14
from .candidates import _m_word_review


def _init_ballot16():
    """Compare names with a none-of-the-above option, using the same model and current clues only."""

    import asyncio
    import math

    summary = _m_clue_text.summary
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS

    LETTERS = "ABCDEFGH"
    NONE = "X"
    PREFIX = "选择："

    def prompt(topic, clues, rejected, names):
        assert 2 <= len(names) <= len(LETTERS)
        options = "\n".join(f"{k}. {n}" for k, n in zip(LETTERS, names))
        evidence = summary(topic, clues, rejected)
        return (
            "你是猜物游戏的复核员。逐项比较候选与已经确认的正反线索。"
            "名称本身也可能有约束。忽略不适合回答的问题。"
            "选最符合的一项，若没有符合的名称选X。只回答字母。\n"
            + evidence
            + "\n"
            + options
            + "\nX. 以上均不符合"
        ).replace("<|", "＜|")

    def probabilities(row, names):
        scores = row["logprobs"]["top_logprobs"][0]
        choices = {**dict(zip(LETTERS, names)), NONE: NONE}
        out = {name: 0.0 for name in choices.values()}
        for token, lp in scores.items():
            if token.strip() in choices and math.isfinite(lp) and lp <= 0:
                out[choices[token.strip()]] += math.exp(lp)
        total = sum(out.values())
        if not 0.55 <= total <= 1.01:
            return {}
        return {name: v / total for name, v in out.items()}

    async def compare(model, topic, clues, wrong, names, end, strict=False):
        names = list(dict.fromkeys(n for n in names if n != NONE))[: len(LETTERS)]
        if len(names) < 2:
            return {}
        orders = [names, list(reversed(names))]
        prompts = [
            "<|im_start|>user\n"
            + prompt(topic, clues, wrong, order)
            + "<|im_end|>\n<|im_start|>assistant\n"
            + PREFIX
            for order in orders
        ]
        data = {
            "model": model.model,
            "prompt": prompts,
            "temperature": 0,
            "max_tokens": 1,
            "logprobs": 14,
        }
        try:
            async with asyncio.timeout_at(end):
                response = await model.client.post("completions", json=data)
                response.raise_for_status()
                groups = sorted(response.json()["choices"], key=lambda c: c["index"])
                if [g["index"] for g in groups] != [0, 1]:
                    raise ValueError("Missing decisions")
                votes = [probabilities(x, row) for x, row in zip(groups, orders, strict=True)]
                if not all(votes):
                    return {}
                # Downweight a name supported in only one order. Keep the unassigned
                # probability as uncertainty rather than forcing a confident choice.
                return {k: math.sqrt(votes[0][k] * votes[1][k]) for k in votes[0]}
        except MODEL_ERRORS:
            if strict:
                raise
            return {}

    def rerank(ranking, opinion, influence):
        return sorted(
            (
                (v + influence * math.log1p(6 * opinion.get(name, 0)), name, c)
                for v, name, c in ranking
            ),
            reverse=True,
        )

    return _Namespace(
        LETTERS=LETTERS,
        MODEL_ERRORS=MODEL_ERRORS,
        NONE=NONE,
        PREFIX=PREFIX,
        asyncio=asyncio,
        compare=compare,
        math=math,
        probabilities=probabilities,
        prompt=prompt,
        rerank=rerank,
        summary=summary,
    )


_m_ballot16 = _init_ballot16()
del _init_ballot16


def _init_letters16():
    """Question-local name constraints. A verdict about one spelling is soft evidence for a synonym."""

    import math
    import re
    from collections import Counter

    legal_object = _m_student_agent.legal_object

    TWO = "它最常用的中文名称是两个汉字吗？"
    LONG = "它最常用的中文名称有三个或更多汉字吗？"
    THREE = "它最常用的中文名称是三个汉字吗？"
    HEADER = "它最常用的中文名称中包含“"
    TAIL = "”字吗？"

    def named(letter):
        if not re.fullmatch(r"[\u3400-\u9fff]", letter):
            raise ValueError("Expected one Chinese character")
        return HEADER + letter + TAIL

    def parse(q):
        if q in {TWO, LONG, THREE}:
            return q
        letter = q.removeprefix(HEADER).removesuffix(TAIL)
        if re.fullmatch(r"[\u3400-\u9fff]", letter) and named(letter) == q:
            return letter
        return ""

    def conforms(q, name):
        k = parse(q)
        if not k or not re.fullmatch(r"[\u3400-\u9fff]+", name):
            return None
        if k == TWO:
            return len(name) == 2
        if k == THREE:
            return len(name) == 3
        if k == LONG:
            return len(name) >= 3
        return k in name

    def mismatch(name, rules):
        return sum(
            result != (v == "yes") for q, v in rules if (result := conforms(q, name)) is not None
        )

    def propose(state, ranked, clues, allow_character=True):
        if not (5 <= state["turn"] <= 15) or len(ranked) < 5:
            return ""
        asked = [
            e.get("value", "")
            for e in state["events"]
            if e["action"] == "ask" and parse(e.get("value") or "")
        ]
        confirmed = [q for q, v in clues if parse(q)]
        # A human may reject all name questions. Do not insist after a refusal.
        if len(asked) > len(confirmed) or len(asked) >= 2:
            return ""
        names = {
            n: math.exp((score - ranked[0][0]) * 0.45)
            for score, n, _ in ranked[:12]
            if re.fullmatch(r"[\u3400-\u9fff]{1,9}", n)
        }
        if len(names) < 5:
            return ""
        candidates = [] if any(k in (TWO, THREE, LONG) for k in asked) else [TWO, THREE, LONG]
        if allow_character and not any(len(parse(q)) == 1 for q in asked):
            counts = Counter(c for n in names for c in sorted(set(n)))
            candidates.extend(named(c) for c, v in counts.items() if v >= 2)
        best = ""
        best_score = -1
        for q in candidates:
            if not legal_object(state, "ask", q):
                continue
            choices = [n for n in names if conforms(q, n)]
            if not 2 <= len(choices) <= len(names) - 2:
                continue
            mass = sum(names[n] for n in choices) / sum(names.values())
            if not 0.25 <= mass <= 0.75:
                continue
            score = 1 - abs(mass - 0.5) * 2 + 0.05 * (len(parse(q)) == 1)
            if score > best_score:
                best, best_score = q, score
        return best

    return _Namespace(
        Counter=Counter,
        HEADER=HEADER,
        LONG=LONG,
        TAIL=TAIL,
        THREE=THREE,
        TWO=TWO,
        conforms=conforms,
        legal_object=legal_object,
        math=math,
        mismatch=mismatch,
        named=named,
        parse=parse,
        propose=propose,
        re=re,
    )


_m_letters16 = _init_letters16()
del _init_letters16


def _init_strategy16():
    """Live guess policies. Only questions and candidates already produced in this game are used."""

    import asyncio
    import math
    from collections import Counter

    ballot16 = _m_ballot16
    letters16 = _m_letters16
    summary = _m_clue_text.summary
    POOLS = _m_facets.POOLS
    evidence = _m_recall.evidence
    generate = _m_recall.generate
    options = _m_search_agent.options
    trim = _m_search_agent.trim
    Sprint = _m_sprint14.Sprint
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    legal_object = _m_student_agent.legal_object
    public_evidence = _m_student_agent.public_evidence
    Patient = _m_timing14.Patient

    async def complete_name(model, s, topic, clues):
        ruled = [(q, v) for q, v in clues if letters16.parse(q)]
        if not ruled:
            return []
        _, _, bad = evidence(s)
        text = summary(topic, clues, bad).replace("<|", "＜|")
        prompts = [
            (
                "根据特征回想最常见的中文名称，逐一检查字数和字形，不要解释。列举六个。\n" + text,
                "候选：",
                0.35,
            ),
            (
                "根据下列信息，列举容易被遗漏的具体品种或常用别名。遵守已知的名称限制，用顿号分隔。\n"
                + text,
                "例如：",
                0.52,
            ),
        ]
        try:
            async with asyncio.timeout(min(2.5, max(0, s["remaining"] - 1.45))):
                generated = await asyncio.gather(*(generate(model, s, p) for p in prompts))
            return [n for group in generated for n in group if not letters16.mismatch(n, ruled)]
        except MODEL_ERRORS:
            return []

    class Decision:
        spell = 0
        weight16 = 0.0
        soft_guard = False
        cost = False

        async def assemble(self, state, topic):
            _, clues, _ = evidence(state)
            form = [(q, v) for q, v in clues if letters16.parse(q)]
            if not self.spell or not form:
                return await super().assemble(state, topic)
            task = asyncio.create_task(complete_name(self.model, state, topic, clues))
            try:
                fresh, existing = await super().assemble(state, topic)
                extra = await task
                boosts = trim(state, Counter(extra), topic)
                for n, v in boosts.items():
                    fresh[n] = fresh.get(n, 0) + 0.56 * v
                self.trace["generated"] = list(
                    dict.fromkeys([*self.trace.get("generated", []), *fresh])
                )
                self.trace["form_proposals"] = list(boosts)
                support = Counter(fresh)
                for n, v in existing.items():
                    support[n] = max(v, support[n])
                # A synonym may use a different length. Keep a route back for that case.
                limit = self.width + 3
                reweighted = sorted(
                    support,
                    key=lambda n: support[n] * 0.23 ** letters16.mismatch(n, form),
                    reverse=True,
                )
                keys = list(dict.fromkeys([*reweighted[: limit - 3], *support]))[:limit]
                selected = {n: support[n] for n in keys}
                for name in selected:
                    for q, _ in form:
                        bit = letters16.conforms(q, name)
                        if bit is not None:
                            self._cache[name, q] = 0.90 if bit else 0.10
                return fresh, selected
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        async def hypotheses(self, s, topic, clues):
            loop = asyncio.get_running_loop()
            start = loop.time()
            order = await super().hypotheses(s, topic, clues)
            if not order or not self.weight16 or len(clues) < 4:
                return order
            end = min(start + min(s["remaining"] - 1.7, 5.75), loop.time() + 0.82)
            if end - loop.time() < 0.12:
                return order
            top = [n for _, n, _ in order[:8]]
            votes = await ballot16.compare(self.model, topic, clues, evidence(s)[2], top, end)
            self.trace["jury"] = votes
            self.trace["prior_top"] = top[0]
            return ballot16.rerank(order, votes, self.weight16) if votes else order

        async def ask_or_guess(self, s):
            action, content = await super().ask_or_guess(s)
            topic, clues, _ = evidence(s)
            if topic not in POOLS or s["turn"] >= 19 or self.trace.get("reason") == "fallback":
                return action, content
            rank = self.trace.get("ranked", [])
            if not rank:
                return action, content
            if action == "answer" and self.soft_guard and self.cost:
                # Publicly rejected questions are not negative attributes. Be more
                # conservative if candidate checks disagree or a draft is unstable.
                score, n, conflicts = rank[0]
                gap = score - rank[1][0] if len(rank) > 1 else 0
                votes = self.trace.get("jury", {})
                signs = (
                    int(bool(conflicts))
                    + int(gap < 0.38)
                    + int(self.trace.get("previous") != n)
                    + int(self.trace["fresh"].get(n, 0) < 1.05)
                    + int(votes.get("X", 0) > 0.35)
                )
                _, wrong = public_evidence(s)
                errors = sum(who == s["team"] for _, _, who in wrong)
                if (signs >= 3 or (errors >= 1 and signs >= 2)) and (
                    qs := options(s, topic, clues)
                ):
                    content, action = qs[0], "ask"
                    self.trace["reason"] = "wait16"
            if self.spell and action == "ask":
                q = letters16.propose(s, rank, clues, self.spell >= 2)
                if q and legal_object(s, "ask", q):
                    self.trace["reason"] = "name16"
                    return "ask", q
            return action, content

    def policy(core, *, spell=0, weight=0, guard=False, cost=False):
        if spell not in (0, 1, 2) or not math.isfinite(weight) or not 0 <= weight <= 3:
            raise ValueError("Invalid policy")
        return type(
            "GuessClient",
            (Decision, core),
            {"spell": spell, "weight16": weight, "soft_guard": guard, "cost": cost},
        )

    OPTIONS = {
        "fast": Sprint,
        "slow": Patient,
        "length": policy(Sprint, spell=1),
        "letter": policy(Sprint, spell=2),
        "watch": policy(Patient, cost=True, guard=True),
        "slowletter": policy(Patient, spell=2, cost=True),
        "reserve": policy(Patient, spell=2, cost=True, guard=True),
    }
    return _Namespace(policy=policy)


_m_strategy16 = _init_strategy16()
del _init_strategy16


def _init_final16():
    """Course charges a submitted guess. Practice and arena do not."""

    previous = _m_final15.build
    policy = _m_strategy16.policy

    def build(rule):
        base = previous(rule)
        if rule == "course":
            return policy(base, spell=2, guard=True, cost=True)
        return base

    return _Namespace(build=build)


_m_final16 = _init_final16()
del _init_final16


def _init_final17():
    """Preserve the two selected guess policies. Use the original grid client."""

    prior = _m_final16.build

    def build(rule):
        return prior(rule)

    return _Namespace(build=build)


_m_final17 = _init_final17()
del _init_final17


def _init_glimpse18():
    """Get additional votes from the same model using only publicly revealed tiles."""

    import asyncio
    import base64
    import io
    import math

    panel = _m_jury14.panel
    pooled = _m_jury14.pooled
    valid_names = _m_jury14.valid_names
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS

    def visible(snapshot, tiles, style):
        from PIL import Image

        if (
            not snapshot.startswith("data:image/png;base64,")
            or len(snapshot) > 6000000
            or not tiles
            or not all(type(k) is int and 1 <= k <= 9 for k in tiles)
            or len(set(tiles)) != len(tiles)
            or len(tiles) > 8
        ):
            return ""
        raw = base64.b64decode(snapshot.split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(raw)) as img:
            if img.format != "PNG" or not (32 <= img.width <= 2300 and 32 <= img.height <= 2300):
                return ""
            im = img.convert("RGB")
        w, h = im.size
        boxes = []
        for k in sorted(tiles):
            i, j = divmod(k - 1, 3)
            boxes.append((w * j // 3, h * i // 3, w * (j + 1) // 3, h * (i + 1) // 3))
        if style == "strip":
            gap = 4
            dims = [(x2 - x1, y2 - y1) for x1, y1, x2, y2 in boxes]
            columns = 2 if len(dims) <= 4 else 3
            rows = (len(dims) + columns - 1) // columns
            dx = max(x for x, _ in dims) + gap
            dy = max(y for _, y in dims) + gap
            view = Image.new("RGB", (columns * dx + gap, rows * dy + gap), "#eeeeee")
            for n, b in enumerate(boxes):
                row, col = divmod(n, columns)
                view.paste(im.crop(b), (gap + col * dx, gap + row * dy))
        elif style in ("gray", "zoom"):
            view = Image.new("RGB", im.size, "#bbbbbb" if style == "gray" else "#ffffff")
            for b in boxes:
                view.paste(im.crop(b), b)
            if style == "zoom":
                left, top, right, bottom = zip(*boxes, strict=True)
                view = view.crop((min(left), min(top), max(right), max(bottom)))
        else:
            return ""
        if max(view.size) < 360:
            ratio = 360 / max(view.size)
            view = view.resize(
                (round(view.width * ratio), round(view.height * ratio)),
                Image.Resampling.LANCZOS,
            )
        view.thumbnail((512, 512), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        view.save(out, format="PNG")
        return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()

    async def gather(model, s, deadline, views=("gray", "zoom", "strip")):
        labels = valid_names(s)
        if len(labels) < 2:
            return {}

        async def ballot(name):
            try:
                async with asyncio.timeout_at(deadline):
                    alt = s
                    if name == "blank":
                        alt = dict(s, image="")
                    elif name != "image":
                        image = await asyncio.to_thread(
                            visible, s.get("image", ""), s.get("tiles", []), name
                        )
                        if not image:
                            return []
                        alt = dict(s, image=image)
                    return await panel(model, alt, labels)
            except (*MODEL_ERRORS, OSError, RuntimeError):
                return []

        keys = ("image", "blank", *views)
        values = await asyncio.gather(*(ballot(k) for k in keys))
        return dict(zip(keys, values, strict=True))

    def ranked(groups, weight, style, alternate):
        image = pooled(groups.get("image", []), "log")
        blank = pooled(groups.get("blank", []), "log")
        if not image:
            return {}
        sets = [pooled(groups.get(k, []), "log") for k in style]
        sets = [s for s in sets if s and set(s) == set(image)]
        if not sets:
            alternate = 0

        def value(k):
            visual = math.log(0.002 + image[k])
            score = visual
            if alternate:
                augmented = sum(math.log(0.002 + s[k]) for s in sets) / len(sets)
                score = (1 - alternate) * visual + alternate * augmented
            return score - weight * math.log(0.002 + blank.get(k, 1 / len(image)))

        return {k: value(k) for k in image}

    return _Namespace(
        MODEL_ERRORS=MODEL_ERRORS,
        asyncio=asyncio,
        base64=base64,
        gather=gather,
        io=io,
        math=math,
        panel=panel,
        pooled=pooled,
        ranked=ranked,
        valid_names=valid_names,
        visible=visible,
    )


_m_glimpse18 = _init_glimpse18()
del _init_glimpse18


def _init_reinterpret18():
    """Re-examine the public clue with short, independently framed questions."""

    import asyncio
    import re

    reason15 = _m_reason15
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    build_prompt = _m_student_agent.build_prompt
    clean = _m_student_agent.clean
    prefixed = _m_student_agent.prefixed
    rejected_equivalent = _m_student_agent.rejected_equivalent
    parse = _m_word_review.parse

    IDEAS = {
        "riddle": (
            "将问题里的关键词换一种词义或断句。若是问什么东西，回答具体名词；若问为什么，给出一句最短的理由。",
            "核对问题预设的时间、地点与因果关系。找一个使表面矛盾消失的例外。只给公认的简短谜底。",
            "考虑同音字、双关、俗语、字形与反问。把最贴切的答案代回原问句，能同时满足所有条件才保留。",
        ),
        "picture": (
            "先按原图的阅读顺序把每个形象换成最常用的单字或读音，连读为题目要求的词语。首字提示如有必须保留。",
            "观察图上文字、数量、排列、覆盖关系和动作，找出与整个画面吻合的词。",
            "考虑图中多个符号的读音是否拼成常见名称或成语。按照提示和词语类别检查是否有更合适的同音字。",
        ),
    }

    async def try_one(model, s, i, end):
        k = s["kind"]
        clue = build_prompt(s).replace("只输出最终答案。", "")
        hint = s.get("hint") or ""
        prefix = "谜底：" if k == "riddle" else "答案："
        question = clue + "\n" + IDEAS[k][i]
        if i == 2:
            prefix = "要点："
            question += "只写两行。第一行用几个词概括关键点，第二行给出“答案：”加最简答案。"
        else:
            question += "不要解释，只写最终答案。"
        try:
            async with asyncio.timeout_at(end):
                raw = await prefixed(
                    model,
                    question,
                    prefix,
                    image=s.get("image", ""),
                    cap=110 if i == 2 else 42,
                    temperature=0 if i != 1 else 0.32,
                )
                if not raw:
                    return ""
                if i == 2:
                    m = re.search(r"(?:^|\n)\s*答案[：:]\s*([^\n]+)", raw)
                    if not m:
                        return ""
                    raw = m[1]
                else:
                    raw = raw.removeprefix(prefix)
                answer = parse(s, raw) if k == "riddle" else clean(s, raw)
                if not answer or len(answer) > 26 or rejected_equivalent(s, answer):
                    return ""
                if k == "picture":
                    if len(hint) == 1 and not answer.startswith(hint):
                        return ""
                    if re.search("四字成语|四字词语", s["prompt"]) and len(answer) != 4:
                        return ""
                return answer
        except (*MODEL_ERRORS, RecursionError, RuntimeError):
            return ""

    async def solicit(model, s, end):
        return await asyncio.gather(*(try_one(model, s, i, end) for i in range(3)))

    def revise(initial, items, votes, rule):
        if rule == "unanimous":
            if len(set(items)) == 1 and items[0]:
                return items[0]
            return initial
        return reason15.choose(initial, dict(enumerate(items)), votes, 0.4, float(rule), "log")

    return _Namespace(
        IDEAS=IDEAS,
        MODEL_ERRORS=MODEL_ERRORS,
        asyncio=asyncio,
        build_prompt=build_prompt,
        clean=clean,
        parse=parse,
        prefixed=prefixed,
        re=re,
        reason15=reason15,
        rejected_equivalent=rejected_equivalent,
        revise=revise,
        solicit=solicit,
        try_one=try_one,
    )


_m_reinterpret18 = _init_reinterpret18()
del _init_reinterpret18


def _init_tools18():
    """Dispatch only the selected, time-bounded tool for the active question."""

    import asyncio
    from typing import ClassVar

    calculator18 = _m_calculator18
    contract18 = _m_contract18
    glimpse18 = _m_glimpse18
    reason15 = _m_reason15
    reinterpret18 = _m_reinterpret18
    adjusted = _m_jury14.adjusted
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    rejected_equivalent = _m_student_agent.rejected_equivalent

    def cast_pick(groups, rule):
        if rule == "base":
            scores = adjusted(groups, 0.4)
        else:
            weight, styles, combine = rule
            scores = glimpse18.ranked(groups, weight, styles, combine)
        return max(scores, key=scores.get) if scores else ""

    def decide(kind, info, rule):
        if kind == "cast":
            return cast_pick(info["groups"], rule)
        initial = info["original"]
        if rule == "base":
            return initial
        if kind == "math":
            return calculator18.decide(initial, info["alternatives"], rule)
        if kind == "code":
            idx = contract18.choose(info["syntax"], info["votes"], *rule)
            return [initial, *info["alternatives"]][idx]
        return reinterpret18.revise(initial, info["alternatives"], info["votes"], rule)

    async def extras(model, state, end):
        k = state["kind"]
        if k == "code":
            return await contract18.implementations(model, state, end)
        if k == "math":
            return await calculator18.solicit(model, state, end)
        return await reinterpret18.solicit(model, state, end)

    async def evaluate(model, s, regular, extra, end):
        k = s["kind"]
        log = {"original": regular}
        if k == "code":
            items, votes = await contract18.review(model, s, regular, extra, end)
            log.update(alternatives=extra[1:], syntax=items, votes=votes, contract=bool(extra[0]))
        else:
            log.update(alternatives=extra)
            if k != "math":
                log["votes"] = await reason15.compare(
                    model, s, regular, dict(enumerate(extra)), end
                )
        return log

    class Tools:
        rules18: ClassVar[dict] = {}
        inspect18 = False

        async def recognize(self, s, deadline):
            rule = self.rules18.get("cast", "base")
            if not self.inspect18 and rule == "base":
                return await super().recognize(s, deadline)
            try:
                styles = ("zoom", "gray", "strip") if self.inspect18 else rule[1]
                info = {"groups": await glimpse18.gather(self.model, s, deadline, styles)}
                rows = info["groups"]["image"]
                if len(rows) == 2 and all(rows):
                    if self.inspect18:
                        self.record14["tools18"] = info
                    value = decide("cast", info, rule)
                    if value and not rejected_equivalent(s, value):
                        return value
            except (*MODEL_ERRORS, RuntimeError):
                pass
            if asyncio.get_running_loop().time() + 0.12 < deadline:
                return await super().recognize(s, deadline)
            return ""

        async def answer(self, s):
            k = s["kind"]
            rule = self.rules18.get(k, "base")
            if (
                k not in ("code", "math", "picture", "riddle")
                or not self.inspect18
                and rule == "base"
                or s["turn"] != 1
                or any(e["action"] != "help" for e in s["events"])
                or s["remaining"] < (5.5 if k == "code" else 3)
            ):
                return await super().answer(s)
            loop = asyncio.get_running_loop()
            start = loop.time()
            stop = start + s["remaining"] - (1 if k == "code" else 0.5)
            limit = min(
                stop - 0.5,
                start + {"code": 8.5, "math": 2.4, "picture": 2.2, "riddle": 1.9}[k],
            )
            job = asyncio.create_task(extras(self.model, s, limit))
            regular = ""
            try:
                try:
                    async with asyncio.timeout_at(stop):
                        regular = await super().answer(s)
                except (*MODEL_ERRORS, RuntimeError, RecursionError):
                    pass
                try:
                    if loop.time() < stop:
                        async with asyncio.timeout_at(stop):
                            extra = await job
                            info = await evaluate(
                                self.model, s, regular, extra, min(stop, loop.time() + 1.1)
                            )
                            if self.inspect18:
                                self.record14["tools18"] = info
                            value = decide(k, info, rule)
                            if value and not rejected_equivalent(s, value):
                                self.record14["changed18"] = value != regular
                                return value
                except (*MODEL_ERRORS, RuntimeError, RecursionError):
                    pass
                if regular:
                    return regular
                raise RuntimeError("未能在时限内生成合规答案")
            finally:
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)

    return _Namespace(Tools=Tools)


_m_tools18 = _init_tools18()
del _init_tools18


def _init_arithmetic_client():
    """Use the conservative arithmetic review only."""

    previous = _m_final17.build
    Tools = _m_tools18.Tools

    def build(rule):
        return type("ArithmeticClient", (Tools, previous(rule)), {"rules18": {"math": 3}})

    return _Namespace(build=build)


_m_arithmetic_client = _init_arithmetic_client()
del _init_arithmetic_client


def _init_hints19():
    """Free help only, never spend on an unsupported task or an inherited ordinary hint."""

    def uses(mode, kind, remaining, draft):
        if remaining <= 0:
            return False
        if kind == "cast":
            return True
        if kind == "poem":
            return not draft
        if kind == "picture":
            if mode == "early":
                return True
            if mode == "save":
                return not draft
            if mode == "split":
                return remaining == 2 or not draft
            return remaining == 2
        if kind == "math":
            return mode != "tile" or remaining == 2 or not draft
        return False

    class Help:
        allocation = "value"

        async def should_help(self, state):
            if self.allocation == "value" or self.help_policy != "value":
                return await super().should_help(state)
            team = state["team"]
            if not self.help_if_free or state["used"][team] >= 2:
                return False
            if state["kind"] == "cast":
                return await super().should_help(state)
            if state["hint"] or state.get("inherited") == team:
                return False
            if any(x.get("team") == team and x["action"] == "help" for x in state["events"]):
                return False
            return uses(
                self.allocation,
                state["kind"],
                2 - state["used"][team],
                self.key(state) in self.memory,
            )

    return _Namespace(Help=Help)


_m_hints19 = _init_hints19()
del _init_hints19


def _init_final19():
    """Spend free hints on picture clues while they are available. Keep center-first tiles."""

    previous = _m_arithmetic_client.build
    Help = _m_hints19.Help

    def build(rule):
        return type("QuotaClient", (Help, previous(rule)), {"allocation": "early"})

    return _Namespace(build=build)


_m_final19 = _init_final19()
del _init_final19


def _init_names17():
    """Accept a whole tool name or its ID. Refuse prose, partial names and uncertain choices."""

    import asyncio
    import re

    PREFIX = _m_canvas17.PREFIX
    TOOLS = _m_canvas17.TOOLS
    checked = _m_canvas17.checked
    command_prompt = _m_canvas17.command_prompt
    matrices = _m_canvas17.matrices
    ToolGrid = _m_routing17.ToolGrid
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    rejected_equivalent = _m_student_agent.rejected_equivalent

    def key_of(text):
        token = text.strip().strip("。.")
        if token in TOOLS:
            return token
        for k, v in TOOLS.items():
            if token == v or re.fullmatch(re.escape(k) + r"[\s=、.：:]*" + re.escape(v), token):
                return k
        return ""

    def named_prompt(mats, style):
        text = command_prompt(mats)
        if not text:
            return ""
        _, _, examples = text.split("\n", 2)
        if style == "full":
            return "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n" + PREFIX
        if style == "literal":
            table = "、".join(TOOLS.values())
            return (
                "<|im_start|>user\n选择能解释所有示例的操作，仅写完整操作名。可选："
                + table
                + "\n"
                + examples
                + "<|im_end|>\n<|im_start|>assistant\n操作名："
            )
        if style == "choice":
            return "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n" + PREFIX
        raise ValueError(style)

    async def identify(model, mats, end, styles=("full", "literal")):
        prompts = [named_prompt(mats, style) for style in styles]
        if not all(prompts):
            return []
        payload = {
            "model": model.model,
            "max_tokens": 24,
            "temperature": 0,
            "prompt": prompts,
            "stop": ["\n", "<|im_end|>", "。"],
        }
        if styles == ("choice",):
            payload["structured_outputs"] = {"choice": list(TOOLS) + list(TOOLS.values())}
        async with asyncio.timeout_at(end):
            resp = await model.client.post("completions", json=payload)
            resp.raise_for_status()
            replies = sorted(resp.json()["choices"], key=lambda x: x["index"])
            if [r["index"] for r in replies] != list(range(len(prompts))):
                return []
            return [key_of(r["text"]) if r.get("finish_reason") == "stop" else "" for r in replies]

    class NamedGrid(ToolGrid):
        styles17 = ("full", "literal")

        async def _predict_grid(self, state, limit):
            mats = matrices(state["prompt"])
            if len(mats) < 5:
                return ""
            try:
                keys = await identify(self.model, mats, limit, self.styles17)
                result = checked(mats, keys)
                if result and rejected_equivalent(state, result):
                    return ""
                if keys:
                    self._grid_decision = (self.key(state), result)
                    self.record14["keys17"] = keys
                    self.record14["verified17"] = bool(result)
                return result
            except (*MODEL_ERRORS, RuntimeError):
                return ""

    return _Namespace(NamedGrid=NamedGrid, key_of=key_of)


_m_names17 = _init_names17()
del _init_names17


def _init_menu20():
    """Use public dimensions to restrict a second model prompt. Require exact verified calls."""

    import asyncio

    TOOLS = _m_canvas17.TOOLS
    checked = _m_canvas17.checked
    matrices = _m_canvas17.matrices
    shape = _m_grid14.shape
    key_of = _m_names17.key_of
    finish = _m_routing17.finish
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    rejected_equivalent = _m_student_agent.rejected_equivalent

    def compatible(left, right):
        h, w = left
        r, c = right
        modes = set()
        if left == right:
            modes.update("ABFHRS")
        if left[::-1] == right:
            modes.update("CDEG")
        if h >= r and w >= c:
            modes.update("KLMNO")
        if (r, c) == (1, 1):
            modes.update("UV")
        if (r, c) == (h * h, w * w):
            modes.add("W")
        if (r, c) == (h, 2 * w):
            modes.add("P")
        if (r, c) == (h * 2, w):
            modes.add("Q")
        if (r, c) == (h * 2, w * 2):
            modes.add("T")
        if left != right and r % h == 0 and c % w == 0:
            modes.update("IJ")
        return modes

    def menu(mats):
        if len(mats) < 5 or len(mats) % 2 != 1:
            return ()
        sizes = [shape(v) for v in mats[:-1]]
        choices = set(TOOLS) - {"X"}
        for a, b in zip(sizes[::2], sizes[1::2], strict=True):
            choices.intersection_update(compatible(a, b))
        if len(set(sizes[1::2])) != 1 or sizes[::2] == sizes[1::2]:
            choices.difference_update("LMNO")
        if sizes[::2] == sizes[1::2]:
            choices.discard("K")
        return tuple(k for k in TOOLS if k in choices) + ("X",) if choices else ()

    def outline(m):
        h, w = shape(m)
        lines = ["".join(str(x) for x in row) for row in m]
        return f"{h}行{w}列\n" + "\n".join(lines)

    def prompt(mats, available):
        # Fit a short prompt even on large grids. Exact verification still uses every example.
        examples = []
        for a, b in zip(mats[:-1:2], mats[1:-1:2], strict=True):
            examples.append("原图" + outline(a) + "\n结果" + outline(b))
        take = sorted(examples, key=len)[:2]
        return (
            "从表中选择一种能解释下列示例的变换。图形以逐行数字展示。不能确定时选其余。只输出对应字母。\n"
            + "\n".join(take)
            + "\n"
            + "\n".join(k + ". " + TOOLS[k] for k in available)
        )

    async def request(model, mats, limit):
        keys = menu(mats)
        if not keys:
            return "", ""
        q = prompt(mats, keys)
        payload = {
            "model": model.model,
            "messages": [{"role": "user", "content": q}],
            "temperature": 0,
            "max_tokens": 3,
            "structured_outputs": {"choice": list(keys)},
        }
        try:
            async with asyncio.timeout_at(limit):
                response = await model.client.post("chat/completions", json=payload)
                response.raise_for_status()
                choice = response.json()["choices"][0]
                key = key_of(choice["message"]["content"])
                if choice["finish_reason"] == "stop" and key in keys:
                    return key, checked(mats, [key])
        except (*MODEL_ERRORS, RuntimeError, AttributeError, IndexError, RecursionError):
            pass
        return "", ""

    class BySize:
        async def _predict_grid(self, state, limit):
            mats = matrices(state["prompt"])
            if len(mats) < 5:
                return await super()._predict_grid(state, limit)
            job = asyncio.create_task(request(self.model, mats, limit))
            try:
                value = await super()._predict_grid(state, limit)
                if value:
                    return value
                key, candidate = await job
                if key:
                    self.record14["option20"] = key
                if candidate and not rejected_equivalent(state, candidate):
                    self._grid_decision = (self.key(state), candidate)
                    self.record14["menu20"] = True
                    return candidate
                return ""
            finally:
                await finish(job)

    return _Namespace(BySize=BySize, outline=outline)


_m_menu20 = _init_menu20()
del _init_menu20


def _init_rows20():
    """Infer an output size for the last-resort row generator. No invented cells."""

    import asyncio
    import json
    import re

    blocks17 = _m_blocks17
    matrices = _m_grid14.matrices
    shape = _m_grid14.shape
    finish = _m_routing17.finish
    first_grid = _m_routing17.first_grid
    usable = _m_safety15.usable
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    grid = _m_student_agent.grid
    rejected_equivalent = _m_student_agent.rejected_equivalent

    def size_hints(mats):
        if len(mats) < 5 or len(mats) % 2 != 1:
            return set()
        sizes = [shape(m) for m in mats]
        if any(max(s) > 30 for s in sizes):
            return set()
        test = sizes[-1]
        candidates = set()
        for turn in (False, True):
            pairs = [
                (a[::-1] if turn else a, b)
                for a, b in zip(sizes[:-1:2], sizes[1:-1:2], strict=True)
            ]
            query = test[::-1] if turn else test
            for exponent in (1, 2):
                factors = set()
                for (h, w), (r, c) in pairs:
                    x, y = h**exponent, w**exponent
                    if r % x or c % y:
                        break
                    factors.add((r // x, c // y))
                else:
                    if len(factors) == 1:
                        a, b = factors.pop()
                        candidates.add((query[0] ** exponent * a, query[1] ** exponent * b))
        return {(h, w) for h, w in candidates if 1 <= h <= 30 and 1 <= w <= 30}

    async def estimate(model, mats, context):
        options = size_hints(mats)
        if len(options) == 1:
            return next(iter(options))
        shape_rule = r"(?:[1-9]|[12][0-9]|30)x(?:[1-9]|[12][0-9]|30)"

        def dims(m):
            h, w = shape(m)
            return f"{h}x{w}"

        visible = "，".join(
            dims(x) + "变成" + dims(y) for x, y in zip(mats[:-1:2], mats[1:-1:2], strict=True)
        )
        q = (
            context
            + "\n示例尺寸为"
            + visible
            + "。测试输入为"
            + dims(mats[-1])
            + "。预测输出尺寸，仅写 行数x列数。"
        )
        payload = {
            "model": model.model,
            "messages": [{"role": "user", "content": q}],
            "temperature": 0,
            "max_tokens": 9,
            "structured_outputs": {"regex": shape_rule},
        }
        resp = await model.client.post("chat/completions", json=payload)
        resp.raise_for_status()
        entry = resp.json()["choices"][0]
        val = entry["message"]["content"].strip()
        if entry["finish_reason"] == "stop" and re.fullmatch(shape_rule, val):
            return tuple(map(int, val.split("x")))
        return None

    async def complete(model, state, mats, end):
        context = blocks17.section(mats)
        if not context:
            return ""
        children = []
        try:
            async with asyncio.timeout_at(end):
                pair = await estimate(model, mats, context)
                if not pair:
                    return ""
                for a, b in blocks17.split_rows(*pair):
                    children.append(
                        asyncio.create_task(blocks17.segment(model, context, *pair, a, b))
                    )
                result = [row for part in await asyncio.gather(*children) for row in part]
                if grid(result) and shape(result) == pair:
                    text = json.dumps(result, separators=(",", ":"))
                    if not rejected_equivalent(state, text):
                        return text
        except (*MODEL_ERRORS, RuntimeError, AttributeError, IndexError, RecursionError):
            pass
        finally:
            await finish(*children)
        return ""

    class SizeBackup:
        async def answer(self, state):
            if (
                not first_grid(state)
                or len(state["prompt"]) <= 3000
                or state["remaining"] < 3
                or usable(state, self.memory.get(self.key(state)))
            ):
                return await super().answer(state)
            mats = matrices(state["prompt"])
            if len(mats) < 5 or blocks17.dimensions(mats):
                return await super().answer(state)
            end = asyncio.get_running_loop().time() + state["remaining"] - 0.36
            job = asyncio.create_task(complete(self.model, state, mats, end - 0.22))
            try:
                try:
                    async with asyncio.timeout_at(end):
                        value = await super().answer(state)
                    if value:
                        return value
                except (*MODEL_ERRORS, RuntimeError):
                    pass
                if answer := await job:
                    self.record14["rows20"] = True
                    return answer
                raise RuntimeError("缺少完整的网格答案")
            finally:
                await finish(job)

    return _Namespace(SizeBackup=SizeBackup)


_m_rows20 = _init_rows20()
del _init_rows20


def _init_final20():
    """Long-context grid client. All transformations must match every public demonstration."""

    previous = _m_final19.build
    BySize = _m_menu20.BySize
    NamedGrid = _m_names17.NamedGrid
    SizeBackup = _m_rows20.SizeBackup

    def build(rule):
        return type("GridClient", (SizeBackup, BySize, NamedGrid, previous(rule)), {})

    return _Namespace(build=build)


_m_final20 = _init_final20()
del _init_final20


def _init_final21():
    """No guessing strategy survived both development and refusal checks."""

    previous = _m_final20.build

    def build(rule):
        return previous(rule)

    return _Namespace(build=build)


_m_final21 = _init_final21()
del _init_final21


def _init_final22():
    """Attach two independently tested poem paths without composing them on the same input."""

    Recheck = _m_recheck22.Recheck
    Symbols = _m_symbols22.Symbols

    def attach(base):
        # Recheck only accepts the original fixed-width format. Alternate symbols
        # skip that path and then enter the regular reciter via Symbols.
        return type("VerseClient", (Recheck, Symbols, base), {})

    return _Namespace(attach=attach)


_m_final22 = _init_final22()
del _init_final22


def _init_final23():
    """Locked release for the single-file competition SDK."""

    previous = _m_final21.build
    attach = _m_final22.attach

    def build(rule):
        class SDKClient(attach(previous(rule))):
            async def should_help(self, state: dict) -> bool:
                return await super().should_help(state)

        return SDKClient

    return _Namespace(build=build)


_m_final23 = _init_final23()
del _init_final23
