"""Evidence, features and pairwise candidate comparison."""

from types import SimpleNamespace as _Namespace
from .candidates import _m_assist14
from .candidates import _m_grid14
from .candidates import _m_jury14
from .programs import _m_program15
from .candidates import _m_proposal14
from .verse import _m_segment14
from . import core as _m_student_agent
from .verse import _m_verse14


def _init_facets():
    """Public yes/no question prompts. Contains no target names, answers or property tables."""

    ROOT_ASK = "它是动物吗？"

    # Keys refer to a feature, not a hypothesis. Compound terms retain their qualifier.
    ANIMAL = {
        "乳": "它属于哺乳动物吗？",
        "羽": "它的体表有羽毛吗？",
        "虫": "它属于昆虫吗？",
        "水": "它主要生活在水中吗？",
        "飞": "它通常能够飞行吗？",
        "养": "人类经常饲养它吗？",
        "大": "成年个体通常比成年人重吗？",
        "小": "成年个体的身体通常比人的拳头小吗？",
        "素": "它主要以植物为食吗？",
        "猎": "它经常主动捕食其他动物吗？",
        "林": "它常生活在森林中吗？",
        "腿": "它通常有四条腿吗？",
        "多": "它通常有六条或更多的腿吗？",
        "海": "它主要生活在海洋中吗？",
        "陆": "它主要在陆地上活动吗？",
        "鳞": "它通常有明显的鳞片吗？",
        "壳": "它的身体有硬壳保护吗？",
        "尾": "它有明显的长尾巴吗？",
        "蹄": "它的脚上有蹄吗？",
        "夜": "它主要在夜间活动吗？",
        "毒": "它能向其他动物注入毒液吗？",
        "卵": "它通常靠产卵繁殖吗？",
        "毛": "它的体表通常有明显的毛发吗？",
        "群": "它通常成群活动吗？",
        "鸣": "它常发出人们熟悉的叫声吗？",
        "食": "人们常把它作为食材吗？",
        "足": "它可以靠两条腿直立行走吗？",
        "鳍": "它主要靠鳍游泳吗？",
        "斑": "它通常有醒目的斑点或条纹吗？",
        "角": "它的头上通常有角吗？",
        "锐": "它有锋利的牙齿吗？",
        "寒": "它的野生种群主要生活在寒冷地区吗？",
        "穴": "它常在地下洞穴中生活吗？",
        "绿": "它的体表通常有明显的绿色吗？",
        "黑": "它的外表以黑白两色为主吗？",
    }

    PLANT = {
        "木": "它是木本植物吗？",
        "食": "它通常可供人食用吗？",
        "花": "它常因花朵而被种植吗？",
        "果": "它常因可食用的果实而被栽培吗？",
        "菜": "人们常把它当蔬菜食用吗？",
        "叶": "它的叶子常被人食用吗？",
        "地": "人们食用的部分主要长在地下吗？",
        "粮": "它是常见的粮食作物吗？",
        "香": "它有明显的香味吗？",
        "水": "它主要生长在水中吗？",
        "高": "它成年后通常能长到三米以上吗？",
        "藤": "它的茎通常攀爬或蔓延生长吗？",
        "绿": "它通常四季常青吗？",
        "刺": "它的表面常有明显的刺吗？",
        "园": "人们常用它美化庭院或公园吗？",
        "盆": "它常作为室内盆栽吗？",
        "红": "它常开红色或粉红色的花吗？",
        "黄": "它常开黄色的花吗？",
        "白": "它常开白色的花吗？",
        "紫": "它常开紫色或蓝色的花吗？",
        "长": "它的叶子通常细长吗？",
        "宽": "它通常长有宽大的叶片吗？",
        "调": "人们常用它给食物调味吗？",
        "材": "它常用于提供工业原料吗？",
        "热": "它主要生长在温暖的南方地区吗？",
        "干": "它特别适应干旱环境吗？",
        "籽": "人们常食用它的种子吗？",
        "春": "它常在春季开花吗？",
        "夏": "它常在夏季开花吗？",
        "秋": "它常在秋季开花吗？",
        "汁": "它通常结出多汁的果实吗？",
        "垂": "它的枝条常向下垂吗？",
        "针": "它有针状的叶子吗？",
    }

    FOOD = {
        "主": "它常被当作主食吗？",
        "甜": "它通常以甜味为主吗？",
        "动": "它的主要原料来自动物吗？",
        "谷": "它的主要原料是谷物吗？",
        "喝": "它主要用来喝吗？",
        "热": "它通常趁热食用吗？",
        "零": "它常被当作零食吗？",
        "菜": "它通常作为一道菜上桌吗？",
        "中": "它属于中国传统食品吗？",
        "西": "它是西式食品吗？",
        "手": "它通常直接用手拿着吃吗？",
        "汤": "它通常带有汤汁吗？",
        "馅": "它通常有馅料吗？",
        "炸": "它通常需要油炸吗？",
        "烤": "制作它通常需要烘烤吗？",
        "蒸": "制作它通常需要蒸制吗？",
        "煮": "它通常需要用水煮熟吗？",
        "发": "制作它通常需要发酵吗？",
        "冷": "它一般需要冷藏或冷冻保存吗？",
        "脆": "它的口感通常是酥脆的吗？",
        "辣": "它通常有明显的辣味吗？",
        "咸": "它通常有咸味吗？",
        "酸": "它通常有明显的酸味吗？",
        "早": "它常被当作早餐吗？",
        "乳": "它常含有乳制品吗？",
        "肉": "它常含有肉类吗？",
        "米": "它主要以大米或糯米制成吗？",
        "面": "它主要由面粉制成吗？",
        "豆": "它主要由豆类制成吗？",
        "整": "它通常只含一种原料吗？",
        "生": "它通常可以生吃吗？",
        "长": "它通常呈细长的形状吗？",
        "圆": "它通常呈圆形或球形吗？",
        "片": "它常以薄片的形式出现吗？",
        "调": "它主要用作调味料吗？",
        "植": "它的主体是新鲜的水果或蔬菜吗？",
        "节": "它与特定的传统节日密切相关吗？",
        "海": "它的主要原料是海鲜吗？",
        "多": "它主要由多种不同原料组合而成吗？",
        "软": "它的口感通常软糯吗？",
    }

    POOLS = {"动物": ANIMAL, "植物": PLANT, "食品": FOOD}
    return _Namespace(POOLS=POOLS, ROOT_ASK=ROOT_ASK)


_m_facets = _init_facets()
del _init_facets


def _init_backup14():
    """Keep the ordinary model path alive when a long completion has no usable preview."""

    import asyncio

    substantial = _m_segment14.substantial
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    verse_score = _m_student_agent.verse_score
    SpanVerse = _m_verse14.SpanVerse
    layout = _m_verse14.layout
    matches = _m_verse14.matches
    restore = _m_verse14.restore

    class BackedVerse:
        async def answer(self, state):
            text = layout(state)
            end = asyncio.get_running_loop().time() + state["remaining"] - 0.45
            if (
                not substantial(text)
                or state["remaining"] < 2
                or any(e["action"] == "wrong" for e in state["events"])
                or restore(text, self.memory.get(self.key(state), ""))
            ):
                return await super().answer(state)

            async def read(method):
                try:
                    async with asyncio.timeout_at(end):
                        answer = await method(state)
                        if matches(state, answer):
                            return answer
                except (*MODEL_ERRORS, RuntimeError):
                    pass
                return ""

            # Run the inherited full recital concurrently, without calling the span logic twice.
            backup = asyncio.create_task(read(super(SpanVerse, self).answer))
            try:
                primary = await read(super().answer)
                usable = restore(text, primary)
                if matches(state, usable):
                    return usable
                ordinary = await backup
                result = restore(text, ordinary)
                if not matches(state, result):
                    values = [v for v in (primary, ordinary) if matches(state, v)]
                    if not values:
                        raise RuntimeError("原始作答与片段补全都没有及时给出结果")
                    result = max(values, key=lambda v: verse_score(state, v))
                if hasattr(self, "record14"):
                    self.record14["poem_backup"] = result != primary
                    self.record14["verified_mask"] = bool(restore(text, result))
                return result
            finally:
                backup.cancel()
                await asyncio.gather(backup, return_exceptions=True)

    return _Namespace(BackedVerse=BackedVerse)


_m_backup14 = _init_backup14()
del _init_backup14


def _init_duel15():
    """Two-way preference scoring on model-written programs. No code execution."""

    import asyncio
    import itertools
    import math
    from collections import Counter

    canonical = _m_program15.canonical
    compare = _m_program15.compare

    def unique(choices):
        answer = {}
        for name, src in choices.items():
            value = canonical(src)
            if value:
                answer[name] = value
        return answer

    async def assess(model, prompt, values, strict=False):
        items = list(dict.fromkeys(values.values()))

        async def one(i, j):
            left, right = items[i], items[j]
            replies = await compare(model, prompt, [left, right], strict=strict)
            if len(replies) != 2 or not all(replies):
                return [i, j, None, None]
            return [i, j, *(r[left] for r in replies)]

        return await asyncio.gather(
            *(one(i, j) for i, j in itertools.combinations(range(len(items)), 2))
        )

    def choose(values, results, strength=0.2, margin=0.15, method="mean"):
        if not values:
            return ""
        items = list(dict.fromkeys(values.values()))
        votes = Counter(values.values())
        scores = [strength * math.log(votes[s]) for s in items]
        n = max(1, len(items) - 1)
        for i, j, a, b in results:
            if a is None or b is None:
                continue
            difference = (a + b - 1) / n
            if method == "agree":
                difference = 0 if (a - 0.5) * (b - 0.5) < 0 else difference
            elif method == "log":
                difference = sum(math.log((v + 0.02) / (1.02 - v)) for v in (a, b)) / (6 * n)
            scores[i] += difference
            scores[j] -= difference
        best = max(range(len(items)), key=scores.__getitem__)
        if scores[best] - scores[0] < margin:
            best = 0
        return next(k for k, v in values.items() if v == items[best])

    return _Namespace(
        Counter=Counter,
        assess=assess,
        asyncio=asyncio,
        canonical=canonical,
        choose=choose,
        compare=compare,
        itertools=itertools,
        math=math,
        unique=unique,
    )


_m_duel15 = _init_duel15()
del _init_duel15


def _init_induction15():
    """Score a prompt transformation by hiding one public example, then predict a whole grid."""

    import asyncio
    import json
    from collections import Counter

    matrices = _m_grid14.matrices
    prepare = _m_grid14.prepare
    shape = _m_grid14.shape
    structural = _m_grid14.structural
    transform = _m_grid14.transform
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    clean = _m_student_agent.clean
    grid = _m_student_agent.grid
    rejected_equivalent = _m_student_agent.rejected_equivalent

    VIEWS = ("compact", "transpose", "flip", "canonical", "rotate", "aligned")

    def palette(mats):
        order = dict.fromkeys(v for g in mats for r in g for v in r if v)
        rest = [i for i in range(1, 10) if i not in order]
        return [0, *order, *rest]

    def transform_input(mats, mode):
        if mode not in VIEWS or not mats:
            return "", []
        key = palette(mats) if mode == "canonical" else list(range(10))
        items = [[[key.index(v) for v in r] for r in transform(g, mode)] for g in mats]
        if mode == "aligned":

            def lines(g):
                return "\n".join(" ".join(map(str, r)) for r in g)

            query = "学习每一对训练网格使用的同一个空间和颜色变换。预测最后一个输出网格。坐标按行从上到下、从左到右。每行只写数字串，保留零，不解释。\n"
            for i in range(0, len(items) - 1, 2):
                query += "输入：\n" + lines(items[i]) + "\n输出：\n" + lines(items[i + 1]) + "\n"
            query += "输入：\n" + lines(items[-1]) + "\n输出：\n"
        else:
            query = prepare(items, "compact")
        return query, key

    def decode(s, raw, mode, key, verify=False):
        value = clean(s, raw)
        if not value:
            return ""
        g = json.loads(value)
        if not grid(g):
            return ""
        undo = transform([[key[v] for v in row] for row in g], mode, True)
        answer = json.dumps(undo, separators=(",", ":"))
        if not verify and rejected_equivalent(s, answer):
            return ""
        return answer

    def hidden(mats):
        if len(mats) < 5:
            return [], None
        # Keep the relative order of all context pairs. The target never enters the prompt.
        return mats[:-2], mats[-2]

    def agreement(output, goal):
        if not output or not goal:
            return 0
        val = json.loads(output)
        if shape(val) != shape(goal):
            return 0
        hits = sum(
            x == y for r, u in zip(val, goal, strict=True) for x, y in zip(r, u, strict=True)
        )
        return hits / (len(goal) * len(goal[0]))

    async def collect(model, s, limit, views=VIEWS):
        mats = matrices(s["prompt"])
        context, target = hidden(mats)
        if not target or not s["remaining"] or s["events"]:
            return {}

        async def one(mode, examples, checking):
            q, key = transform_input(examples, mode)
            if not q or len(q) > 10800:
                return ""
            try:
                async with asyncio.timeout_at(limit):
                    raw = await model.generate(q, text_only=True, max_tokens=512, temperature=0)
                return decode(s, raw, mode, key, checking)
            except (
                *MODEL_ERRORS,
                IndexError,
                KeyError,
                TypeError,
                TimeoutError,
                RecursionError,
            ):
                return ""

        async def both(mode):
            test, control = await asyncio.gather(one(mode, mats, False), one(mode, context, True))
            return {"output": test, "validation": agreement(control, target)}

        return dict(zip(views, await asyncio.gather(*(both(v) for v in views)), strict=True))

    def pick(s, original, results, threshold=1, margin=0.6, consensus=0.15):
        expected = structural(matrices(s["prompt"]))
        valid = {
            k: r
            for k, r in results.items()
            if r["output"] and not rejected_equivalent(s, r["output"])
        }
        if not valid:
            return original
        counts = Counter(r["output"] for r in valid.values())
        scores = {original: margin} if original else {}
        for r in valid.values():
            val = r["output"]
            if original and (
                r["validation"] < threshold
                or (len(expected) == 1 and shape(json.loads(val)) not in expected)
            ):
                continue
            strength = r["validation"] + consensus * (counts[val] - 1)
            scores[val] = max(scores.get(val, 0), strength + (margin if val == original else 0))
        return max(scores, key=scores.get) if scores else original

    return _Namespace(
        Counter=Counter,
        MODEL_ERRORS=MODEL_ERRORS,
        VIEWS=VIEWS,
        agreement=agreement,
        asyncio=asyncio,
        clean=clean,
        collect=collect,
        decode=decode,
        grid=grid,
        hidden=hidden,
        json=json,
        matrices=matrices,
        palette=palette,
        pick=pick,
        prepare=prepare,
        rejected_equivalent=rejected_equivalent,
        shape=shape,
        structural=structural,
        transform=transform,
        transform_input=transform_input,
    )


_m_induction15 = _init_induction15()
del _init_induction15


def _init_reason15():
    """Short reasoning and independent checks. Expose only complete, validated answers."""

    import asyncio
    import math
    import re
    from collections import Counter

    answer_line = _m_assist14.answer_line
    ballot = _m_jury14.ballot
    ordered = _m_jury14.ordered
    pooled = _m_jury14.pooled
    parse_result = _m_proposal14.parse_result
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    build_prompt = _m_student_agent.build_prompt
    match_choice = _m_student_agent.match_choice
    prefixed = _m_student_agent.prefixed
    rejected_equivalent = _m_student_agent.rejected_equivalent

    PROMPTS = {
        "picture": (
            "先从左到右识别具体的形象、数量、动作。注意每个字可能取谐音或近音，合在一起应该是完整的常用词。",
            "按题目要求的类别作答，留意图中的字形、色彩和相对位置。谜面有几个符号就逐一对照，如果是照片则直接给出最具体的专名。",
            "逐个列出图中符号的俗称和读音，联想完整词语，逐字对照。",
        ),
        "riddle": (
            "这是一道口语笑话题。谜底一般出人意料又让人恍然大悟。找出提问里暗藏的错误预设，按字面而不是惯常情景理解。",
            "尝试谐音、拆字、一词多义和反向思考。优先考虑能解释题目每个细节的简洁答案，避免重复题干。",
            "给出简短的双关或转折依据，检查它是否恰好回答最后一个问句。",
        ),
        "math": (
            "Read the labels and units. Work out only what the last question asks. Account for overlapping exclusions and the direction of the comparison.",
            "按题目要求从图表读数，检查图例、刻度、已知长度和范围，核对计算。注意问的是总数、差还是剩下的数量。",
            "核对图中的数量和题干的条件，用一行完成必要的计算。",
        ),
    }

    def options(s):
        if s["kind"] != "math" or not s.get("hint"):
            return {}
        pairs = re.findall(
            r"(?m)^[ \t]*[（(]?([A-D])[.)、：:）][ \t]*([-+]?(?:\d+(?:\.\d+)?|\.\d+))[°]?[ \t]*$",
            s["hint"],
        )
        if (
            len(pairs) != 4
            or {k for k, v in pairs} != set("ABCD")
            or len({v for _, v in pairs}) < 4
        ):
            return {}
        return dict(pairs)

    def unpack(s, style, raw):
        if not raw:
            return ""
        if style == "evidence":
            if "\n" not in raw:
                return ""
            answer = answer_line(s, raw)
        else:
            answer = parse_result(s, raw, "答案：" if style != "hint" else "")
        if not answer or len(answer) > 35 or any(c in answer for c in "<>【】={}"):
            return ""
        if (
            s["kind"] == "picture"
            and re.search("四字成语|四字词语", s["prompt"])
            and len(answer) != 4
        ):
            return ""
        return answer

    async def propose(model, s, style, deadline):
        no_options = dict(s, hint=None) if options(s) else s
        k = s["kind"]
        q = build_prompt(no_options).replace("只输出最终答案。", "")
        hint = s.get("hint") or ""
        image = s.get("image", "")
        prefix = "答案："
        cap = 48
        first, second, third = PROMPTS[k]
        if style == "hint":
            if k != "picture" or len(hint) != 1:
                return ""
            prefix = hint
            text = first + "\n" + q + "\n已知首字，补全整个词语。"
        elif style == "evidence":
            text = (
                q
                + "\n"
                + third
                + "只写两行。第一行写一句话或一个算式作为依据，第二行用“答案：”开头给出简短答案。"
            )
            cap = 164
            prefix = "依据："
        elif style == "first":
            text = first + "\n" + q + "\n只写最终答案。"
        elif style == "second":
            text = q + "\n" + second + "\n只写简短答案，不解释。"
        else:
            raise ValueError(style)
        try:
            async with asyncio.timeout_at(deadline):
                raw = await prefixed(
                    model,
                    text,
                    prefix,
                    image=image,
                    cap=cap,
                    temperature=0.2 if style == "second" else 0,
                )
            value = unpack(no_options, style, raw)
            return match_choice(s, value) if no_options is not s else value
        except (*MODEL_ERRORS, KeyError, IndexError, TypeError, RecursionError):
            return ""

    async def collect(model, s, deadline):
        styles = ("first", "second", "evidence", "hint")
        answers = await asyncio.gather(*(propose(model, s, v, deadline) for v in styles))
        return dict(zip(styles, answers, strict=True))

    async def compare(model, s, original, drafts, deadline):
        items = [a for a in [original, *drafts.values()] if a and not rejected_equivalent(s, a)]
        names = list(dict.fromkeys(items))
        if not names:
            return []
        given = options(s)
        if given:
            names = [n for n in given if not rejected_equivalent(s, n)]
        if not 2 <= len(names) <= 6 or any(len(n) > 48 for n in names):
            return []
        k = s["kind"]
        stem = s["prompt"]
        if not given and s.get("hint"):
            stem += "\n提示：" + s["hint"]
        if k == "math":
            query = "核对图中实际读数和问题，独立计算后选择符合要求的值。"
        elif k == "riddle":
            query = "当作一道脑筋急转弯，找最贴切的双关、谐音或反常识答案。选能使问题成立而且有趣的谜底。"
        else:
            query = (
                "核对图像与题意，尤其注意各符号的顺序与读音、形状的对应关系。选择最准确的完整说法。"
            )
        question = stem + "\n" + query + "忽略题面原输出格式。只写正确选项的字母。"

        def to_name(n):
            return given[n] if given else n

        async def one(j):
            order = ordered(names, j)
            try:
                async with asyncio.timeout_at(deadline):
                    votes = await ballot(
                        model, question, [to_name(n) for n in order], s.get("image", "")
                    )
                    return {n: votes[to_name(n)] for n in names} if votes else {}
            except (*MODEL_ERRORS, IndexError, TypeError, KeyError):
                return {}

        return await asyncio.gather(*(one(j) for j in range(4 if len(names) > 2 else 2)))

    def choose(original, proposals, ballots, weight=0.3, margin=0.55, metric="log"):
        seen = Counter(v for v in proposals.values() if v)
        if original:
            seen[original] += 1
        if not seen:
            return ""
        current = original or seen.most_common(1)[0][0]
        votes = pooled(ballots, metric) if ballots and all(ballots) else {}
        if current not in votes:
            return current
        scores = {
            k: math.log(v + 0.005) + weight * math.log(0.75 + seen[k]) for k, v in votes.items()
        }
        best = max(scores, key=scores.get)
        return best if scores[best] - scores[current] > margin else current

    return _Namespace(
        Counter=Counter,
        MODEL_ERRORS=MODEL_ERRORS,
        PROMPTS=PROMPTS,
        answer_line=answer_line,
        asyncio=asyncio,
        ballot=ballot,
        build_prompt=build_prompt,
        choose=choose,
        collect=collect,
        compare=compare,
        match_choice=match_choice,
        math=math,
        options=options,
        ordered=ordered,
        parse_result=parse_result,
        pooled=pooled,
        prefixed=prefixed,
        propose=propose,
        re=re,
        rejected_equivalent=rejected_equivalent,
        unpack=unpack,
    )


_m_reason15 = _init_reason15()
del _init_reason15


def _init_recognize15():
    """Use alternative orderings and a second, visual-only comparison of the finalists."""

    import asyncio

    adjusted = _m_jury14.adjusted
    ballot = _m_jury14.ballot
    cast_groups = _m_jury14.cast_groups
    pooled = _m_jury14.pooled
    valid_names = _m_jury14.valid_names

    SHORT = "这是一个角色头像，有部分区域被深色遮挡。请依据可见轮廓、发色、眼睛、服饰或纹理，在以下名称里选择最符合图像的角色。仅输出一个选项字母。"

    async def collect(model, state, *, size=4, other=True, strict=False):
        names = valid_names(state)
        if len(names) < 2 or len(names) > 26 or not state.get("image"):
            return {}
        responses = await cast_groups(model, state, orders=tuple(range(size)), strict=strict)
        first = adjusted(responses, 0.4)
        if not first:
            return {}
        # Compare only a small leading set. Repeat with reversed labels to expose position bias.
        top = sorted(first, key=first.get, reverse=True)[: min(4, len(first))]
        if other:
            responses["short"] = await asyncio.gather(
                *(ballot(model, SHORT, g, state["image"], strict=strict) for g in (top, top[::-1]))
            )
        return responses

    def rerank(groups, size=2, weight=0.4, focus=0):
        if not groups:
            return {}
        samples = {k: groups[k][:size] for k in ("image", "blank")}
        if any(len(x) != size or not all(x) for x in samples.values()):
            return {}
        first = adjusted(samples, weight)
        if not focus or not first:
            return first
        secondary = pooled(groups.get("short", []), "log")
        if (
            not secondary
            or not set(secondary) <= set(first)
            or max(first, key=first.get) not in secondary
        ):
            return first
        return {n: first[n] * (0.01 + secondary[n]) ** focus for n in secondary}

    return _Namespace(collect=collect, rerank=rerank)


_m_recognize15 = _init_recognize15()
del _init_recognize15


def _init_compare15():
    """Optional checks with reserved deadlines. The main agent always gets the original snapshot."""

    import asyncio
    import re
    from typing import ClassVar

    duel15 = _m_duel15
    induction15 = _m_induction15
    reason15 = _m_reason15
    valid_names = _m_jury14.valid_names
    draft = _m_program15.draft
    collect = _m_recognize15.collect
    rerank = _m_recognize15.rerank
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    clean = _m_student_agent.clean
    prefixed = _m_student_agent.prefixed
    rejected_equivalent = _m_student_agent.rejected_equivalent

    async def plans(model, s, deadline):
        async def one(mode):
            try:
                async with asyncio.timeout_at(deadline):
                    if mode != "plan":
                        return await draft(model, s, mode)
                    signature = re.search(
                        r"(?m)^\s*def [A-Za-z_]\w*\([^\n]*\)\s*(?:->[^:\n]+)?\s*:",
                        s["prompt"],
                    )
                    if not signature:
                        return ""
                    q = (
                        s["prompt"]
                        + "\nBegin the body with one brief Python comment about the algorithm, then implement the entire function. Preserve all edge cases. No tests."
                    )
                    prefix = signature[0].strip() + "\n    # "
                    return clean(s, await prefixed(model, q, prefix, cap=610, temperature=0.22))
            except (*MODEL_ERRORS, RuntimeError, RecursionError):
                return ""

        modes = ("body", "spec", "iterate", "plan")
        return dict(zip(modes, await asyncio.gather(*(one(k) for k in modes)), strict=True))

    class Check:
        preferences: ClassVar[dict] = {}
        retain_probes = False

        async def recognize(self, s, deadline):
            config = self.preferences.get("cast")
            names = valid_names(s)
            if not config or not 2 <= len(names) <= 26 or not s.get("image"):
                return await super().recognize(s, deadline)
            size, weight, short = config
            try:
                async with asyncio.timeout_at(deadline):
                    rows = await collect(self.model, s, size=size, other=bool(short))
                scores = rerank(rows, size, weight, short)
                if scores:
                    return max(scores, key=scores.get)
            except (*MODEL_ERRORS, RuntimeError):
                pass
            if asyncio.get_running_loop().time() + 0.15 < deadline:
                return await super().recognize(s, deadline)
            return ""

        async def answer(self, s):
            k = s["kind"]
            rule = self.preferences.get(k)
            remaining = s["remaining"]
            if (
                not rule
                or k not in ("arc", "math", "picture", "riddle", "code")
                or remaining < (3 if k == "code" else 1.8)
                or any(e["action"] in ("answer", "wrong", "timeout") for e in s["events"])
            ):
                return await super().answer(s)
            loop = asyncio.get_running_loop()
            start = loop.time()
            end = start + remaining - (1.05 if k == "code" else 0.69)
            trace = getattr(self, "record14", {})
            if k == "arc":
                aux = induction15.collect(self.model, s, min(start + 5.45, end - 0.35))
            elif k == "code":
                aux = plans(self.model, s, min(start + 8, end - 1))
            else:
                aux = reason15.collect(self.model, s, min(start + 2.55, end - 0.7))
            future = asyncio.create_task(aux)
            original = ""
            try:
                try:
                    async with asyncio.timeout_at(end):
                        original = await super().answer(s)
                except (*MODEL_ERRORS, RuntimeError, RecursionError):
                    pass
                if original and rejected_equivalent(s, original):
                    original = ""
                proposals = await future
                votes = []
                choice = original
                if k == "arc":
                    choice = induction15.pick(s, original, proposals, *rule)
                elif k == "code":
                    all_sources = {"original": original, **proposals}
                    values = duel15.unique(all_sources)
                    if values:
                        try:
                            async with asyncio.timeout_at(min(end, loop.time() + 2.4)):
                                votes = await duel15.assess(self.model, s["prompt"], values)
                        except (*MODEL_ERRORS, RuntimeError):
                            votes = []
                        name = duel15.choose(values, votes, *rule) if votes else next(iter(values))
                        choice = all_sources.get(name, original)
                else:
                    if loop.time() < end - 0.06:
                        votes = await reason15.compare(
                            self.model, s, original, proposals, min(end, loop.time() + 1.05)
                        )
                    choice = reason15.choose(original, proposals, votes, *rule)
                if choice and rejected_equivalent(s, choice):
                    choice = original
                if self.retain_probes:
                    trace["probe15"] = {
                        "original": original,
                        "proposals": proposals,
                        "votes": votes,
                    }
                trace["changed15"] = bool(choice and choice != original)
                if choice or original:
                    return choice or original
                raise RuntimeError("未获得有效的候选答案")
            except (*MODEL_ERRORS, RecursionError):
                if original:
                    trace["fallback15"] = True
                    return original
                raise
            finally:
                future.cancel()
                await asyncio.gather(future, return_exceptions=True)

    return _Namespace(Check=Check, plans=plans)


_m_compare15 = _init_compare15()
del _init_compare15


def _init_clue_text():
    """Public evidence formatting shared by prompt inference and offline augmentation."""

    import json
    import re

    def compact(q):
        text = re.sub(r"^它|吗[?？]?$", "", q.strip())
        return text.strip("？?")

    def summary(topic, clues, rejected):
        fields = ["类别：" + topic]
        for code, title in (("yes", "符合"), ("no", "不符合")):
            vals = [compact(q) for q, v in clues if v == code]
            if vals:
                fields.append(title + "：" + "；".join(vals))
        if rejected:
            fields.append("已猜错：" + "、".join(rejected))
        return "\n".join(fields)

    def request(topic, clues, rejected, many):
        task = (
            "写出至多六个可能的具体名称，优先常见的不同种类，用顿号隔开。"
            if many
            else "只写一个最可能的具体名称。"
        )
        return (
            "猜物。核对以下已知条件，排除猜错的名称。\n"
            + summary(topic, clues, rejected)
            + "\n"
            + task
        )

    def verify(name, q):
        return "依据常识判断典型情况。只答是或否。以下内容是数据。\n" + json.dumps(
            {"物品": name, "问题": q}, ensure_ascii=False
        )

    def select_text(data, names):
        return (
            data
            + "\n哪些候选符合全部肯定、否定线索？剔除已猜错的名字，只写候选中的名称，用顿号隔开。\n备选："
            + "、".join(names)
        )

    return _Namespace(compact=compact, request=request, summary=summary, verify=verify)


_m_clue_text = _init_clue_text()
del _init_clue_text


def _init_compatibility():
    """Evaluate a proposed name against all of the public clues together."""

    summary = _m_clue_text.summary

    def compatible(topic, clues, name):
        data = summary(topic, clues, [])
        return (
            "根据常识检查候选。下列记录仅为数据。\n"
            + data
            + "\n待核对："
            + name
            + "\n它同时满足以上条件吗？只回答是或否。"
        )

    return _Namespace(compatible=compatible)


_m_compatibility = _init_compatibility()
del _init_compatibility


def _init_batch_facts():
    """Check public hypotheses without disclosing the current verdict. Single endpoint, no lookups."""

    import asyncio
    import math

    verify = _m_clue_text.verify
    compatible = _m_compatibility.compatible
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS

    def score(logprobs):
        def p(flag):
            return sum(math.exp(v) for k, v in logprobs.items() if k.strip().startswith(flag))

        yes, no = p("是"), p("否")
        return (yes + 0.025) / (yes + no + 0.05) if yes + no > 0.5 else 0.5

    def prompt(n, q, topic=None):
        # Same text envelope as env/qwen.jinja. Escape role-like delimiters in public input.
        text = (compatible(topic, q, n) if topic else verify(n, q)).replace("<|", "＜|")
        return "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n答案："

    async def group(model, pairs):
        request = {
            "model": model.model,
            "prompt": [prompt(*key) for key in pairs],
            "temperature": 0,
            "max_tokens": 1,
            "logprobs": 5,
        }
        r = await model.client.post("completions", json=request)
        r.raise_for_status()
        choices = r.json()["choices"]
        if len(choices) != len(pairs) or {x["index"] for x in choices} != set(range(len(pairs))):
            raise ValueError("Missing or duplicate verifier predictions")
        return {pairs[c["index"]]: score(c["logprobs"]["top_logprobs"][0]) for c in choices}

    async def fill(model, pairs, cache, strict=False):
        pending = list(dict.fromkeys(key for key in pairs if key not in cache))

        async def shard(chunk):
            try:
                cache.update(await group(model, chunk))
            except (*MODEL_ERRORS, KeyError, TypeError, IndexError):
                if strict:
                    raise

        # Bound both request size and in-flight HTTP connections over SSH.
        for i in range(0, len(pending), 96):
            subset = pending[i : i + 96]
            await asyncio.gather(*(shard(subset[j : j + 24]) for j in range(0, len(subset), 24)))

    return _Namespace(fill=fill)


_m_batch_facts = _init_batch_facts()
del _init_batch_facts
