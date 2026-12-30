"""Task-aware retries and model selection."""

from types import SimpleNamespace as _Namespace
from .candidates import _m_assist14
from .evidence import _m_backup14
from .evidence import _m_compare15
from .verse import _m_continuation15
from .preview import _m_counter15
from .evidence import _m_duel15
from .preview import _m_extra15
from .verse import _m_format15
from .candidates import _m_grid14
from .candidates import _m_jury14
from .preview import _m_pattern15
from .candidates import _m_proposal14
from .evidence import _m_reason15
from .review import _m_safety15
from .verse import _m_segment14
from .preview import _m_sprint14
from . import core as _m_student_agent
from .preview import _m_timing14
from .turns import _m_trail_agent
from .verse import _m_verse14
from .preview import _m_wide15


def _init_math_guard():
    """Reserve a short model answer if the ordinary math path is slow."""

    import asyncio

    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    clean = _m_student_agent.clean
    formatted = _m_student_agent.formatted
    match_choice = _m_student_agent.match_choice
    rejected_equivalent = _m_student_agent.rejected_equivalent

    def usable(s, v):
        x = clean(s, v) if v else ""
        return x if x and not rejected_equivalent(s, x) else ""

    class ReserveMath:
        """Mixin preserving the primary reasoning and review path on completed answers."""

        async def reset(self):
            await super().reset()
            self._safety = {}
            self.used_reserve = False

        async def _short(self, state, deadline, delay=0):
            try:
                async with asyncio.timeout_at(deadline):
                    if delay:
                        await asyncio.sleep(delay)
                    view = await self.wire(state, deadline)
                    answer = await formatted(self.model, view, deadline)
                    if usable(state, answer):
                        self._safety = {self.key(state): answer}
            except MODEL_ERRORS:
                return

        def _ready(self, state, include_draft=True):
            original = dict(state, events=[], hint=None)
            for bank in (
                [self.memory, getattr(self, "_safety", {})]
                if include_draft
                else [getattr(self, "_safety", {})]
            ):
                direct = usable(state, bank.get(self.key(state), ""))
                if direct:
                    return direct
                draft = bank.get(self.key(original), "")
                if not draft:
                    continue
                if state.get("hint"):
                    if rejected_equivalent(dict(state, hint=None), draft):
                        continue
                    draft = match_choice(state, draft)
                x = usable(state, draft)
                if x:
                    return x
            return ""

        async def on_preview(self, state):
            if state["kind"] != "math" or state["remaining"] < 0.9:
                return await super().on_preview(state)
            self._safety = {}
            end = asyncio.get_running_loop().time() + state["remaining"] - 0.35
            task = asyncio.create_task(self._short(state, end, 0.5))
            try:
                await super().on_preview(state)
                if not usable(state, self.memory.get(self.key(state), "")):
                    await task
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        async def answer(self, state):
            if state["kind"] != "math":
                return await super().answer(state)
            self.used_reserve = False
            end = asyncio.get_running_loop().time() + max(0, state["remaining"] - 0.48)
            # If preview produced only the structured backup, allow a full first retry
            # and a short repair. Leave the last seconds free for returning the answer.
            if not self.memory.get(self.key(state)) and self._ready(state, include_draft=False):
                end = min(end, asyncio.get_running_loop().time() + 5.5)
            task = None
            if not self._ready(state) and state["remaining"] > 0.85:
                task = asyncio.create_task(self._short(state, end - 0.12))
            try:
                try:
                    async with asyncio.timeout_at(end):
                        result = usable(state, await super().answer(state))
                    if result:
                        return result
                except (*MODEL_ERRORS, RuntimeError):
                    pass
                if task:
                    await task
                backup = self._ready(state)
                if backup:
                    self.used_reserve = True
                    return backup
                raise RuntimeError("没有可用的数值或备选项")
            finally:
                if task:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    return _Namespace(ReserveMath=ReserveMath)


_m_math_guard = _init_math_guard()
del _init_math_guard


def _init_retry14():
    """On a public miss, try a different rendering without placing submitted code into a prompt."""

    import asyncio

    bounded = _m_assist14.bounded
    finish = _m_segment14.finish
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    rejected_equivalent = _m_student_agent.rejected_equivalent
    GAP = _m_verse14.GAP
    layout = _m_verse14.layout

    class NextAttempt:
        async def answer(self, s):
            kind = s["kind"]
            previous = any(e["action"] == "wrong" for e in s["events"])
            if (
                not previous
                or s.get("hint")
                or kind not in ("poem", "code", "math", "arc")
                or s["remaining"] < 2.0
            ):
                return await super().answer(s)
            initial = dict(s, events=[], turn=1)
            text = layout(s)
            end = asyncio.get_running_loop().time() + s["remaining"] - 0.58
            prepared = self.memory.get(self.key(initial))
            if prepared and not rejected_equivalent(s, prepared):
                return await super().answer(s)

            async def alternative():
                if kind == "poem":
                    if not text:
                        return ""
                    return await finish(
                        self.model, initial, text, text[: text.index(GAP)], True, end
                    )
                styles = {
                    "code": ("direct", "simple"),
                    "math": ("note", "guard"),
                    "arc": ("transpose", "shape"),
                }[kind]
                guesses = await asyncio.gather(
                    *(bounded(self.model, initial, k, end) for k in styles)
                )
                return next((g for g in guesses if g and not rejected_equivalent(s, g)), "")

            async def ordinary():
                try:
                    async with asyncio.timeout_at(end):
                        return await super(NextAttempt, self).answer(s)
                except (*MODEL_ERRORS, RuntimeError):
                    return ""

            option = asyncio.create_task(alternative())
            other = asyncio.create_task(ordinary())
            try:
                for task in (option, other):
                    answer = await task
                    if answer and not rejected_equivalent(s, answer):
                        if hasattr(self, "record14"):
                            self.record14["retry"] = task is option
                        return answer
                raise RuntimeError("没有得到与已判错提交不同的答案")
            finally:
                option.cancel()
                other.cancel()
                await asyncio.gather(option, other, return_exceptions=True)

    return _Namespace(NextAttempt=NextAttempt)


_m_retry14 = _init_retry14()
del _init_retry14


def _init_round14():
    """Single endpoint rehearsals. Individual changes stay switchable for matched comparisons."""

    import asyncio

    bounded = _m_assist14.bounded
    adjusted = _m_jury14.adjusted
    cast_groups = _m_jury14.cast_groups
    panel = _m_jury14.panel
    pooled = _m_jury14.pooled
    valid_names = _m_jury14.valid_names
    ReserveMath = _m_math_guard.ReserveMath
    distinct = _m_proposal14.distinct
    NextAttempt = _m_retry14.NextAttempt
    SegmentVerse = _m_segment14.SegmentVerse
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    rejected_equivalent = _m_student_agent.rejected_equivalent
    Patient = _m_timing14.Patient
    Trail = _m_trail_agent.Trail
    SpanVerse = _m_verse14.SpanVerse

    async def choose(model, s, answers, initial, limit):
        distinct_answers = distinct(s["kind"], [initial, *answers])
        if not distinct_answers or len(distinct_answers) == 1:
            return initial or next(iter(distinct_answers), "")
        if len(distinct_answers) > 6 or sum(map(len, distinct_answers)) > 6200:
            return initial or distinct_answers[0]
        try:
            async with asyncio.timeout_at(limit):
                votes = await panel(model, s, distinct_answers)
        except TimeoutError:
            return initial or distinct_answers[0]
        if len(votes) == 2 and all(votes):
            score = pooled(votes, "log")
            if score:
                best = max(score, key=score.get)
                if score[best] > 0.70 and not rejected_equivalent(s, best):
                    return best
        return initial or distinct_answers[0]

    def left(s, start):
        return dict(s, remaining=max(0, s["remaining"] - asyncio.get_running_loop().time() + start))

    class Review:
        enabled = frozenset()

        async def reset(self):
            await super().reset()
            self.record14 = {}

        async def on_preview(self, s):
            if s["kind"] == "code" and "code" in self.enabled and not s["events"]:
                # Generate once during preview. Keep the original retry path intact.
                start = asyncio.get_running_loop().time()
                t = start + max(0, s["remaining"] - 0.3)
                guess = await bounded(self.model, s, "direct", t)
                if guess:
                    self.memory[self.key(s)] = guess
                    return
                s = left(s, start)
                if s["remaining"] < 0.5:
                    return
            return await super().on_preview(s)

        async def recognize(self, s, deadline):
            names = valid_names(s)
            if len(names) == 1:
                return names[0]
            if len(names) < 2 or len(names) > 26 or not s.get("image"):
                return ""
            try:
                async with asyncio.timeout_at(deadline):
                    ballots = await cast_groups(self.model, s)
                scores = adjusted(ballots, 0.4)
                if scores and len(ballots["image"]) == 2 and all(ballots["image"]):
                    return max(scores, key=scores.get)
            except (*MODEL_ERRORS, KeyError, ValueError):
                pass
            return ""

        async def review(self, s, start):
            kind = s["kind"]
            stop = start + s["remaining"] - 0.57
            styles = (
                ("native", "transpose", "hint", "shape")
                if kind == "arc"
                else ("direct", "guard", "note", "reduce")
            )
            cap = min(stop - 0.75, start + (5.5 if kind == "arc" else 2.6))
            jobs = [asyncio.create_task(bounded(self.model, s, style, cap)) for style in styles]
            try:
                try:
                    async with asyncio.timeout_at(stop):
                        initial = await super().answer(s)
                except (*MODEL_ERRORS, RuntimeError):
                    initial = ""
                others = await asyncio.gather(*jobs)
                deadline = min(stop, asyncio.get_running_loop().time() + 1.1)
                chosen = await choose(self.model, s, others, initial, deadline)
                self.record14.update(
                    review=bool(chosen and initial != chosen),
                    valid=sum(bool(v) for v in others),
                )
                if not chosen:
                    raise RuntimeError("限时内没有得到可提交结果")
                return chosen
            finally:
                for task in jobs:
                    task.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)

        async def answer(self, s):
            k = s["kind"]
            if k not in self.enabled or s["remaining"] < 1.2:
                return await super().answer(s)
            start = asyncio.get_running_loop().time()
            if k == "cast":
                answer = await self.recognize(s, start + min(2.45, s["remaining"] - 0.85))
                if answer and not rejected_equivalent(s, answer):
                    self.record14.update(choice=True)
                    return answer
            elif s["events"]:
                return await super().answer(s)
            elif k in ("code", "riddle"):
                if k == "code" and (prior := self.memory.get(self.key(s))):
                    return prior
                spare = 3.5 if k == "code" else 1.25
                deadline = start + min(9.0 if k == "code" else 1.6, s["remaining"] - spare)
                answer = await bounded(self.model, s, "direct", deadline)
                if answer:
                    self.record14.update(direct=True)
                    return answer
            elif k in ("arc", "math", "picture"):
                return await self.review(s, start)
            return await super().answer(left(s, start))

    return _Namespace(Review=Review)


_m_round14 = _init_round14()
del _init_round14


def _init_practice14():
    """Opt-in R14 client. One endpoint for the whole match."""

    import asyncio

    BackedVerse = _m_backup14.BackedVerse
    ReserveMath = _m_math_guard.ReserveMath
    NextAttempt = _m_retry14.NextAttempt
    Review = _m_round14.Review
    Sprint = _m_sprint14.Sprint
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    clean = _m_student_agent.clean
    rejected_equivalent = _m_student_agent.rejected_equivalent
    Patient = _m_timing14.Patient
    SpanVerse = _m_verse14.SpanVerse

    STRATEGIES = {"practice": Sprint, "arena": Sprint, "course": Patient}
    REVIEW = frozenset(("arc", "cast", "math", "riddle"))

    class SelectedRetries(NextAttempt):
        async def answer(self, state):
            if state["kind"] == "arc":
                # Keep the inherited ARC retry. Extra alternatives cost time on large grids.
                return await super(NextAttempt, self).answer(state)
            start = asyncio.get_running_loop().time()
            try:
                return await super().answer(state)
            except RuntimeError:
                if state["kind"] != "code" or not any(
                    e["action"] == "wrong" for e in state["events"]
                ):
                    raise
                # When all candidates duplicate a rejected implementation, try a different form.
                # Only the original problem statement is provided, never the rejected source.
                end = start + state["remaining"] - 0.65
                for instruction in (
                    "Prefer explicit loops, intermediate variables and a final return statement.",
                    "Use concise standard library operations where appropriate.",
                ):
                    cutoff = min(end, asyncio.get_running_loop().time() + 3.7)
                    if cutoff - asyncio.get_running_loop().time() < 0.25:
                        break
                    try:
                        async with asyncio.timeout_at(cutoff):
                            raw = await self.model.generate(
                                instruction
                                + " Write another general Python implementation. Return only complete source.\n"
                                + state["prompt"],
                                text_only=True,
                                max_tokens=450,
                                temperature=0.42,
                            )
                        alt = clean(state, raw)
                        if alt and not rejected_equivalent(state, alt):
                            self.record14["redraw"] = True
                            return alt
                    except MODEL_ERRORS:
                        pass
                raise

    def build(rule):
        return type(
            "PracticeClient",
            (
                SelectedRetries,
                BackedVerse,
                Review,
                SpanVerse,
                ReserveMath,
                STRATEGIES[rule],
            ),
            {"enabled": REVIEW},
        )

    return _Namespace(REVIEW=REVIEW, SelectedRetries=SelectedRetries)


_m_practice14 = _init_practice14()
del _init_practice14


def _init_client15():
    """Single endpoint for either scoring rule. Only the public snapshot reaches the agent."""

    BackedVerse = _m_backup14.BackedVerse
    Check = _m_compare15.Check
    ContinueVerse = _m_continuation15.ContinueVerse
    Curved = _m_counter15.Curved
    Early = _m_counter15.Early
    Guided = _m_counter15.Guided
    Plural = _m_counter15.Plural
    Prudent = _m_counter15.Prudent
    Saver = _m_counter15.Saver
    Extra = _m_extra15.Extra
    Formatted = _m_format15.Formatted
    ReserveMath = _m_math_guard.ReserveMath
    REVIEW = _m_practice14.REVIEW
    SelectedRetries = _m_practice14.SelectedRetries
    Review = _m_round14.Review
    Sprint = _m_sprint14.Sprint
    Patient = _m_timing14.Patient
    SpanVerse = _m_verse14.SpanVerse
    Broad = _m_wide15.Broad
    Cautious = _m_wide15.Cautious

    GUESS = {
        "arena": {
            "sprint": Sprint,
            "early": Early,
            "broad": Broad,
            "curved": Curved,
            "plural": Plural,
        },
        "course": {
            "patient": Patient,
            "saver": Saver,
            "guided": Guided,
            "cautious": Cautious,
            "prudent": Prudent,
        },
    }
    CHECKS = {
        "picture": (0.3, 0.55, "log"),
        "math": (0.3, 0.05, "log"),
        "code": (0.5, 0.35, "log"),
    }
    EXTRA = {"arc": (1, 0, 0.35)}

    def make(rule, strategy, verse, active):
        helpers = []
        if verse == "format":
            helpers.append(Formatted)
        elif verse == "resume":
            helpers.append(ContinueVerse)
        elif verse != "initial":
            raise ValueError("Unknown recitation strategy")
        if rule == "practice":
            rule = "arena"
        core = GUESS[rule][strategy]
        return type(
            "TournamentClient",
            (
                Check,
                Extra,
                *helpers,
                SelectedRetries,
                BackedVerse,
                Review,
                SpanVerse,
                ReserveMath,
                core,
            ),
            {
                "enabled": REVIEW,
                "preferences": {k: v for k, v in CHECKS.items() if k in active},
                "completion_rules": {k: v for k, v in EXTRA.items() if k in active},
            },
        )

    return _Namespace(make=make)


_m_client15 = _init_client15()
del _init_client15


def _init_recover15():
    """Fresh alternatives after the referee has rejected an answer. Do not quote rejected programs."""

    import asyncio
    from typing import ClassVar

    duel15 = _m_duel15
    pattern15 = _m_pattern15
    reason15 = _m_reason15
    plans = _m_compare15.plans
    guarded = _m_format15.guarded
    matrices = _m_grid14.matrices
    predict = _m_grid14.predict
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    rejected_equivalent = _m_student_agent.rejected_equivalent
    GAP = _m_verse14.GAP
    layout = _m_verse14.layout

    async def grid_attempts(model, initial, end):
        mats = matrices(initial["prompt"])
        if not mats:
            return []

        async def option(view):
            try:
                async with asyncio.timeout_at(end):
                    return await predict(model, initial, mats, view)
            except MODEL_ERRORS:
                return ""

        raw, one, two = await asyncio.gather(
            pattern15.sample(model, initial, end), option("colors"), option("flip")
        )
        return raw + [{"answer": val, "confidence": 0.5} for val in (one, two) if val]

    class SecondChance:
        retry_tasks: ClassVar[frozenset] = frozenset()

        async def answer(self, state):
            k = state["kind"]
            if (
                k not in self.retry_tasks
                or state.get("hint")
                or not any(e["action"] == "wrong" for e in state["events"])
                or state["remaining"] < 2.2
            ):
                return await super().answer(state)
            loop = asyncio.get_running_loop()
            start = loop.time()
            until = start + state["remaining"] - 0.61
            initial = dict(state, events=[], turn=1)

            def safe(val):
                return bool(val and not rejected_equivalent(state, val))

            async def alternatives():
                if k == "code":
                    return await plans(self.model, initial, min(until - 0.65, start + 9))
                if k == "arc":
                    return await grid_attempts(self.model, initial, min(until - 0.55, start + 5.2))
                if k == "math":
                    return await reason15.collect(
                        self.model, initial, min(until - 0.55, start + 2.7)
                    )
                text = layout(initial)
                if text and GAP in text:
                    return await guarded(self.model, initial, text, text[: text.index(GAP)], until)
                return ""

            task = asyncio.create_task(alternatives())
            original = ""
            try:
                try:
                    async with asyncio.timeout_at(until):
                        original = await super().answer(state)
                except (*MODEL_ERRORS, RuntimeError, RecursionError):
                    pass
                if not safe(original):
                    original = ""
                other = await task
                selected = original
                if k == "code":
                    sources = {
                        "original": original,
                        **{n: v for n, v in other.items() if safe(v)},
                    }
                    programs = duel15.unique(sources)
                    if programs:
                        selected = sources[next(iter(programs))]
                        if len(programs) > 1 and loop.time() + 0.1 < until:
                            try:
                                async with asyncio.timeout_at(min(until, loop.time() + 2.1)):
                                    votes = await duel15.assess(
                                        self.model, initial["prompt"], programs
                                    )
                                name = duel15.choose(programs, votes, 0.5, 0.35, "log")
                                selected = sources[name]
                            except MODEL_ERRORS:
                                pass
                elif k == "math":
                    allowed = {key: v for key, v in other.items() if safe(v)}
                    votes = await reason15.compare(
                        self.model,
                        initial,
                        original,
                        allowed,
                        min(until, loop.time() + 1.0),
                    )
                    selected = reason15.choose(original, allowed, votes, 0.3, 0.05, "log")
                elif k == "arc":
                    valid = [x for x in other if safe(x["answer"])]
                    votes = await pattern15.vote(
                        self.model, initial, original, valid, min(until, loop.time() + 0.85)
                    )
                    selected = pattern15.choose(state, original, valid, votes, 1, 0, 0.35)
                    if not selected and valid:
                        selected = valid[0]["answer"]
                elif safe(other):
                    selected = other
                if safe(selected):
                    self.record14["recovery"] = selected != original
                    return selected
                if original:
                    return original
                raise RuntimeError("在预算内没有新的合法答案")
            except (*MODEL_ERRORS, RecursionError):
                if original:
                    return original
                raise
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    return _Namespace(SecondChance=SecondChance)


_m_recover15 = _init_recover15()
del _init_recover15


def _init_selection15():
    """R15 timed agent. Keep one model connection and in-memory per-question state."""

    import os

    make = _m_client15.make
    SecondChance = _m_recover15.SecondChance
    CompletedPreview = _m_safety15.CompletedPreview

    ROUTES = {"arena": "early", "course": "saver"}
    TASKS = frozenset(["arc", "code", "picture"])
    RETRIES = frozenset(["code"])

    def build(rule):
        mode = "arena" if rule == "practice" else rule
        if mode not in ROUTES:
            raise ValueError("Invalid scoring rule")
        verse = os.environ.get("LMFS_VERSE", "initial")
        if verse not in ("initial", "format"):
            raise ValueError("LMFS_VERSE must be initial or format")
        core = make(mode, ROUTES[mode], verse, TASKS)
        return type(
            "SelectedClient",
            (CompletedPreview, SecondChance, core),
            {"retry_tasks": RETRIES},
        )

    return _Namespace(
        CompletedPreview=CompletedPreview,
        RETRIES=RETRIES,
        ROUTES=ROUTES,
        SecondChance=SecondChance,
        TASKS=TASKS,
        build=build,
        make=make,
        os=os,
    )


_m_selection15 = _init_selection15()
del _init_selection15


def _init_shield15():
    """Protect the original grid budget when the preview did not produce a complete matrix."""

    import os

    selection15 = _m_selection15
    Extra = _m_extra15.Extra
    usable = _m_safety15.usable

    class GridBudget:
        async def answer(self, state):
            if (
                state["kind"] == "arc"
                and state["turn"] == 1
                and not state["events"]
                and not state.get("hint")
                and not usable(state, self.memory.get(self.key(state)))
            ):
                # Neither a retry nor a draft-backed review is active. Skip the
                # optional completion requests and keep R14's full original budget.
                if hasattr(self, "record14"):
                    self.record14["grid_budget"] = True
                return await super(Extra, self).answer(state)
            return await super().answer(state)

    def build(rule):
        return type("ProtectedClient", (GridBudget, selection15.build(rule)), {})

    return _Namespace(
        Extra=Extra,
        GridBudget=GridBudget,
        build=build,
        os=os,
        selection15=selection15,
        usable=usable,
    )


_m_shield15 = _init_shield15()
del _init_shield15


def _init_numeric15():
    """Recreate a missing numeric draft on an interrupted help turn, within the answer budget."""

    import asyncio

    shield15 = _m_shield15
    MODEL_ERRORS = _m_student_agent.MODEL_ERRORS
    match_choice = _m_student_agent.match_choice

    class NumberBeforeChoice:
        async def answer(self, s):
            if (
                s["kind"] != "math"
                or s["turn"] != 1
                or not s.get("hint")
                or any(e["action"] != "help" for e in s["events"])
                or s["remaining"] < 3.0
            ):
                return await super().answer(s)
            before = dict(s, hint=None, events=[])
            if self.memory.get(self.key(before)) or self.memory.get(self.key(s)):
                return await super().answer(s)
            loop = asyncio.get_running_loop()
            start = loop.time()
            cap = min(1.55, s["remaining"] - 2.2)
            try:
                async with asyncio.timeout_at(start + cap):
                    number = await self.infer(before, cap)
                letter = match_choice(s, number)
                if letter:
                    if hasattr(self, "record14"):
                        self.record14["numeric_repair"] = True
                    return letter
            except (*MODEL_ERRORS, RuntimeError):
                pass
            return await super().answer(
                dict(s, remaining=max(0, s["remaining"] - (loop.time() - start)))
            )

    def build(rule):
        return type("CompetitionClient", (NumberBeforeChoice, shield15.build(rule)), {})

    return _Namespace(NumberBeforeChoice=NumberBeforeChoice)


_m_numeric15 = _init_numeric15()
del _init_numeric15


def _init_final15():
    """Single-endpoint competition client. Keep the established guessing policy for each rule."""

    import os

    make = _m_client15.make
    NumberBeforeChoice = _m_numeric15.NumberBeforeChoice
    SecondChance = _m_recover15.SecondChance
    CompletedPreview = _m_safety15.CompletedPreview
    RETRIES = _m_selection15.RETRIES
    TASKS = _m_selection15.TASKS
    GridBudget = _m_shield15.GridBudget

    ROUTES = {"arena": "sprint", "course": "patient"}

    def build(rule):
        mode = "arena" if rule == "practice" else rule
        if mode not in ROUTES:
            raise ValueError("Invalid scoring rule")
        verse = os.environ.get("LMFS_VERSE", "initial")
        if verse not in ("initial", "format"):
            raise ValueError("LMFS_VERSE must be initial or format")
        core = make(mode, ROUTES[mode], verse, TASKS)
        return type(
            "FinalClient",
            (NumberBeforeChoice, GridBudget, CompletedPreview, SecondChance, core),
            {"retry_tasks": RETRIES},
        )

    return _Namespace(build=build)


_m_final15 = _init_final15()
del _init_final15
