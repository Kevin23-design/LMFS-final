"""Per-game public hint policy for idioms and math."""

import asyncio
import re
import httpx
from decimal import Decimal


def eligible69(state):
    kind = state["kind"]
    return kind == "math" or (kind == "picture" and "成语" in state["prompt"])


def emoji69(state):
    return (
        state["kind"] == "picture"
        and "成语" in state["prompt"]
        and re.search(r"表情|emoji", state["prompt"], re.I) is not None
    )


def normalize69(kind, value):
    text = str(value or "").strip().strip("。")
    if kind == "math":
        if re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)°?", text):
            return Decimal(text.rstrip("°"))
    elif re.fullmatch(r"[一-鿿]{4}", text):
        return text
    return None


class PublicHelp69:
    """One SDK instance per game. reset() only clears question-local evidence."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._spent69 = 0
        self._asked69 = set()
        self._votes69 = ()

    async def reset(self):
        self._votes69 = ()
        await super().reset()

    def _available69(self, s):
        team = s.get("team")
        used = (s.get("used") or {}).get(team)
        if not self.help_if_free or team not in ("A", "B") or type(used) is not int or used < 0:
            return False
        # Preserve local reservations across question resets and stale snapshots.
        # A fresh connection reconstructs the floor from the judge's cumulative count.
        self._spent69 = max(self._spent69, used)
        limit = 1 if s["kind"] == "picture" else 2
        return (
            eligible69(s)
            and self._spent69 < limit
            and s["number"] not in self._asked69
            and not s.get("hint")
            and not s.get("inherited")
            and not any(e.get("action") == "help" for e in s["events"])
        )

    async def on_preview(self, state):
        self._votes69 = ()
        deadline = asyncio.get_running_loop().time() + state["remaining"] - 0.45
        await super().on_preview(state)
        if not self._available69(state) or emoji69(state):
            return
        kind = state["kind"]
        first = normalize69(kind, self.memory.get(self.key(state)))
        second = None
        # No check on the buzz or answer path. Never let a late check hold the buzzer.
        loop = asyncio.get_running_loop()
        if first is not None and deadline - loop.time() > 0.35:
            instruction = (
                "独立重读图中条件，核实所求和单位，代回检查。只输出最终十进制数值。"
                if kind == "math"
                else "逐一辨认画面元素，核对谐音和顺序，只输出一个完整四字成语。"
            )
            # Use the original model as a second reader for the math LoRA.
            model = self.model
            try:
                async with asyncio.timeout_at(min(deadline, loop.time() + 1.6)):
                    view = await self.wire(state, deadline)
                    text = await model.generate(
                        state["prompt"] + "\n" + instruction,
                        image=view.get("image", ""),
                        max_tokens=32,
                        temperature=0.0,
                    )
                    second = normalize69(kind, text)
            except (TimeoutError, ValueError, RuntimeError, OSError, httpx.HTTPError):
                pass
        self._votes69 = (state["number"], first, second)

    async def should_help(self, state):
        if (
            state.get("phase") != "answer"
            or state.get("active") != state.get("team")
            or not self._available69(state)
        ):
            return False
        n = state["number"]
        _, first, second = (
            self._votes69 if self._votes69 and self._votes69[0] == n else (n, None, None)
        )
        rebound = state["turn"] > 1
        # A missed first attempt gives the opponent the hint plus our rejected answer.
        # On the final attempt there is no such handoff.
        stem = state["prompt"].partition("\n")[0]
        image_only = (
            state["kind"] == "math"
            and bool(state.get("image"))
            and not re.search(r"\d", stem)
            and len(stem.strip()) <= 48
        )
        # In the course plan, slots 9 and 10 are the last eligible questions.
        spare = n in (9, 10) and 2 - self._spent69 >= 11 - n
        if (
            not rebound
            and not emoji69(state)
            and first is not None
            and first == second
            and not (image_only and spare)
        ):
            print("R69 agree", n, state["kind"], flush=True)
            return False
        self._asked69.add(n)
        self._spent69 += 1
        reason = (
            "rebound"
            if rebound
            else "emoji"
            if emoji69(state)
            else "missing"
            if first is None or second is None
            else "disagree"
            if first != second
            else "image-only"
        )
        print("R69 help", n, state["kind"], reason, self._spent69, flush=True)
        return True

    async def answer(self, state):
        if state["kind"] == "math" and state.get("hint") and state["turn"] > 1:
            # An opponent may have missed a numeric answer *before* we asked.
            # Express that rejected value in the current option space for R61.
            events = []
            for event in state["events"]:
                if event["action"] == "answer":
                    letter = self.choice69(state, str(event.get("value", "")).strip())
                    if letter:
                        event = dict(event, value=letter)
                events.append(event)
            state = dict(state, events=events)
        return await super().answer(state)
