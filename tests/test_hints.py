"""Policy invariants with no network or model inference."""

import asyncio

from agent.hints import PublicHelp69


class Stub:
    def __init__(self, help_if_free=True):
        self.help_if_free = help_if_free

    async def reset(self):
        pass

    async def answer(self, s):
        return s["events"][0]["value"]


class Agent(PublicHelp69, Stub):
    def choice69(self, s, text):
        return "B" if text == "10" else ""


def state(n, kind, used=0, **updates):
    s = dict(
        number=n,
        kind=kind,
        team="B",
        active="B",
        used={"A": 2, "B": used},
        events=[],
        hint=None,
        inherited=None,
        turn=1,
        phase="answer",
        remaining=9.9,
        prompt="请看图猜一个四字中文成语",
    )
    return dict(s, **updates)


def ask(agent, *args, **kwargs):
    return asyncio.run(agent.should_help(state(*args, **kwargs)))


def test_eligibility():
    for k in ("code", "poem", "cast", "object", "arc", "riddle"):
        assert not ask(Agent(), 4, k)
    assert not ask(Agent(), 3, "picture", prompt="猜地标")
    for args in (
        dict(used=2),
        dict(used=4),
        dict(hint="A. 2"),
        dict(active="A"),
        dict(inherited="B"),
        dict(phase="preview"),
        dict(events=[dict(action="help")]),
    ):
        assert not ask(Agent(), 9, "math", **args)
    assert not ask(Agent(False), 9, "math")


def test_global_limit():
    agent = Agent()
    assert ask(agent, 3, "picture")
    assert not ask(agent, 3, "picture")
    asyncio.run(agent.reset())
    assert not ask(agent, 4, "picture", 1)
    assert ask(agent, 9, "math", 1)
    asyncio.run(agent.reset())
    assert not ask(agent, 10, "math", 0, turn=2)
    assert not ask(Agent(), 10, "math", 2, turn=2)


def test_confidence_and_rebound():
    a = Agent()
    a._votes69 = (9, 0, 0)
    assert not ask(a, 9, "math")
    assert ask(a, 9, "math", turn=2)
    a._votes69 = (10, 1, 2)
    assert ask(a, 10, "math", 1)
    s = state(10, "math", turn=2, hint="B. 10", events=[dict(action="answer", value="10")])
    assert asyncio.run(a.answer(s)) == "B"
    assert s["events"][0]["value"] == "10"


def test_short_math_and_reserved_slot():
    a = Agent()
    a._votes69 = (9, 14, 14)
    assert ask(a, 9, "math", prompt="Find x.", image="data:image")
    a = Agent()
    a._votes69 = (9, 14, 14)
    assert not ask(a, 9, "math", 1, prompt="Find x.", image="data:image")
    a._votes69 = (10, 14, 14)
    assert ask(a, 10, "math", 1, prompt="Find x.", image="data:image")


def test_emoji_priority_and_two_math():
    a = Agent()
    a._votes69 = (3, "滴水穿石", "滴水穿石")
    assert ask(a, 3, "picture", prompt="根据图片里的表情符号猜一个四字中文成语")
    assert not ask(a, 4, "picture", 1, prompt="emoji 猜成语", turn=2)
    assert ask(a, 9, "math", 1)
    assert not ask(a, 10, "math", 2)
    b = Agent()
    assert ask(b, 9, "math")
    assert ask(b, 10, "math", 1)
    assert not ask(b, 10, "math", 1, turn=2)
