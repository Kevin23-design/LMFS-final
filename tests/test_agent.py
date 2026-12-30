import secrets
import asyncio
import json
from types import SimpleNamespace

from agent.student_agent import StudentAgent
from agent.charts import _m_operator49, _m_calculator18
from agent.protocol import play, decide


def test_parallel_routing():
    async def check():
        model = SimpleNamespace(model="team-model")
        a = StudentAgent(model, help_if_free=True)
        assert a.checks49 == ("direct",)
        assert len(a.routes) == 8

        async def read(state):
            await asyncio.sleep(0)
            return a.model.model

        actual = await asyncio.gather(
            *(
                a._invoke34({"kind": k}, read)
                for k in ("math", "poem", "cast", "object", "arc", "unknown")
            )
        )
        assert actual == ["s64-math", "s64-poem"] + ["team-model"] * 4
        assert a.model is model

    asyncio.run(check())


def test_chart_guard():
    assert not _m_operator49.consistent49("avg", "12+18")
    assert _m_operator49.consistent49("avg", "avg(12,18)")
    assert _m_calculator18.calculate("avg(12,18)") == "15"


def test_agent_lifecycle():
    async def run():
        agent = StudentAgent(None, help_if_free=True)
        await agent.reset()
        state = dict(
            kind="math",
            phase="answer",
            active="A",
            team="A",
            number=9,
            events=[],
            turn=1,
            prompt="求 x",
            hint="",
            image="",
            used={"A": 0},
        )
        assert await decide(agent, state, False) == ("help", None)
        assert not await agent.should_help(state)
        await agent.reset()
        assert agent._spent69 == 1

    asyncio.run(run())


def test_replayed_snapshot(monkeypatch):
    class FakeSocket:
        def __init__(self):
            self.sent = []

        async def send(self, text):
            self.sent.append(json.loads(text))

        async def __aiter__(self):
            for rev in (2, 2, 1):
                yield json.dumps(dict(rev=rev, phase="preview", paused=True, number=1, remaining=4))
            yield json.dumps(dict(rev=3, phase="finished"))

    monkeypatch.setenv("VLLM_API_KEY", secrets.token_urlsafe())
    ws = FakeSocket()
    args = SimpleNamespace(model_url="http://localhost/v1/", model="team-model", help_if_free=True)
    asyncio.run(play(ws, args))
    assert ws.sent == [dict(rev=2, action="received", value=None)]
