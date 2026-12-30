"""A local mock endpoint exercises the SDK wrapper without a GPU."""
import asyncio
import json

import httpx

from agent.model_client import ModelClient
from agent.student_agent import StudentAgent


def test_model_payload_routes():
    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body["model"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "4"}}]})

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://localhost/v1/"
        ) as client:
            a = StudentAgent(ModelClient(client, "team-model"), help_if_free=True)

            async def infer(state):
                await asyncio.sleep(0)
                return await a.model.generate("2 + 2", max_tokens=4)

            for task in ("poem", "math", "code"):
                assert await a._invoke34({"kind": task}, infer) == "4"

            async def cancel(state):
                raise asyncio.CancelledError

            try:
                await a._invoke34({"kind": "math"}, cancel)
            except asyncio.CancelledError:
                pass
            assert a.model.model == "team-model"

    asyncio.run(exercise())
    assert calls == ["s64-poem", "s64-math", "team-model"]
