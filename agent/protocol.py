"""Active connection protocol adapted from the course starter."""

from copy import deepcopy
import asyncio
import json
import os

import httpx
from .model_client import ModelClient
from .student_agent import StudentAgent


def may_help(state):
    """只检查比赛规则，是否申请求助由 StudentAgent 决定。"""
    team = state["team"]
    if state.get("inherited") == team and state["kind"] != "cast":
        return False
    return not any(e["action"] == "help" and e.get("team") == team for e in state["events"])


async def decide(agent, state, wait):
    """每个版本最多返回一个 (action, value)。None 表示无需发送。"""
    phase = state["phase"]
    if phase == "preview":
        await agent.on_preview(state)
        return None
    if phase == "buzz":
        if wait:
            return None
        buzz = await agent.should_buzz(state)
        if type(buzz) is not bool:
            raise TypeError("should_buzz 应返回 bool")
        return ("buzz", None) if buzz else None
    if phase != "answer" or state["active"] != state["team"]:
        return None
    kind = state["kind"]
    if kind == "cast" and state["team"] not in state["picked"]:
        tile = await agent.choose_tile(state)
        if type(tile) is not int or not 1 <= tile <= 9 or tile in state["tiles"]:
            raise ValueError("choose_tile 应返回未揭开的 1–9 整数")
        return "pick", tile
    if may_help(state):
        help_now = await agent.should_help(state)
        if type(help_now) is not bool:
            raise TypeError("should_help 应返回 bool")
        if help_now:
            return "help", None
    if kind == "object":
        result = await agent.ask_or_guess(state)
        if not isinstance(result, tuple) or len(result) != 2 or result[0] not in ("ask", "answer"):
            raise ValueError("ask_or_guess 应返回 ('ask', 问题) 或 ('answer', 名称)")
        action, text = result
    else:
        action, text = "answer", await agent.answer(state)
    if not isinstance(text, str) or not text.strip() or len(text) > 32000:
        raise ValueError("作答正文应为 1–32000 字符的非空字符串")
    if kind == "math" and state["hint"]:
        text = text.strip().upper()
        if text not in ("A", "B", "C", "D"):
            raise ValueError("数学求助后应提交一个选项字母")
    return action, text


async def play(ws, args):
    """管理一条比赛连接。回执、计时与消息版本由平台负责。"""
    async with httpx.AsyncClient(
        base_url=args.model_url,
        headers={"Authorization": "Bearer " + os.environ["VLLM_API_KEY"]},
        trust_env=False,
        timeout=None,
    ) as client:
        agent = StudentAgent(ModelClient(client, args.model), help_if_free=args.help_if_free)
        latest = {}
        task = None
        number = None
        loop = asyncio.get_running_loop()

        async def send(rev, action, value=None):
            if latest.get("rev") == rev:
                await ws.send(json.dumps(dict(action=action, value=value, rev=rev)))

        async def handle(snapshot, received_at):
            nonlocal number
            try:
                deadline = received_at + snapshot["remaining"] - 0.15
                if loop.time() >= deadline:
                    return
                async with asyncio.timeout_at(deadline):
                    if number != snapshot["number"]:
                        await agent.reset()
                        number = snapshot["number"]
                    state = deepcopy(snapshot)
                    state["remaining"] = max(0, snapshot["remaining"] - (loop.time() - received_at))
                    result = await decide(agent, state, args.wait)
                if result and loop.time() < deadline:
                    await send(snapshot["rev"], *result)
            except TimeoutError:
                print("策略执行超时", snapshot["phase"], flush=True)
            except Exception as exc:
                print("智能体执行失败", snapshot["phase"], type(exc).__name__, flush=True)

        try:
            async for msg in ws:
                received_at = loop.time()
                s = json.loads(msg)
                if "error" in s:
                    print("裁判拒绝了当前动作", flush=True)
                    continue
                if latest and s["rev"] <= latest["rev"]:
                    continue
                if s["phase"] == "buzz" and latest.get("number") == s["number"]:
                    s["image"] = latest.get("image", "")
                latest = s
                if s["phase"] == "preview":
                    await send(s["rev"], "received")
                if task:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    task = None
                if s["phase"] in ("finished", "aborted"):
                    break
                if s["paused"] or len(s["online"]) != 2:
                    continue
                if s["phase"] in ("preview", "buzz", "answer") and s["remaining"] is not None:
                    task = asyncio.create_task(handle(s, received_at))
        finally:
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
