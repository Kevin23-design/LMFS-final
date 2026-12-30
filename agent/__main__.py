import argparse
import asyncio
import ipaddress
import json
import os
import secrets
import time

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from . import protocol


async def run(args, *, probe=False):
    os.environ["VLLM_MODEL"] = args.model
    scheme = "wss" if args.tls else "ws"
    url = f"{scheme}://{args.judge_ip}:{args.judge_port}/api/agent-connect"
    key = secrets.token_urlsafe(32)
    delay = 1

    while True:
        started = time.monotonic()
        try:
            async with connect(
                url,
                proxy=None,
                compression=None,
                subprotocols=["lmfs.v1"],
                open_timeout=7,
                close_timeout=2,
                ping_interval=5,
                ping_timeout=10,
                max_size=16_000_000,
            ) as ws:
                if ws.subprotocol != "lmfs.v1":
                    raise RuntimeError("裁判未启用主动接入")

                await ws.send(json.dumps({"resume": key}))
                hello = json.loads(await asyncio.wait_for(ws.recv(), 7))

                if not isinstance(hello.get("code"), str) or not hello["code"].startswith("LM-"):
                    raise ValueError("无效连接码")
                if probe:
                    print("裁判 lmfs.v1 握手成功，已收到连接码，检查结束", flush=True)
                    return

                print("竞技场连接码", hello["code"], "（仅交给本局裁判）", flush=True)

                await protocol.play(ws, args)

                if ws.close_code is None or ws.close_code == 1000:
                    print("本局连接结束，正在领取新连接码", flush=True)
                    key = secrets.token_urlsafe(32)
                    delay = 1
                    continue

        except (OSError, TimeoutError, WebSocketException, ValueError, KeyError) as exc:
            if probe:
                raise
            print("连接异常", type(exc).__name__, flush=True)

        if time.monotonic() - started > 10:
            delay = 1

        print(f"{delay} 秒后自动重连", flush=True)
        await asyncio.sleep(delay)
        delay = min(10, delay * 2)


def main():
    p = argparse.ArgumentParser(description="使用课程 WebSocket 协议接入裁判")
    p.add_argument("--judge-ip", required=True, type=lambda v: str(ipaddress.IPv4Address(v)))
    p.add_argument("--judge-port", type=int, required=True)
    p.add_argument("--tls", action="store_true")
    p.add_argument("--model-url", default=os.environ.get("VLLM_BASE_URL"))
    p.add_argument("--model", default=os.getenv("VLLM_MODEL", "team-model"))
    p.add_argument("--wait", action="store_true")
    p.add_argument("--help-if-free", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--probe", action="store_true", help="只验证裁判握手")

    args = p.parse_args()

    if not args.probe and (not args.model_url or not os.environ.get("VLLM_API_KEY")):
        p.error("Set VLLM_BASE_URL and VLLM_API_KEY")
    if not 1 <= args.judge_port <= 65535:
        p.error("端口应为 1–65535")

    try:
        asyncio.run(run(args, probe=args.probe))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
