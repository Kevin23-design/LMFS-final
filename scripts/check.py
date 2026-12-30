"""Check model registration, text generation and the three request routes."""

import os
import httpx


def main():
    url = os.environ["VLLM_BASE_URL"].rstrip("/") + "/"
    headers = {"Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
    with httpx.Client(base_url=url, headers=headers, trust_env=False, timeout=60) as client:
        ids = {m["id"] for m in client.get("models").raise_for_status().json()["data"]}
        for name in ("team-model", "s64-math", "s64-poem", "r49-direct"):
            if name not in ids:
                raise RuntimeError(f"Missing model {name}")
            r = client.post(
                "chat/completions",
                json={
                    "model": name,
                    "messages": [{"role": "user", "content": "1+1 等于几？"}],
                    "temperature": 0,
                    "max_tokens": 12,
                },
            )
            if not r.raise_for_status().json()["choices"][0]["message"]["content"].strip():
                raise RuntimeError(f"Empty reply from {name}")
            print(name, "OK")


if __name__ == "__main__":
    main()
