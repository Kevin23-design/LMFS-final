"""Independent specialist training with checkpoint selection on development loss only."""

import hashlib
import json
import argparse
import time
from pathlib import Path

from .encoding import batches, encode, digest, missing, tokenize
from pipeline.sft import attach, save


KINDS = ("arc", "picture", "poem", "riddle", "math", "code", "cast", "object")

VISUAL = {"cast", "picture", "math"}


def split(kind, root):
    if kind == "poem":
        paths = [root / f"round-{i}.jsonl" for i in range(1, 4)] + [root / "valid.jsonl"]
        data = [[json.loads(x) for x in p.read_text().splitlines()] for p in paths]
        assert len({(r["group"], r["mask"]) for rows in data for r in rows}) == sum(map(len, data))
    else:
        paths = [root / f"{split}.jsonl" for split in ("train", "valid")]
        data = [
            [r for r in map(json.loads, p.read_text().splitlines()) if r["kind"] == kind]
            for p in paths
        ]
        assert {r["group"] for r in data[0]}.isdisjoint(r["group"] for r in data[1])
    if not all(data):
        raise ValueError("Empty training or validation split")
    return paths, data


def fit(kind, base, data, dest, parent):
    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        get_cosine_schedule_with_warmup,
        set_seed,
    )

    from preparation.reader import ArenaDataset

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    if dest.exists():
        raise FileExistsError(dest)
    result = dest / "selection.json"
    paths, parts = split(kind, data)
    seed = 34104 + KINDS.index(kind)
    cfg = {
        "seed": seed,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.04,
        "epochs": 3,
        "learning_rate": {
            "poem": 7e-6,
            "object": 5e-5,
            "arc": 4e-5,
            "math": 4e-5,
            "cast": 4e-5,
        }.get(kind, 6e-5),
    }
    torch.set_num_threads(2)
    set_seed(seed)
    proc = AutoProcessor.from_pretrained(base, local_files_only=True)
    proc.chat_template = Path("env/qwen.jinja").read_text()
    start = time.monotonic()
    meta = {
        "base": base,
        "kind": kind,
        "config": cfg,
        "script": digest(Path(__file__)),
        "files": {str(p): digest(p) for p in paths},
        "part_counts": list(map(len, parts)),
        "groups": [len({r["group"] for r in rows}) for rows in parts],
        "ids": [
            hashlib.sha256(json.dumps([r["id"] for r in rows]).encode()).hexdigest()
            for rows in parts
        ],
    }
    print(kind, meta["part_counts"], flush=True)
    if kind in VISUAL:
        dataset = ArenaDataset(proc, "train", data)

        def prepare(rows):
            dataset.rows = rows
            result = []
            for i, r in enumerate(rows):
                if "tokens" not in r:
                    tokenize(r, proc, data)
                item = dataset[i]
                result.append(
                    (
                        item.input_ids[0].tolist(),
                        item.labels[0].tolist(),
                        {
                            k: v
                            for k, v in item.items()
                            if k not in ("input_ids", "labels", "attention_mask")
                        },
                    )
                )
            return result
    else:

        def prepare(rows):
            return [(*(missing(r, proc) if kind == "poem" else encode(r, proc)), {}) for r in rows]

    inputs = [prepare(rows) for rows in parts]
    held = inputs.pop()
    if len(inputs) == 1:
        inputs *= cfg["epochs"]
    cap = 1750 if kind in VISUAL else 2350
    buckets = [
        batches(rows, seed + epoch, cap, 10 if kind in VISUAL else 16)
        for epoch, rows in enumerate(inputs)
    ]
    valid = batches(held, 42, cap, 12)
    net = AutoModelForImageTextToText.from_pretrained(
        base,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    if parent is not None:
        meta.update(parent=str(parent), parent_sha=digest(parent / "adapter_model.safetensors"))
        model = PeftModel.from_pretrained(net, parent, is_trainable=True)
    else:
        model = attach(net, cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0.01)
    steps = sum(map(len, buckets))
    sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 15), steps)
    print(kind, steps, inputs[0][0][2].keys(), flush=True)

    def loss(rows, idx):
        picked = [rows[i] for i in idx]
        n = max(len(x[0]) for x in picked)

        def padded(values, pad):
            return torch.tensor(
                [v + [pad] * (n - len(v)) for v in values],
                device="cuda",
                dtype=torch.long,
            )

        labels = padded([r[1] for r in picked], -100)
        extra = {}
        for name in picked[0][2]:
            vals = [r[2][name] for r in picked]
            if name in ("mm_token_type_ids", "token_type_ids"):
                extra[name] = padded([x[0].tolist() for x in vals], 0)
            else:
                assert name in ("image_grid_thw", "pixel_values"), name
                extra[name] = torch.cat(vals, 0).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = model(
                input_ids=padded([r[0] for r in picked], proc.tokenizer.pad_token_id),
                attention_mask=padded([[1] * len(r[0]) for r in picked], 0),
                labels=labels,
                use_cache=False,
                **extra,
            ).loss
        return value, (labels != -100).sum()

    history = []
    step = 0
    for epoch, (rows, groups) in enumerate(zip(inputs, buckets, strict=True), 1):
        model.train()
        for idx in groups:
            opt.zero_grad(set_to_none=True)
            value, _ = loss(rows, idx)
            value.backward()
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()
            sched.step()
            step += 1
            if step == 1 or step % 50 == 0:
                print(
                    kind,
                    step,
                    round(value.item(), 4),
                    round(time.monotonic() - start, 1),
                    round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    flush=True,
                )
        model.eval()
        with torch.no_grad():
            total = count = 0
            for idx in valid:
                val, n = loss(held, idx)
                total = total + val.double() * n
                count = count + n
            score = (total / count).item()
        assert 0 <= score < 100
        checkpoint = dest / f"epoch-{epoch}"
        record = {
            "epoch": epoch,
            "valid_token_loss": score,
            "step": step,
            "tokens": count.item(),
            "path": str(checkpoint),
        }
        save(model, proc, checkpoint, dict(**meta, **record))
        record["sha"] = digest(checkpoint / "adapter_model.safetensors")
        history.append(record)
        print(record, flush=True)
    winner = min(history, key=lambda x: x["valid_token_loss"])
    with result.open("x") as f:
        json.dump(
            dict(meta, history=history, winner=winner, seconds=time.monotonic() - start),
            f,
            indent=2,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=KINDS)
    p.add_argument("--base", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parent", type=Path)
    a = p.parse_args()
    fit(a.kind, a.base, a.data, a.out, a.parent)
