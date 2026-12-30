"""Check, fit, or merge a Qwen3.5 LoRA. Default action never trains."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
from preparation.reader import ArenaDataset

TARGET = (
    r".*language_model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|"
    r"linear_attn\.(?:in_proj_qkv|out_proj)|mlp\.(?:up|down|gate)_proj)"
)


def sample(rows, cfg, epoch, validation=False):
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        buckets[row["kind"]].append(i)
    rng = random.Random(cfg["seed"] + (0 if validation else epoch))
    weights = cfg["weights"]
    assert set(buckets) == set(weights) and min(weights.values()) > 0
    n = cfg["samples_per_epoch"]
    quotas = {k: n * w / sum(weights.values()) for k, w in weights.items()}
    counts = {k: int(v) for k, v in quotas.items()}
    for k in sorted(weights, key=lambda k: counts[k] - quotas[k])[: n - sum(counts.values())]:
        counts[k] += 1
    order = []
    for kind, indices in buckets.items():
        left = min(len(indices), cfg["eval_per_kind"]) if validation else counts[kind]
        while left:
            rng.shuffle(indices)
            order.extend(indices[:left])
            left = max(0, left - len(indices))
    rng.shuffle(order)
    return order


def manifest(root):
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Checksum mismatch: " + name)
    info = json.loads((root / "summary.json").read_text())
    if hashlib.sha256(Path("env/qwen.jinja").read_bytes()).hexdigest() != info["template_sha256"]:
        raise ValueError("Unexpected template")
    return hashlib.sha256((root / "SHA256SUMS").read_bytes()).hexdigest()


def attach(model, cfg):
    from peft import LoraConfig, get_peft_model

    spec = LoraConfig(
        r=cfg["lora_rank"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=TARGET,
        bias="none",
    )
    model = get_peft_model(model, spec)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("language_model." in n and "lora_" in n for n in trainable)
    for layer in ("self_attn", "linear_attn", "mlp"):
        assert any(layer in n for n in trainable)
    model.print_trainable_parameters()
    return model


def save(model, processor, dest, run):
    staging = dest.with_name(dest.name + ".partial")
    staging.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(staging, safe_serialization=True)
    processor.save_pretrained(staging)
    (staging / "chat_template.jinja").write_text(processor.chat_template)
    (staging / "run.json").write_text(json.dumps(run, indent=2))
    staging.rename(dest)


def fit(model, processor, train, valid, cfg, args, run):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from transformers import get_cosine_schedule_with_warmup

    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl")
    try:
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=False)
        if world > 1:
            dist.barrier()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        network = (
            DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False)
            if world > 1
            else model
        )
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0.01)
        acc = cfg["accumulation"]
        steps = cfg["samples_per_epoch"] // (world * acc) * cfg["epochs"]
        if not steps or cfg["samples_per_epoch"] % (world * acc):
            raise ValueError("samples_per_epoch must divide into full global batches")
        if args.max_steps:
            steps = min(steps, args.max_steps)
        sched = get_cosine_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * steps), steps)
        held = sample(valid.rows, cfg, 0, True)
        step = 0
        for epoch in range(cfg["epochs"]):
            order = sample(train.rows, cfg, epoch)[rank::world]
            for start in range(0, len(order), acc):
                network.train()
                opt.zero_grad(set_to_none=True)
                total = torch.zeros((), device=device)
                for offset, idx in enumerate(order[start : start + acc]):
                    ctx = network.no_sync() if world > 1 and offset + 1 < acc else nullcontext()
                    with ctx:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            loss = network(**train[idx].to(device), use_cache=False).loss / acc
                        total += loss.detach()
                        loss.backward()
                    del loss
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                sched.step()
                step += 1
                if world > 1:
                    dist.all_reduce(total)
                metrics = {
                    "step": step,
                    "loss": total.item() / world,
                    "lr": sched.get_last_lr()[0],
                }
                checkpoint = step % cfg["save_every"] == 0 or step == steps
                if checkpoint:
                    network.eval()
                    keys = sorted(cfg["weights"])
                    stats = torch.zeros(len(keys), 2, device=device)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        for idx in held[rank::world]:
                            k = keys.index(valid.rows[idx]["kind"])
                            stats[k, 0] += model(**valid[idx].to(device), use_cache=False).loss
                            stats[k, 1] += 1
                    if world > 1:
                        dist.all_reduce(stats)
                    metrics["valid_loss"] = dict(zip(keys, (stats[:, 0] / stats[:, 1]).tolist()))
                    if rank == 0:
                        save(
                            model,
                            processor,
                            args.out / f"step-{step}",
                            dict(run, **metrics),
                        )
                    if world > 1:
                        dist.barrier()
                if rank == 0:
                    with (args.out / "metrics.jsonl").open("a") as f:
                        print(json.dumps(metrics), file=f)
                    print(metrics, flush=True)
                if step >= steps:
                    return
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "fit", "merge"], default="check", nargs="?")
    parser.add_argument("--config", type=Path, default=Path("pipeline/qwen.json"))
    parser.add_argument(
        "--base",
        default=os.environ.get("BASE_MODEL"),
        required=not os.getenv("BASE_MODEL"),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    if args.action != "fit":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.action != "check" and (not args.out or args.out.exists()):
        parser.error("Choose a new --out directory")
    if args.action == "merge" and not args.adapter:
        parser.error("Specify --adapter")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("Expected positive --max-steps")
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from transformers import (
        AutoConfig,
        AutoProcessor,
        AutoModelForImageTextToText,
        set_seed,
    )
    from peft import PeftModel

    torch.set_num_threads(2)
    cfg = json.loads(args.config.read_text())
    set_seed(cfg["seed"])
    if args.action == "merge":
        run = json.loads((args.adapter / "run.json").read_text())
        if run["base"] != args.base:
            raise ValueError("Base model mismatch")
        base = AutoModelForImageTextToText.from_pretrained(
            args.base,
            dtype=torch.bfloat16,
            device_map={"": "cpu"},
            local_files_only=True,
            use_kernels=False,
        )
        model = PeftModel.from_pretrained(
            base, str(args.adapter), local_files_only=True
        ).merge_and_unload(safe_merge=True)
        processor = AutoProcessor.from_pretrained(args.adapter, local_files_only=True)
        processor.chat_template = (args.adapter / "chat_template.jinja").read_text()
        model.generation_config.eos_token_id = processor.tokenizer.convert_tokens_to_ids(
            "<|im_end|>"
        )
        save(model, processor, args.out, dict(run, adapter=str(args.adapter)))
        return
    root = Path(cfg["data"])
    run = {
        "config": cfg,
        "data_sha256": manifest(root),
        "base": args.base,
        "world_size": int(os.getenv("WORLD_SIZE", "1")),
    }
    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    train, valid = [ArenaDataset(processor, s, root) for s in ("train", "valid")]
    if args.action == "check":
        assert not torch.cuda.is_available()
        config = AutoConfig.from_pretrained(args.base, local_files_only=True)
        with torch.device("meta"):
            base = AutoModelForImageTextToText.from_config(config, attn_implementation="sdpa")
            model = attach(base, cfg)
        assert all(p.is_meta for p in model.parameters())
        print(
            "sampling",
            Counter(train.rows[i]["kind"] for i in sample(train.rows, cfg, 0)),
        )
        for ds in (train, valid):
            for i in range(len(ds)):
                batch = ds[i]
                assert (batch.labels != -100).any()
            print(len(ds), "labels ok", flush=True)
        return
    local = int(os.getenv("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        parser.error("Training requires CUDA")
    torch.cuda.set_device(local)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base,
        dtype=torch.bfloat16,
        device_map={"": local},
        local_files_only=True,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    fit(attach(model, cfg), processor, train, valid, cfg, args, run)


if __name__ == "__main__":
    main()
