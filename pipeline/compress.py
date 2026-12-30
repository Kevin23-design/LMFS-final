"""Compress the two signed specialist deltas independently. Keep the exact frozen R14 base."""

import argparse
import json
from pathlib import Path


def compress(source, target, rank, shared):
    import torch
    from safetensors.torch import load_file, save_file

    cfg = json.loads((source / "adapter_config.json").read_text())
    if not 0 < rank <= cfg["r"] == cfg["lora_alpha"]:
        raise ValueError("Expected a fused adapter with unit scale and sufficient rank")
    data = load_file(source / "adapter_model.safetensors")
    out = {}
    kept = total = 0.0
    for key in sorted(data):
        if not key.endswith("lora_A.weight"):
            continue
        bk = key.replace("lora_A", "lora_B")
        qa, ra = torch.linalg.qr(data[key].T.contiguous())
        qb, rb = torch.linalg.qr(data[bk])
        u, s, v = torch.linalg.svd(rb @ ra.T, full_matrices=False)
        if len(s) < rank:
            raise ValueError("Target rank too high")
        q = s[:rank].sqrt()
        out[key] = (q[:, None] * (v[:rank] @ qa.T)).contiguous()
        out[bk] = ((qb @ u[:, :rank]) * q).contiguous()
        kept += s[:rank].square().sum().item()
        total += s.square().sum().item()
    assert (
        out.keys() == data.keys()
        and len(out) > 0
        and all(torch.isfinite(t).all() for t in out.values())
    )
    target.mkdir(exist_ok=False, parents=True)
    cfg.update(r=rank, lora_alpha=rank, base_model_name_or_path=shared)
    (target / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    save_file(out, target / "adapter_model.safetensors", metadata={"format": "pt"})
    print("Retained squared singular values", kept / total if total else 1.0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shared", required=True)
    p.add_argument("--rank", type=int, default=64)
    args = p.parse_args()
    compress(args.source, args.out, args.rank, args.shared)
