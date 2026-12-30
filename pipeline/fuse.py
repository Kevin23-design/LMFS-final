"""Exact static weighted sum for the project's standard, bias-free PEFT LoRAs.

Stack A vertically and scaled B horizontally. This preserves each B_i @ A_i
without the cross terms introduced by independently averaging A and B.
Use pipeline.sft merge for the single BF16 rounding and final HF export.
"""

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fuse(inputs, out):
    import torch
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(2)
    if out.exists():
        raise FileExistsError(out)
    if len(inputs) < 2 or len({p.resolve() for p, w in inputs}) != len(inputs):
        raise ValueError("Expected distinct adapter directories")
    configs = []
    weights = []
    provenance = []
    processor = [
        "chat_template.jinja",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    base = None
    for path, coefficient in inputs:
        if not math.isfinite(coefficient) or coefficient == 0:
            raise ValueError("Each coefficient must be finite and nonzero")
        cfg = json.loads((path / "adapter_config.json").read_text())
        run = json.loads((path / "run.json").read_text())
        base = base or run["base"]
        if cfg["base_model_name_or_path"] != base or run["base"] != base:
            raise ValueError("Different base models")
        if (
            cfg["peft_type"] != "LORA"
            or cfg["bias"] != "none"
            or any(
                cfg.get(key)
                for key in (
                    "use_rslora",
                    "use_dora",
                    "lora_bias",
                    "modules_to_save",
                    "alpha_pattern",
                    "rank_pattern",
                    "fan_in_fan_out",
                    "alora_invocation_tokens",
                    "layer_replication",
                    "target_parameters",
                    "trainable_token_indices",
                )
            )
        ):
            raise ValueError("Unsupported adapter type")
        if configs and (
            cfg["target_modules"] != configs[0]["target_modules"]
            or any(digest(path / f) != digest(inputs[0][0] / f) for f in processor)
        ):
            raise ValueError("Targets, tokenizer or template differ")
        configs.append(cfg)
        f = path / "adapter_model.safetensors"
        state = load_file(f, device="cpu")
        if not state or (weights and state.keys() != weights[0].keys()):
            raise ValueError("Inconsistent adapter tensors")
        weights.append(state)
        provenance.append(
            {
                "path": str(path),
                "coefficient": coefficient,
                "sha256": digest(f),
                "run": run,
            }
        )
    r = sum(x["r"] for x in configs)
    fused = {}
    generator = torch.Generator().manual_seed(317)
    maxerr = 0.0
    for key in sorted(weights[0]):
        if not key.endswith(".lora_A.weight"):
            continue
        bkey = key.replace(".lora_A.weight", ".lora_B.weight")
        blocks_a = []
        blocks_b = []
        for (_, coef), source, cfg in zip(inputs, weights, configs, strict=True):
            a = source[key].float()
            b = source[bkey].float()
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != cfg["r"] or b.shape[1] != cfg["r"]:
                raise ValueError("LoRA rank mismatch")
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError("Non-finite LoRA")
            blocks_a.append(a)
            blocks_b.append(b * (coef * cfg["lora_alpha"] / cfg["r"]))
        fused[key] = torch.cat(blocks_a, 0)
        fused[bkey] = torch.cat(blocks_b, 1)
        # Probe every target against the original updates, before BF16 export.
        x = torch.randn((fused[key].shape[1], 2), generator=generator)
        y = sum(
            coef * (cfg["lora_alpha"] / cfg["r"]) * (w[bkey].float() @ (w[key].float() @ x))
            for (_, coef), w, cfg in zip(inputs, weights, configs, strict=True)
        )
        got = fused[bkey] @ (fused[key] @ x)
        torch.testing.assert_close(got, y, atol=2e-5, rtol=2e-5)
        maxerr = max(maxerr, (got - y).abs().max().item())
    if fused.keys() != weights[0].keys():
        raise ValueError("Unexpected tensor")
    cfg = dict(configs[0], r=r, lora_alpha=r, lora_dropout=0.0)
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary) / "adapter"
        stage.mkdir()
        for f in processor:
            shutil.copyfile(inputs[0][0] / f, stage / f)
        (stage / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
        save_file(fused, stage / "adapter_model.safetensors", metadata={"format": "pt"})
        stats = {
            "base": base,
            "rank": r,
            "max_projection_error": maxerr,
            "layers": len(fused) // 2,
        }
        (stage / "run.json").write_text(json.dumps(dict(**stats, inputs=provenance), indent=2))
        stage.rename(out)
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--component",
        action="append",
        nargs=2,
        metavar=("DIR", "WEIGHT"),
        required=True,
    )
    args = parser.parse_args()
    fuse([(Path(p), float(w)) for p, w in args.component], args.out)
