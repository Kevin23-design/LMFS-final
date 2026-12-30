"""Rebuild a shared adapter and signed specialist residuals from local PEFT checkpoints."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .compress import compress
from .fuse import fuse


def assemble(components, out, shared, recipe):
    weights = json.loads(recipe.read_text())
    inputs = [(components / key, coef) for key, coef in weights.items()]
    for folder, _ in inputs + [(components / name, 1) for name in ("math", "poem")]:
        if not (folder / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(folder)
    out.mkdir(parents=True, exist_ok=False)
    fused = out / "shared"
    fuse(inputs, fused)
    for name in ("math", "poem"):
        # W_shared + (delta_specialist - delta_shared) = W_specialist before SVD.
        with TemporaryDirectory(dir=out) as tmp:
            difference = Path(tmp) / "difference"
            fuse([(components / name, 1.0), (fused, -1.0)], difference)
            compress(difference, out / name, 64, shared)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shared", required=True, help="Target directory of the merged model")
    parser.add_argument("--recipe", type=Path, default=Path(__file__).with_name("recipe.json"))
    args = parser.parse_args()
    assemble(args.components, args.out, args.shared, args.recipe)
