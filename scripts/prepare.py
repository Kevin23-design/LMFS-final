"""Build a local Transformers 4 view without modifying downloaded files."""

import json
from pathlib import Path
import sys
import tempfile


def prepare(src, legacy):
    src = Path(src).resolve(strict=True)
    for name, rank in (("poem", 64), ("math", 64), ("chart", 16)):
        adapter = src / "adapters" / name
        if (
            not (adapter / "adapter_model.safetensors").is_file()
            or json.loads((adapter / "adapter_config.json").read_text())["r"] != rank
        ):
            raise ValueError(f"Missing or incompatible {name} adapter")
    files = [
        "config.json",
        "chat_template.jinja",
        "generation_config.json",
        "tokenizer.json",
        "model.safetensors",
    ]
    for file in files + ["processor_config.json", "tokenizer_config.json"]:
        if not (src / file).is_file():
            raise FileNotFoundError(file)
    if not legacy:
        return src
    root = Path(".cache").resolve()
    root.mkdir(exist_ok=True)
    dst = Path(tempfile.mkdtemp(prefix="lmfs-", dir=root))
    for name in files:
        (dst / name).symlink_to(src / name)
    tok = json.loads((src / "tokenizer_config.json").read_text())
    tok["tokenizer_class"] = "Qwen2Tokenizer"
    tok["additional_special_tokens"] = tok.pop("extra_special_tokens")
    tok["extra_special_tokens"] = tok.pop("model_specific_special_tokens")
    (dst / "tokenizer_config.json").write_text(json.dumps(tok, ensure_ascii=False))
    processor = json.loads((src / "processor_config.json").read_text())
    for kind, filename in [
        ("image_processor", "preprocessor_config.json"),
        ("video_processor", "video_preprocessor_config.json"),
    ]:
        config = dict(processor[kind], processor_class=processor["processor_class"])
        (dst / filename).write_text(json.dumps(config, ensure_ascii=False))
    return dst


if __name__ == "__main__":
    import transformers

    print(prepare(sys.argv[1], transformers.__version__.startswith("4.")))
