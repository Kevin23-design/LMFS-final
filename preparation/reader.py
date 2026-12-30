"""Lazy per-example reader. No model loading, optimization or GPU use."""

from pathlib import Path
import json
from PIL import Image


class ArenaDataset:
    def __init__(self, processor, split="train", root="data/lmfs-v1"):
        if split not in ("train", "valid"):
            raise ValueError(split)
        self.processor = processor
        self.root = Path(root)
        self.processor.chat_template = Path("env/qwen.jinja").read_text()
        with (self.root / f"{split}.jsonl").open() as f:
            self.rows = [json.loads(line) for line in f]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        messages = r["messages"]
        user = messages[0]["content"]
        text = self.processor.apply_chat_template(messages, tokenize=False)
        kwargs = {}
        if len(user) == 2:
            with Image.open(self.root / user[1]["image"]) as im:
                kwargs["images"] = im.convert("RGB")
        batch = self.processor(text=text, return_tensors="pt", **kwargs)
        labels = batch.input_ids.clone()
        if labels.shape[1] != r["tokens"]:
            raise ValueError(f"Processor or template changed for {r['id']}")
        labels[:, : r["answer_start"]] = -100
        labels[:, r["answer_start"] + r["answer_tokens"] + 1 :] = -100
        decoded = self.processor.tokenizer.decode(labels[labels != -100].tolist())
        if decoded != messages[1]["content"] + "<|im_end|>":
            raise ValueError(f"Answer token mismatch for {r['id']}")
        batch["labels"] = labels
        return batch


if __name__ == "__main__":
    import os

    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from transformers import AutoProcessor

    torch.set_num_threads(2)
    assert not torch.cuda.is_available()
    processor = AutoProcessor.from_pretrained(os.environ["BASE_MODEL"], local_files_only=True)
    for split in ["train", "valid"]:
        ds = ArenaDataset(processor, split, os.getenv("LMFS_DATA", "data/lmfs-v1"))
        total = 0
        for i in range(len(ds)):
            batch = ds[i]
            total += batch.input_ids.numel()
        print(split, len(ds), total, "tokens; answer labels OK", flush=True)
