"""CPU-only preflight. No model weights, optimizer or training loop."""

import os

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
from collections import Counter, defaultdict
import hashlib
import json
import re
import ast
from pathlib import Path
from PIL import Image
import torch
from transformers import AutoProcessor

torch.set_num_threads(2)
assert __debug__ and not torch.cuda.is_available()
root = Path(os.getenv("LMFS_DATA", "data/lmfs-v1"))
proc = AutoProcessor.from_pretrained(os.environ["BASE_MODEL"], local_files_only=True)
proc.chat_template = Path("env/qwen.jinja").read_text()
tok = proc.tokenizer
from .holdout import dev


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def norm(s):
    return re.sub(r"\W", "", s.lower())


def check(r):
    user, reply = r["messages"]
    content = user["content"]
    q = content[0]["text"]
    a = reply["content"]
    kind = r["kind"]
    assert user["role"] == "user" and reply["role"] == "assistant" and a.strip() == a and a
    assert "<|" not in q + a and "<think>" not in a
    assert (len(content) == 2) == (kind in {"math", "picture", "cast"})
    if kind == "arc":
        matrix = json.loads(a)
        assert matrix and all(
            len(row) == len(matrix[0]) and all(0 <= v <= 9 for v in row) for row in matrix
        )
        test = json.loads(q.split("--Test Input--")[1].split("--End")[0])
        assert all(
            test != json.loads(c["prompt"].split("--Test Input--")[1].split("--End")[0])
            for c in dev
            if c["kind"] == "arc"
        )
    elif kind == "cast":
        opts = q.split("候选名单：")[1].split("。")[0].split("、")
        assert len(set(opts)) == 9 and a in opts and a not in {"迪卢克", "土间埋"}
    elif kind == "object":
        assert re.fullmatch(r"ASK: .+？|ANSWER: .+", a)
        assert a[5:] not in q if a.startswith("ASK: ") else a[8:] not in ("兔子", "面包")
    elif kind == "picture":
        assert a not in ("三令五申", "守株待兔")
    elif kind == "math":
        assert a in "ABCD" if r["variant"] == "choice" else a.isdecimal()
    elif kind == "poem":
        assert all(norm(a) not in norm(c["reference"]) for c in dev if c["kind"] == "poem")
    elif kind == "code":
        ast.parse(a)
        assert all(
            norm(c["prompt"].splitlines()[0]) != norm(q.splitlines()[0])
            for c in dev
            if c["kind"] == "code"
        )
    elif kind == "riddle":
        assert a not in ("π", "瀑布")
    else:
        raise ValueError(kind)
    prefix = proc.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    full = proc.apply_chat_template([user, reply], tokenize=False)
    assert full == prefix + a + "<|im_end|>\n"
    n = len(tok.encode(a, add_special_tokens=False))
    if n + 1 > {"arc": 512, "code": 1536}.get(kind, 256):
        return "output_limit"
    if len(content) == 2:
        rel = content[1]["image"]
        with Image.open(root / rel) as im:
            im.load()
            assert im.mode == "RGB" and im.width >= 96 and im.height >= 96
            assert hashlib.sha256(im.tobytes()).hexdigest()[:24] == Path(rel).stem
            if kind == "cast":
                visible = set(json.loads(q.split("当前图片已揭格号 ")[1].splitlines()[0]))
                for i in range(9):
                    y, x = divmod(i, 3)
                    crop = im.crop(
                        (
                            x * im.width // 3,
                            y * im.height // 3,
                            (x + 1) * im.width // 3,
                            (y + 1) * im.height // 3,
                        )
                    )
                    assert (crop.getcolors(1) is None or crop.getpixel((0, 0)) != (20, 34, 54)) == (
                        i + 1 in visible
                    )
            batch = proc(text=full, images=im, return_tensors="pt")
            assert torch.isfinite(batch.pixel_values).all() and batch.image_grid_thw.shape[0] == 1
            ids = batch.input_ids[0].tolist()
            assert ids.count(tok.convert_tokens_to_ids("<|image_pad|>")) > 0
    else:
        ids = tok.encode(full, add_special_tokens=False)
    if len(ids) > 4096:
        return "context_limit"
    start = ids.index(tok.convert_tokens_to_ids("<|im_start|>"), 1) + 3
    assert tok.decode(ids[start:]) == a + "<|im_end|>\n"
    r.update(tokens=len(ids), answer_start=start, answer_tokens=n)


def main():
    counts = defaultdict(Counter)
    reasons = Counter()
    images = {}
    codes = set()
    groups = {}
    questions = set()
    by_id = set()
    by_math = {}
    lengths = []
    kept = []
    for line in (root / "candidates.jsonl").open():
        r = json.loads(line)
        s, k, g = r["split"], r["kind"], r["group"]
        a = r["messages"][1]["content"]
        if k == "code":
            key = ast.dump(ast.parse(a))
            if key in codes:
                reasons["code_duplicate"] += 1
                continue
            codes.add(key)
        result = check(r)
        if result:
            reasons[k + "_" + result] += 1
            continue
        assert groups.setdefault(g, s) == s
        key = json.dumps(r["messages"][0], ensure_ascii=False)
        assert key not in questions and r["id"] not in by_id
        questions.add(key)
        by_id.add(r["id"])
        content = r["messages"][0]["content"]
        if len(content) == 2:
            path = content[1]["image"]
            assert images.setdefault(path, s) == s
            if k == "math":
                val = (
                    a
                    if r["variant"] == "numeric"
                    else re.search(r"\n" + a + r"\. (\d+)", content[0]["text"])[1]
                )
                assert by_math.setdefault(path, val) == val
        counts[s][k] += 1
        lengths.append(r["tokens"])
        kept.append(r)
    for s in ["train", "valid"]:
        assert len(counts[s]) == 8
        with (root / (s + ".jsonl")).open("w") as f:
            for r in kept:
                if r["split"] == s:
                    print(json.dumps(r, ensure_ascii=False), file=f)
    lengths.sort()
    summary = dict(
        counts=counts,
        excluded=reasons,
        images=len(images),
        groups=len(groups),
        max_tokens=max(lengths),
        p95_tokens=lengths[int(0.95 * len(lengths))],
        template_sha256=sha(Path("env/qwen.jinja")),
        total_tokens={s: sum(r["tokens"] for r in kept if r["split"] == s) for s in counts},
        multimodal=Counter(r["split"] for r in kept if len(r["messages"][0]["content"]) == 2),
    )
    extras = []
    if (root / "cases.json").exists():
        extras.append("cases.json")
    if (root / "provenance.json").exists():
        extras.append("provenance.json")
        summary["by_source"] = {
            s: Counter(r.get("source", "v1") for r in kept if r["split"] == s) for s in counts
        }
    (root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    with (root / "SHA256SUMS").open("w") as f:
        for path in ["summary.json", "train.jsonl", "valid.jsonl", *extras, *sorted(images)]:
            print(sha(root / path), "  ", path, sep="", file=f)
    print((root / "summary.json").read_text())


if __name__ == "__main__":
    main()
