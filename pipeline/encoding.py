"""Text supervision, missing-token masking and length bucketing."""

import random
import hashlib
from PIL import Image


def batches(pairs, seed, cap, limit):
    rng = random.Random(seed)
    order = list(range(len(pairs)))
    rng.shuffle(order)
    order.sort(key=lambda i: len(pairs[i][0]) // 24)
    groups = []
    batch = []
    width = 0
    for i in order:
        length = len(pairs[i][0])
        if batch and (max(width, length) * (len(batch) + 1) > cap or len(batch) >= limit):
            groups.append(batch)
            batch = []
            width = 0
        width = max(width, length)
        batch.append(i)
    if batch:
        groups.append(batch)
    rng.shuffle(groups)
    return groups


def encode(row, processor):
    tok = processor.tokenizer
    msgs = row["messages"]
    text = processor.apply_chat_template(msgs, tokenize=False)
    ids = tok.encode(text, add_special_tokens=False)
    mark = tok.convert_tokens_to_ids("<|im_start|>")
    pos = ids.index(mark, 1) + 3
    answer = msgs[1]["content"]
    if (
        len(ids) > 4096
        or ids.count(mark) != 2
        or not answer
        or tok.decode(ids[pos:]) != answer + "<|im_end|>\n"
    ):
        raise ValueError((row["id"], len(ids)))
    return ids, [-100] * pos + ids[pos:-1] + [-100]


def missing(row, processor):
    ids, labels = encode(row, processor)
    answer = row["messages"][1]["content"]
    shown = row["mask"]
    assert len(shown) == len(answer)
    tokens = processor.tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)
    start = next(i for i, v in enumerate(labels) if v != -100)
    assert tokens.input_ids == ids[start:-2]
    covered = set()
    for j, (a, b) in enumerate(tokens.offset_mapping):
        if "＿" not in shown[a:b]:
            labels[start + j] = -100
        else:
            covered.update(range(a, b))
    labels[-2:] = [-100, -100]
    assert all(i in covered for i, x in enumerate(shown) if x == "＿")
    assert sum(x != -100 for x in labels) > 0
    return ids, labels


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tokenize(r, proc, root):
    parts = r["messages"][0]["content"]
    text = proc.apply_chat_template(r["messages"], tokenize=False)
    kw = {}
    if len(parts) > 1:
        with Image.open(root / parts[1]["image"]) as im:
            kw["images"] = im.convert("RGB")
    ids = proc(text=text, **kw, return_tensors="pt").input_ids[0].tolist()
    start = ids.index(proc.tokenizer.convert_tokens_to_ids("<|im_start|>"), 1) + 3
    assert (
        len(ids) <= 4096
        and proc.tokenizer.decode(ids[start:]) == r["messages"][1]["content"] + "<|im_end|>\n"
    )
    r.update(tokens=len(ids), answer_start=start, answer_tokens=len(ids) - start - 2)
