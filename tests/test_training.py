import json
import random
import pytest
from pipeline.specialist import split
from preparation.poem import create


def test_mask_variants():
    text = "关关雎鸠，在河之洲。窈窕淑女，君子好逑。参差荇菜，左右流之。"
    masks = set()
    rng = random.Random(42)
    for mode in ("previous", "next", "middle", "interval", "scatter"):
        shown = create(text, mode, rng, masks)
        assert len(shown) == len(text)
        assert all(c == d or c == "＿" and d.isalnum() for c, d in zip(shown, text))
    assert len(masks) == 5


def test_no_group_leak(tmp_path):
    for name in ("train", "valid"):
        (tmp_path / f"{name}.jsonl").write_text(json.dumps({"kind": "math", "group": "same"}))
    with pytest.raises(AssertionError):
        split("math", tmp_path)


def test_signed_fusion_and_compression(tmp_path):
    torch = pytest.importorskip("torch")
    tensors = pytest.importorskip("safetensors.torch")
    from pipeline.fuse import fuse
    from pipeline.compress import compress

    torch.manual_seed(20)
    key = "test.lora_A.weight"
    bkey = "test.lora_B.weight"
    inputs = []
    expected = torch.zeros(6, 7)
    for index, w in enumerate((1, -0.26)):
        p = tmp_path / str(index)
        p.mkdir()
        for f in (
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "chat_template.jinja",
        ):
            (p / f).write_text("{}")
        (p / "run.json").write_text(json.dumps({"base": "original"}))
        (p / "adapter_config.json").write_text(
            json.dumps(
                dict(
                    base_model_name_or_path="original",
                    peft_type="LORA",
                    r=2,
                    lora_alpha=4,
                    bias="none",
                    target_modules=["test"],
                )
            )
        )
        a, b = torch.randn(2, 7), torch.randn(6, 2)
        tensors.save_file({key: a, bkey: b}, p / "adapter_model.safetensors")
        expected += w * 2 * (b @ a)
        inputs.append((p, w))
    fused = tmp_path / "fused"
    fuse(inputs, fused)
    for rank in (4, 2):
        dest = tmp_path / f"rank{rank}"
        compress(fused, dest, rank, "shared")
        got = tensors.load_file(dest / "adapter_model.safetensors")
        u, s, v = torch.linalg.svd(expected, full_matrices=False)
        torch.testing.assert_close(
            got[bkey] @ got[key], (u[:, :rank] * s[:rank]) @ v[:rank], atol=2e-5, rtol=2e-5
        )
