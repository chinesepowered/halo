"""Folding two sequential LoRA adapters into one: python -m pytest competition/grounded/test_concat_lora.py"""

import json
import sys

import concat_lora
import pytest
import torch
from safetensors.torch import save_file

MODULES = ("base_model.model.layers.0.self_attn.q_proj", "base_model.model.layers.0.mlp.down_proj")


def _adapter(tmp_path, name: str, rank: int, alpha: int, seed: int, modules=MODULES, **config) -> tuple:
    generator = torch.Generator().manual_seed(seed)
    weights = {}
    for module in modules:
        weights[f"{module}.lora_A.weight"] = torch.randn(rank, 6, generator=generator)
        weights[f"{module}.lora_B.weight"] = torch.randn(5, rank, generator=generator)
    directory = tmp_path / name
    directory.mkdir()
    (directory / concat_lora.ADAPTER_CONFIG).write_text(json.dumps({"r": rank, "lora_alpha": alpha, **config}))
    save_file(weights, str(directory / concat_lora.ADAPTER_WEIGHTS))
    return directory, weights


def _delta(weights: dict, module: str, scale: float) -> torch.Tensor:
    return scale * weights[f"{module}.lora_B.weight"] @ weights[f"{module}.lora_A.weight"]


@pytest.mark.parametrize(("rslora", "scale1"), [(False, 2.0), (True, 4.0)])
def test_the_folded_adapter_reproduces_the_sum_of_both_deltas(monkeypatch, tmp_path, rslora, scale1):
    first, weights1 = _adapter(
        tmp_path, "sft", rank=4, alpha=8, seed=0, base_model_name_or_path="hub/base", use_rslora=rslora
    )
    second, weights2 = _adapter(tmp_path, "grpo", rank=2, alpha=4, seed=1, base_model_name_or_path="/merged")
    out = tmp_path / "folded"
    monkeypatch.setattr(
        sys, "argv", ["concat_lora.py", "--first", str(first), "--second", str(second), "--out", str(out)]
    )

    concat_lora.main()

    config, folded = concat_lora.read_adapter(out)
    assert config["r"] == 6 and config["lora_alpha"] == 6 and config["base_model_name_or_path"] == "hub/base"
    assert config["use_rslora"] is False
    for module in MODULES:
        expected = _delta(weights1, module, scale1) + _delta(weights2, module, 2.0)
        assert torch.allclose(_delta(folded, module, 1.0), expected, atol=1e-5)


def test_adapters_of_different_modules_are_refused(tmp_path):
    first = concat_lora.read_adapter(_adapter(tmp_path, "a", rank=2, alpha=4, seed=0)[0])
    second = concat_lora.read_adapter(_adapter(tmp_path, "b", rank=2, alpha=4, seed=1, modules=MODULES[:1])[0])
    with pytest.raises(ValueError, match="different modules"):
        concat_lora.fold(first, second)


def test_a_rank_pattern_is_refused(tmp_path):
    directory = _adapter(tmp_path, "a", rank=2, alpha=4, seed=0, rank_pattern={"q_proj": 8})[0]
    with pytest.raises(ValueError, match="rank_pattern is set"):
        concat_lora.read_adapter(directory)


def test_a_non_lora_tensor_is_refused(tmp_path):
    directory, weights = _adapter(tmp_path, "a", rank=2, alpha=4, seed=0)
    save_file(
        {**weights, "base_model.model.lm_head.weight": torch.zeros(3, 3)}, str(directory / "adapter_model.safetensors")
    )
    with pytest.raises(ValueError, match="other than LoRA factors"):
        concat_lora.read_adapter(directory)


def test_a_training_output_directory_folds_its_newest_checkpoint(monkeypatch, tmp_path):
    first, weights1 = _adapter(tmp_path, "sft", rank=4, alpha=8, seed=0, base_model_name_or_path="hub/base")
    run = tmp_path / "train"
    run.mkdir()
    older, _ = _adapter(run, "checkpoint-20", rank=2, alpha=4, seed=1)
    newest, weights2 = _adapter(run, "checkpoint-100", rank=2, alpha=4, seed=2)
    (run / "checkpoint-7").mkdir()
    out = tmp_path / "folded"
    monkeypatch.setattr(
        sys, "argv", ["concat_lora.py", "--first", str(first), "--second", str(run), "--out", str(out)]
    )

    concat_lora.main()

    assert concat_lora.adapter_directory(run) == newest and concat_lora.adapter_directory(older) == older
    _, folded = concat_lora.read_adapter(out)
    for module in MODULES:
        expected = _delta(weights1, module, 2.0) + _delta(weights2, module, 2.0)
        assert torch.allclose(_delta(folded, module, 1.0), expected, atol=1e-5)


def test_a_directory_with_no_adapter_and_no_checkpoint_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        concat_lora.adapter_directory(tmp_path)
