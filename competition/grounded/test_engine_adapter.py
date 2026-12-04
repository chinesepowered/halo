"""An adapter saved under transformers' names, rewritten as vLLM loads it, with tiny tensors and no vLLM:
python -m pytest competition/grounded/test_engine_adapter.py"""

import json
import sys

import engine_adapter
import pytest
import torch
from engine_adapter import ADAPTER_CONFIG, ADAPTER_WEIGHTS, resolve_engine_module, save_engine_adapter
from model_profiles import INKLING2_MINI
from safetensors.torch import load_file, save_file

# The five attention linears Halo's Inkling 2 recipes train, as PEFT keys them on layer 7 of Inkling-2-Mini.
TRAINED = {
    "q_proj.linear": "wq_du",
    "k_proj.linear": "wk_dv",
    "v_proj.linear": "wv_dv",
    "relative_position_bias.linear": "wr_du",
    "o_proj.linear": "wo_ud",
}
PEFT_LAYER = "base_model.model.model.language_model.layers.7.self_attn"
ENGINE_LAYER = "base_model.model.model.llm.layers.7.attn"


def _adapter(directory, modules: list[str], **config) -> dict[str, torch.Tensor]:
    """Write a rank-2 adapter on ``modules`` to ``directory``; returns its tensors."""
    tensors = {}
    for index, module in enumerate(modules):
        tensors[f"{module}.lora_A.weight"] = torch.full((2, 4), float(index), dtype=torch.bfloat16)
        tensors[f"{module}.lora_B.weight"] = torch.full((3, 2), float(-index), dtype=torch.bfloat16)
    directory.mkdir()
    save_file(tensors, directory / ADAPTER_WEIGHTS)
    settings = {"r": 2, "lora_alpha": 4, "target_modules": ".*self_attn.*", "rank_pattern": {}, "alpha_pattern": {}}
    (directory / ADAPTER_CONFIG).write_text(json.dumps(settings | config), encoding="utf-8")
    return tensors


def test_each_trained_attention_linear_goes_under_the_checkpoints_name(tmp_path):
    tensors = _adapter(tmp_path / "peft", [f"{PEFT_LAYER}.{name}" for name in TRAINED])
    save_engine_adapter(INKLING2_MINI.hub_id, str(tmp_path / "peft"), str(tmp_path / "engine"))
    saved = load_file(tmp_path / "engine" / ADAPTER_WEIGHTS)
    for name, stored in TRAINED.items():
        for side in ("A", "B"):
            assert torch.equal(
                saved[f"{ENGINE_LAYER}.{stored}.lora_{side}.weight"],
                tensors[f"{PEFT_LAYER}.{name}.lora_{side}.weight"],
            )
    assert len(saved) == len(tensors)
    config = json.loads((tmp_path / "engine" / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    assert config["target_modules"] == sorted(TRAINED.values())
    assert (config["r"], config["lora_alpha"]) == (2, 4)


@pytest.mark.parametrize(
    "module",
    [
        # The vision tower's attention, a projection's sconv, an MLP and an untrained attention part have no rename.
        "base_model.model.model.vision_tower.layers.0.self_attn.q_proj",
        f"{PEFT_LAYER}.k_proj.sconv",
        "base_model.model.model.language_model.layers.7.mlp.gate",
        f"{PEFT_LAYER}.o_proj.gate_proj",
    ],
)
def test_a_module_vllm_serves_no_lora_on_raises(tmp_path, module):
    _adapter(tmp_path / "peft", [f"{PEFT_LAYER}.q_proj.linear", module])
    with pytest.raises(ValueError, match="no ENGINE_RENAMES pattern"):
        save_engine_adapter(INKLING2_MINI.hub_id, str(tmp_path / "peft"), str(tmp_path / "engine"))
    assert not (tmp_path / "engine").exists()


def test_per_module_ranks_and_tensors_beside_the_adapter_raise(tmp_path):
    _adapter(tmp_path / "ranked", [f"{PEFT_LAYER}.q_proj.linear"], rank_pattern={"q_proj": 4})
    with pytest.raises(ValueError, match="per-module ranks or alphas"):
        save_engine_adapter(INKLING2_MINI.hub_id, str(tmp_path / "ranked"), str(tmp_path / "engine"))
    _adapter(tmp_path / "embedding", [f"{PEFT_LAYER}.q_proj.linear"])
    tensors = load_file(tmp_path / "embedding" / ADAPTER_WEIGHTS)
    save_file(
        tensors | {"base_model.model.lm_head.weight": torch.zeros(2, 2)}, tmp_path / "embedding" / ADAPTER_WEIGHTS
    )
    with pytest.raises(ValueError, match="no LoRA matrix"):
        save_engine_adapter(INKLING2_MINI.hub_id, str(tmp_path / "embedding"), str(tmp_path / "engine"))


def test_a_module_path_is_respelled_only_whole():
    # vLLM strips base_model.model. and maps model.llm. to model.: this lands on model.layers.12.attn.qkvr's wr_du.
    module = f"{PEFT_LAYER.replace('.7.', '.12.')}.relative_position_bias.linear"
    assert resolve_engine_module(INKLING2_MINI.hub_id, module) == "base_model.model.model.llm.layers.12.attn.wr_du"
    with pytest.raises(ValueError, match="no ENGINE_RENAMES pattern"):
        resolve_engine_module(INKLING2_MINI.hub_id, f"{PEFT_LAYER}.q_proj.linear.extra")


def test_the_command_line_writes_the_copy_for_the_adapters_own_base(tmp_path, monkeypatch):
    _adapter(
        tmp_path / "peft", [f"{PEFT_LAYER}.{name}" for name in TRAINED], base_model_name_or_path=INKLING2_MINI.hub_id
    )
    argv = ["engine_adapter.py", "--adapter", str(tmp_path / "peft"), "--out", str(tmp_path / "engine")]
    monkeypatch.setattr(sys, "argv", argv)
    engine_adapter.main()
    saved = load_file(tmp_path / "engine" / ADAPTER_WEIGHTS)
    assert {key.rpartition(".lora_")[0] for key in saved} == {f"{ENGINE_LAYER}.{name}" for name in TRAINED.values()}


def test_the_command_line_refuses_a_base_vllm_names_as_peft_does(tmp_path, monkeypatch):
    _adapter(tmp_path / "peft", [f"{PEFT_LAYER}.q_proj.linear"], base_model_name_or_path="Qwen/Qwen3.5-4B")
    argv = ["engine_adapter.py", "--adapter", str(tmp_path / "peft"), "--out", str(tmp_path / "engine")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="as it is"):
        engine_adapter.main()
    assert not (tmp_path / "engine").exists()
