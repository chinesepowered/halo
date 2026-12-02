#!/usr/bin/env python
"""Muse Glimmer's family page, held to the code: what the loader refuses before any weight read, what the LoRA recipe's
regex and marker select, and a tiny model's LoRA step through ``DistributedSFTTrainer`` to its merged export."""

import re

import pytest
import torch
import yaml
from datasets import Dataset
from peft import LoraConfig
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
from trl import SFTConfig

from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE
from halo.checkpoint.tools.adapter_merge import merge_peft_adapter
from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
from halo.data.pipeline.text_rows import tokenize_training_row
from halo.distributed.context_parallel.config import CPConfigError
from halo.distributed.tensor_parallel.parallelize_attention import validate_tp_head_divisibility
from halo.model_loading.parallel.loader import load_distributed_model
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.models import TINY_MUSE_GLIMMER_CONFIG, TINY_MUSE_GLIMMER_TEXT_CONFIG
from tests.common.parallelism import make_parallelism_config
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import word_level_tokenizer
from tests.common.tokenizers import load_cached_tokenizer, resolve_cached_eos_token_ids
from tests.common.trained_spans import trained_pieces

_RECIPE = yaml.safe_load(
    (REPO_ROOT / "examples" / "sft" / "muse_glimmer" / "muse-glimmer-30b-ultrachat-lora.yaml").read_text()
)
_TARGETS = _RECIPE["lora_target_modules"]
_NAME_LIST = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# A cap the logits stay under, so a step's gradient reaches the adapters.
_TRAINABLE_CONFIG = {
    **TINY_MUSE_GLIMMER_CONFIG,
    "text_config": {**TINY_MUSE_GLIMMER_TEXT_CONFIG, "final_logit_softcapping": 20.0},
}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    directory = tmp_path_factory.mktemp("muse_glimmer")
    torch.manual_seed(0)
    MuseGlimmerForConditionalGeneration(MuseGlimmerConfig(**_TRAINABLE_CONFIG)).save_pretrained(directory)
    word_level_tokenizer().save_pretrained(directory)
    return str(directory)


@pytest.mark.parametrize(
    ("topology", "axes", "load", "refusal", "message"),
    [
        ((1, 1), {}, {"text_only_model": True}, ValueError, r"maps no text-only \*ForCausalLM class"),
        ((2, 2), {"cp_size": 2}, {}, CPConfigError, "Ulysses CP only supports specific attention"),
        ((4, 2), {"pp_size": 2}, {}, ValueError, "MuseGlimmerTextModel is not registered for pipeline parallelism"),
        ((4, 4), {"tp_size": 4}, {}, ValueError, r"num_key_value_heads \(2\) divisible by"),
    ],
    ids=["text_only", "cp", "pp", "tp_past_the_kv_heads"],
)
def test_the_loader_refuses_what_the_family_page_says(checkpoint, topology, axes, load, refusal, message):
    world_size, gpus_per_node = topology
    parallelism_config = make_parallelism_config(world_size=world_size, gpus_per_node=gpus_per_node, **axes)
    with pytest.raises(refusal, match=message):
        load_distributed_model(
            checkpoint, parallelism_config, trust_remote_code=False, attn_implementation="sdpa", **load
        )


def test_tensor_parallel_size_two_divides_the_releases_heads():
    text = MuseGlimmerConfig().text_config
    assert text.base_model_tp_plan and text.num_key_value_heads == 2
    validate_tp_head_divisibility(text, 2)


def test_the_recipes_regex_targets_the_language_models_projections_alone():
    with torch.device("meta"):
        model = MuseGlimmerForConditionalGeneration(MuseGlimmerConfig())
    linears = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)]
    targeted = [name for name in linears if re.fullmatch(_TARGETS, name)]
    assert len(targeted) == 364 == 7 * model.config.text_config.num_hidden_layers
    assert all(".language_model." in name and ".self_attn.gate_proj" not in name for name in targeted)
    by_name = [name for name in linears if name.rsplit(".", 1)[-1] in _NAME_LIST]
    assert len(by_name) - len(targeted) == 202


def test_the_recipes_marker_trains_each_answer_through_eot():
    name, revision = _RECIPE["model_name_or_path"], _RECIPE["model_revision"]
    marker = _RECIPE["assistant_message_template"]
    tokenizer = load_cached_tokenizer(name, revision=revision)
    eos_token_ids = resolve_cached_eos_token_ids(name, tokenizer, revision=revision)
    conversation = [{"role": role, "content": f"{role[0]}{turn}"} for turn in (1, 2) for role in ("user", "assistant")]
    row = tokenize_training_row({"messages": conversation}, tokenizer, eos_token_ids, conversation_field="messages")
    collator = DataCollatorForCompletionOnlyLM(
        response_prompt_template=marker, tokenizer=tokenizer, eos_token_ids=eos_token_ids
    )
    labels = collator([{"input_ids": row["input_ids"]}])["labels"][0].tolist()
    pieces = trained_pieces(tokenizer, row["input_ids"], labels)
    assert [piece.removeprefix(marker) for piece in pieces] == ["a1<|eot|>", "a2<|eot|>"]


def test_a_lora_step_on_the_recipes_targets_reaches_the_merged_export(checkpoint, tmp_path):
    """Train, save, merge, reload: the adapter holds the recipe's targets and the merged model scores as it did."""
    torch.manual_seed(0)
    adapter_dir, merged_dir = tmp_path / "adapter", tmp_path / "merged"
    rows = [[5 + (3 * row + position) % 200 for position in range(12)] for row in range(4)]
    trainer = DistributedSFTTrainer(
        model=AutoModelForImageTextToText.from_pretrained(checkpoint, dtype=torch.float32),
        args=SFTConfig(
            output_dir=str(tmp_path / "run"),
            use_cpu=True,
            bf16=False,
            learning_rate=0.1,
            per_device_train_batch_size=2,
            max_steps=1,
            gradient_checkpointing_kwargs=_RECIPE["gradient_checkpointing_kwargs"],
            use_liger_kernel=False,
            dataloader_num_workers=0,
            save_strategy="no",
            report_to="none",
        ),
        train_dataset=Dataset.from_dict({"input_ids": rows}),
        processing_class=word_level_tokenizer(),
        peft_config=LoraConfig(r=2, target_modules=_TARGETS, task_type="CAUSAL_LM"),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
    )
    trainer.train()
    trainer.save_model(str(adapter_dir))

    saved = {name.split(".lora_")[0] for name in load_file(adapter_dir / ADAPTER_SAFETENSORS_FILE)}
    assert len(saved) == 7 * TINY_MUSE_GLIMMER_TEXT_CONFIG["num_hidden_layers"]
    assert all(re.fullmatch(_TARGETS, name.removeprefix("base_model.model.")) for name in saved)

    merge_peft_adapter(adapter_dir=str(adapter_dir), output_dir=str(merged_dir), dtype=torch.float32)
    ids = torch.tensor(rows[:1])
    with torch.no_grad():
        adapted = trainer.model.eval()(input_ids=ids).logits
        merged = AutoModelForImageTextToText.from_pretrained(merged_dir, dtype=torch.float32).eval()(input_ids=ids)
        base = AutoModelForImageTextToText.from_pretrained(checkpoint, dtype=torch.float32).eval()(input_ids=ids)
    assert (merged.logits - adapted).abs().max() < 1e-5
    assert (base.logits - adapted).abs().max() > 1e-1, "premise: the step moved the adapters"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
