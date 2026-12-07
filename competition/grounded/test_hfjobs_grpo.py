"""The offline-GRPO launcher without the network: its three steps and the job a dry run plans:
python -m pytest competition/grounded/test_hfjobs_grpo.py"""

import json
import logging
import sys

import hfjobs_grpo
import pytest
import yaml
from hf_runs import ADAPTER_DIR, ROOT
from images import HALO_IMAGE
from model_profiles import INKLING2_MINI, QWEN3_5_4B

RECIPE = "competition/grounded/offline-grpo-inkling2-mini-grounded.yaml"
PASS2_RECIPE = "competition/grounded/offline-grpo-inkling2-mini-grounded-pass2.yaml"
GPT_OSS_RECIPE = "competition/grounded/offline-grpo-gpt-oss-20b-grounded.yaml"
GPT_OSS_PASS2_RECIPE = "competition/grounded/offline-grpo-gpt-oss-20b-grounded-pass2.yaml"
MINISTRAL_RECIPE = "competition/grounded/offline-grpo-ministral3-8b-grounded.yaml"
# The recipes the job trains, each with the SFT recipe of the adapter it continues.
SFT_RECIPES = {
    RECIPE: "competition/grounded/sft-inkling2-mini-grounded-lora.yaml",
    GPT_OSS_RECIPE: "competition/grounded/sft-gpt-oss-20b-grounded-lora.yaml",
    MINISTRAL_RECIPE: "competition/grounded/sft-ministral3-8b-grounded-lora.yaml",
}


def test_the_job_merges_the_sft_adapter_trains_on_the_merge_and_folds_the_two():
    merge, train, fold = hfjobs_grpo.build_steps(QWEN3_5_4B.hub_id, ["--max_steps=3"])
    assert [merge["name"], train["name"], fold["name"]] == ["merge", "train", "fold"]
    assert merge["command"][1] == "scripts/after_training/merge_peft_adapters.py"
    assert merge["command"][2:] == [
        "--adapter_dir",
        ADAPTER_DIR,
        "--output_dir",
        hfjobs_grpo.MERGED_PATH,
        "--streaming",
    ]
    assert train["command"][1:] == [
        "scripts/training/grpo/offline.py",
        hfjobs_grpo.RECIPE_PATH,
        "--output_dir={out}/train",
        f"--model_name_or_path={hfjobs_grpo.MERGED_PATH}",
        "--max_steps=3",
    ]
    assert fold["command"][1:] == [
        "competition/grounded/concat_lora.py",
        "--first",
        ADAPTER_DIR,
        "--second",
        "{out}/train",
        "--out",
        hfjobs_grpo.FOLDED_PATH,
    ]
    # The merged model stays out of the uploaded output, and every step runs this checkout's Halo.
    assert not hfjobs_grpo.MERGED_PATH.startswith("/tmp/run/out")
    assert all(step["env"]["PYTHONPATH"] == hfjobs_grpo.TREE_ROOT for step in (merge, train, fold))


def test_inkling_2_mini_also_writes_the_folded_adapters_engine_copy():
    *_, fold, engine = hfjobs_grpo.build_steps(INKLING2_MINI.hub_id, [])
    assert fold["name"] == "fold" and engine["name"] == "engine"
    assert engine["command"][1:] == [
        "competition/grounded/engine_adapter.py",
        "--model",
        INKLING2_MINI.hub_id,
        "--adapter",
        hfjobs_grpo.FOLDED_PATH,
        "--out",
        "{out}/engine",
    ]
    assert hfjobs_grpo.FOLDED_PATH.startswith("{out}/fold/checkpoint-")


def test_the_spec_fetches_the_sft_adapter_places_the_rows_and_uploads_the_fold():
    spec = hfjobs_grpo.build_spec("grpo-run", INKLING2_MINI.hub_id, "sft-run", [])
    assert spec["input_dirs"] == {"adapter": "runs/sft-run/adapter"}
    assert spec["inputs"] == {
        "grpo.jsonl": "runs/grpo-run/inputs/grpo.jsonl",
        "recipe.yaml": "runs/grpo-run/inputs/recipe.yaml",
    }
    assert spec["place"] == {hfjobs_grpo.DATA_PATH: "grpo.jsonl", hfjobs_grpo.RECIPE_PATH: "recipe.yaml"}
    assert spec["adapter_from"] == "{out}/fold"


@pytest.mark.parametrize(("recipe", "sft_recipe"), SFT_RECIPES.items(), ids=lambda path: path.rsplit("/", 1)[-1])
def test_the_recipe_trains_the_merge_with_the_sft_adapters_targets(recipe, sft_recipe):
    grpo = yaml.safe_load((ROOT / recipe).read_text(encoding="utf-8"))
    sft = yaml.safe_load((ROOT / sft_recipe).read_text(encoding="utf-8"))
    assert grpo["model_name_or_path"] == hfjobs_grpo.MERGED_PATH
    # Each key that shapes the render or the forward is the SFT recipe's, or unset in both: gpt-oss's recipes set the
    # attention and the sinks, Inkling's leave them.
    for key in (
        "lora_target_modules",
        "chat_template",
        "pad_token",
        "reasoning_effort_field",
        "attn_implementation",
        "reset_sinks",
    ):
        assert grpo.get(key) == sft.get(key), key
    # SFT's trainer checkpoints by default and offline GRPO's does not: without it a row runs out of memory.
    assert grpo["gradient_checkpointing"] is True
    assert grpo.get("gradient_checkpointing_kwargs") == sft.get("gradient_checkpointing_kwargs")
    assert grpo["lora_alpha"] / grpo["lora_r"] == sft["lora_alpha"] / sft["lora_r"]


@pytest.mark.parametrize(
    ("first_recipe", "second_recipe"),
    [(RECIPE, PASS2_RECIPE), (GPT_OSS_RECIPE, GPT_OSS_PASS2_RECIPE)],
    ids=lambda path: path.rsplit("/", 1)[-1],
)
def test_the_second_pass_trains_as_the_first_on_its_own_rows(first_recipe, second_recipe):
    first, second = (
        yaml.safe_load((ROOT / recipe).read_text(encoding="utf-8")) for recipe in (first_recipe, second_recipe)
    )
    assert first["dataset"] != second["dataset"]
    assert {k: v for k, v in second.items() if k != "dataset"} == {k: v for k, v in first.items() if k != "dataset"}


def test_a_dry_run_plans_the_training_image_and_uploads_nothing(tmp_path, monkeypatch, caplog):
    rows = tmp_path / "grpo.jsonl"
    rows.write_text("{}\n", encoding="utf-8")
    argv = ["--token-file", "unused", "--label", "grpo-run", "--model", INKLING2_MINI.hub_id]
    argv += ["--adapter-run", "sft-run", "--recipe", RECIPE]
    argv += ["--data", str(rows), "--overrides", "--max_steps=3 --save_steps=3", "--dry-run"]
    monkeypatch.setattr(sys, "argv", ["hfjobs_grpo.py", *argv])
    with caplog.at_level(logging.INFO):
        hfjobs_grpo.main()
    plan = json.loads(caplog.records[-1].getMessage())
    assert plan["image"] == HALO_IMAGE and plan["recipe"] == RECIPE
    assert plan["spec"]["steps"][1]["command"][-2:] == ["--max_steps=3", "--save_steps=3"]
    assert "repo" not in plan["spec"] and "tree" not in plan["spec"]
