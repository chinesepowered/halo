"""The offline-GRPO launcher without the network: its three steps and the job a dry run plans:
python -m pytest competition/grounded/test_hfjobs_grpo.py"""

import json
import logging
import sys

import hfjobs_grpo
import yaml
from hf_runs import ADAPTER_DIR, ROOT
from images import HALO_IMAGE

RECIPE = "competition/grounded/offline-grpo-inkling2-mini-grounded.yaml"


def test_the_job_merges_the_sft_adapter_trains_on_the_merge_and_folds_the_two():
    merge, train, fold = hfjobs_grpo.build_steps(["--max_steps=3"])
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
        "{out}/fold/checkpoint-0",
    ]
    # The merged model stays out of the uploaded output, and every step runs this checkout's Halo.
    assert not hfjobs_grpo.MERGED_PATH.startswith("/tmp/run/out")
    assert all(step["env"]["PYTHONPATH"] == hfjobs_grpo.TREE_ROOT for step in (merge, train, fold))


def test_the_spec_fetches_the_sft_adapter_places_the_rows_and_uploads_the_fold():
    spec = hfjobs_grpo.build_spec("grpo-run", "sft-run", [])
    assert spec["input_dirs"] == {"adapter": "runs/sft-run/adapter"}
    assert spec["inputs"] == {
        "grpo.jsonl": "runs/grpo-run/inputs/grpo.jsonl",
        "recipe.yaml": "runs/grpo-run/inputs/recipe.yaml",
    }
    assert spec["place"] == {hfjobs_grpo.DATA_PATH: "grpo.jsonl", hfjobs_grpo.RECIPE_PATH: "recipe.yaml"}
    assert spec["adapter_from"] == "{out}/fold"


def test_the_recipe_trains_the_merge_on_the_rows_the_job_places_with_the_sft_adapters_targets():
    grpo = yaml.safe_load((ROOT / RECIPE).read_text(encoding="utf-8"))
    sft = yaml.safe_load(
        (ROOT / "competition/grounded/sft-inkling2-mini-grounded-lora.yaml").read_text(encoding="utf-8")
    )
    assert grpo["model_name_or_path"] == hfjobs_grpo.MERGED_PATH
    assert grpo["dataset"] == [hfjobs_grpo.DATA_PATH]
    for key in ("lora_target_modules", "chat_template", "pad_token", "reasoning_effort_field"):
        assert grpo[key] == sft[key], key
    # SFT's trainer checkpoints by default and offline GRPO's does not: without it a row runs out of memory.
    assert grpo["gradient_checkpointing"] is True
    assert grpo["gradient_checkpointing_kwargs"] == sft["gradient_checkpointing_kwargs"]
    assert grpo["lora_alpha"] / grpo["lora_r"] == sft["lora_alpha"] / sft["lora_r"]


def test_a_dry_run_plans_the_training_image_and_uploads_nothing(tmp_path, monkeypatch, caplog):
    rows = tmp_path / "grpo.jsonl"
    rows.write_text("{}\n", encoding="utf-8")
    argv = ["--token-file", "unused", "--label", "grpo-run", "--adapter-run", "sft-run", "--recipe", RECIPE]
    argv += ["--data", str(rows), "--overrides", "--max_steps=3 --save_steps=3", "--dry-run"]
    monkeypatch.setattr(sys, "argv", ["hfjobs_grpo.py", *argv])
    with caplog.at_level(logging.INFO):
        hfjobs_grpo.main()
    plan = json.loads(caplog.records[-1].getMessage())
    assert plan["image"] == HALO_IMAGE and plan["recipe"] == RECIPE
    assert plan["spec"]["steps"][1]["command"][-2:] == ["--max_steps=3", "--save_steps=3"]
    assert "repo" not in plan["spec"] and "tree" not in plan["spec"]
