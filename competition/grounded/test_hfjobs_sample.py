"""The HF Jobs sampling launcher without the network: its one step and the job a dry run plans:
python -m pytest competition/grounded/test_hfjobs_sample.py"""

import json
import logging
import sys

import hfjobs_sample
import pytest
from images import VLLM_IMAGE, VLLM_NIGHTLY_IMAGE
from model_profiles import GPT_OSS_20B, INKLING2_MINI, MINISTRAL_3_8B


def _item(item_id: str, split: str = "train") -> dict:
    return {"id": item_id, "split": split, "answerable": True}


def _write(path, items: list[dict]) -> str:
    path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    return str(path)


def test_the_step_samples_the_uploaded_items_into_the_run_output():
    (step,) = hfjobs_sample.build_steps(GPT_OSS_20B.hub_id, GPT_OSS_20B.recipe, ["--samples", "6"], exclude=True)
    assert step["name"] == "sample"
    assert step["command"] == [
        "python3",
        "competition/grounded/sample_grpo.py",
        "--model",
        GPT_OSS_20B.hub_id,
        "--config",
        GPT_OSS_20B.recipe,
        "--items",
        "{in}/items.jsonl",
        "--out",
        "{out}/rollouts.jsonl",
        "--exclude",
        "{in}/exclude.jsonl",
        "--samples",
        "6",
    ]
    (plain,) = hfjobs_sample.build_steps(GPT_OSS_20B.hub_id, GPT_OSS_20B.recipe, [], exclude=False)
    assert "--exclude" not in plain["command"] and "--adapter" not in plain["command"]
    (tuned,) = hfjobs_sample.build_steps(GPT_OSS_20B.hub_id, GPT_OSS_20B.recipe, [], exclude=False, adapter=True)
    assert tuned["command"][-2:] == ["--adapter", "{in}/adapter"]


def _dry_run(monkeypatch, caplog, argv: list[str]) -> dict:
    monkeypatch.setattr(sys, "argv", ["hfjobs_sample.py", "--token-file", "unused", "--dry-run", *argv])
    with caplog.at_level(logging.INFO):
        hfjobs_sample.main()
    return json.loads(caplog.records[-1].getMessage())


def test_a_dry_run_plans_the_profile_recipe_and_the_pool_less_its_exclusions(tmp_path, monkeypatch, caplog):
    items = _write(tmp_path / "items.jsonl", [_item("a"), _item("b"), _item("c", "hard_train")])
    exclude = _write(tmp_path / "exclude.jsonl", [_item("b")])
    plan = _dry_run(
        monkeypatch,
        caplog,
        ["--label", "pilot", "--model", MINISTRAL_3_8B.hub_id, "--items", items, "--exclude", exclude,
         "--flags", "--prompts 20 --samples 2"],
    )  # fmt: skip
    assert plan["image"] == VLLM_IMAGE and plan["pool"] == 2
    assert plan["spec"]["inputs"] == {"items.jsonl": "runs/pilot/inputs/items.jsonl",
                                      "exclude.jsonl": "runs/pilot/inputs/exclude.jsonl"}  # fmt: skip
    command = plan["spec"]["steps"][0]["command"]
    assert command[command.index("--config") + 1] == MINISTRAL_3_8B.recipe
    assert command[-4:] == ["--prompts", "20", "--samples", "2"]
    assert plan["spec"]["input_dirs"] == {}


def test_a_model_the_pinned_vllm_cannot_load_samples_in_the_image_that_serves_it(tmp_path, monkeypatch, caplog):
    items = _write(tmp_path / "items.jsonl", [_item("a")])
    plan = _dry_run(monkeypatch, caplog, ["--label", "ink", "--model", INKLING2_MINI.hub_id, "--items", items])
    assert plan["image"] == VLLM_NIGHTLY_IMAGE


def test_a_dry_run_on_a_training_run_fetches_its_adapter_and_samples_with_it(tmp_path, monkeypatch, caplog):
    items = _write(tmp_path / "items.jsonl", [_item("a")])
    argv = ["--label", "round2", "--model", GPT_OSS_20B.hub_id, "--items", items, "--adapter-run", "gptoss-sft"]
    plan = _dry_run(monkeypatch, caplog, argv)
    assert plan["spec"]["input_dirs"] == {"adapter": "runs/gptoss-sft/adapter"}
    command = plan["spec"]["steps"][0]["command"]
    assert command[command.index("--adapter") + 1] == "{in}/adapter"


def test_a_pool_outside_the_train_splits_or_a_missing_config_fails_before_any_upload(tmp_path, monkeypatch, caplog):
    held_out = _write(tmp_path / "eval.jsonl", [_item("e", "eval")])
    with pytest.raises(ValueError, match="train items only"):
        _dry_run(monkeypatch, caplog, ["--label", "x", "--model", GPT_OSS_20B.hub_id, "--items", held_out])
    items = _write(tmp_path / "items.jsonl", [_item("a")])
    with pytest.raises(SystemExit, match="no training YAML"):
        _dry_run(
            monkeypatch,
            caplog,
            ["--label", "x", "--model", GPT_OSS_20B.hub_id, "--items", items, "--config", "missing.yaml"],
        )
