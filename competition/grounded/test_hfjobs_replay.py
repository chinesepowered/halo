"""The HF Jobs replay launcher without the network: its one step, the job a dry run plans, and a prompt file it refuses
before any upload: python -m pytest competition/grounded/test_hfjobs_replay.py"""

import json
import logging
import sys

import hfjobs_replay
import pytest
from jsonl import write_jsonl
from model_profiles import QWEN3_5_4B


def test_the_step_samples_the_uploaded_prompts_into_the_run_output():
    (step,) = hfjobs_replay.build_steps(QWEN3_5_4B.hub_id, QWEN3_5_4B.recipe, ["--max-tokens", "2048"])
    assert step == {
        "name": "replay",
        "command": [
            "python3",
            "competition/grounded/sample_replay.py",
            "--model",
            QWEN3_5_4B.hub_id,
            "--config",
            QWEN3_5_4B.recipe,
            "--prompts",
            "{in}/replay_prompts.jsonl",
            "--out",
            "{out}/replay_sft.jsonl",
            "--max-tokens",
            "2048",
        ],
    }


def _dry_run(monkeypatch, caplog, argv: list[str]) -> dict:
    monkeypatch.setattr(sys, "argv", ["hfjobs_replay.py", "--token-file", "unused", "--dry-run", *argv])
    with caplog.at_level(logging.INFO):
        hfjobs_replay.main()
    return json.loads(caplog.records[-1].getMessage())


def test_a_dry_run_plans_the_profile_recipe_and_counts_the_strata(tmp_path, monkeypatch, caplog):
    prompts = [{"id": f"p{i}", "stratum": "chat" if i % 3 else "math", "prompt": f"Prompt {i}?"} for i in range(6)]
    write_jsonl(tmp_path / "prompts.jsonl", prompts)
    argv = ["--label", "qwen-replay", "--model", QWEN3_5_4B.hub_id, "--prompts", str(tmp_path / "prompts.jsonl")]
    plan = _dry_run(monkeypatch, caplog, argv)
    assert plan["prompts"] == {"math": 2, "chat": 4}
    assert plan["spec"]["inputs"] == {"replay_prompts.jsonl": "runs/qwen-replay/inputs/replay_prompts.jsonl"}
    assert plan["spec"]["steps"] == hfjobs_replay.build_steps(QWEN3_5_4B.hub_id, QWEN3_5_4B.recipe, [])
    assert plan["image"] == "public.ecr.aws/whitecircle/halo:vllm-0.32.0" and plan["flavor"] == "h200"


def test_a_prompt_file_with_a_repeated_id_fails_before_any_upload(tmp_path, monkeypatch, caplog):
    write_jsonl(tmp_path / "prompts.jsonl", [{"id": "p", "prompt": "A?"}, {"id": "p", "prompt": "B?"}])
    argv = ["--label", "x", "--model", QWEN3_5_4B.hub_id, "--prompts", str(tmp_path / "prompts.jsonl")]
    with pytest.raises(ValueError, match="ids repeat"):
        _dry_run(monkeypatch, caplog, argv)
