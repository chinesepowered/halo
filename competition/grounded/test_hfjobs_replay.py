"""The HF Jobs replay launcher without the network: its one step, the job a dry run plans, the prompts it uploads
(strata kept, tool prompts left out where no reader reads the calls) and a prompt file it refuses before any upload:
python -m pytest competition/grounded/test_hfjobs_replay.py"""

import json
import logging
import sys

import general_check
import hfjobs_replay
import pytest
from jsonl import read_jsonl, write_jsonl
from model_profiles import INKLING2_MINI, MINISTRAL_3_8B, QWEN3_5_4B

TOOLS = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]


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
    assert plan["image"] == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0" and plan["flavor"] == "h200"


def test_a_prompt_file_with_a_repeated_id_fails_before_any_upload(tmp_path, monkeypatch, caplog):
    write_jsonl(tmp_path / "prompts.jsonl", [{"id": "p", "prompt": "A?"}, {"id": "p", "prompt": "B?"}])
    argv = ["--label", "x", "--model", QWEN3_5_4B.hub_id, "--prompts", str(tmp_path / "prompts.jsonl")]
    with pytest.raises(ValueError, match="ids repeat"):
        _dry_run(monkeypatch, caplog, argv)


def _mixed_prompts(path) -> list[dict]:
    prompts = [{"id": f"c{i}", "stratum": "chat", "prompt": f"Prompt {i}?"} for i in range(3)]
    prompts += [{"id": f"t{i}", "stratum": "tool_use", "prompt": f"Call f {i}.", "tools": TOOLS} for i in range(2)]
    write_jsonl(path, prompts)
    return prompts


def test_strata_keep_only_the_named_strata(tmp_path, monkeypatch, caplog):
    _mixed_prompts(tmp_path / "prompts.jsonl")
    argv = ["--label", "m", "--model", MINISTRAL_3_8B.hub_id, "--prompts", str(tmp_path / "prompts.jsonl")]
    plan = _dry_run(monkeypatch, caplog, [*argv, "--strata", "tool_use"])
    assert plan["prompts"] == {"tool_use": 2} and plan["left_out"] == {"chat": 3}
    assert _dry_run(monkeypatch, caplog, argv)["left_out"] == {}


def test_tool_prompts_stay_out_where_no_reader_reads_the_calls(tmp_path, monkeypatch, caplog):
    monkeypatch.delitem(general_check.CALL_READERS, "inkling2")
    _mixed_prompts(tmp_path / "prompts.jsonl")
    argv = ["--label", "i", "--model", INKLING2_MINI.hub_id, "--prompts", str(tmp_path / "prompts.jsonl")]
    plan = _dry_run(monkeypatch, caplog, argv)
    assert plan["prompts"] == {"chat": 3} and plan["left_out"] == {"tool_use": 2}
    with pytest.raises(SystemExit, match="no prompt is left"):
        _dry_run(monkeypatch, caplog, [*argv, "--strata", "tool_use"])


def test_a_stratum_the_prompts_do_not_hold_fails_before_any_upload(tmp_path, monkeypatch, caplog):
    _mixed_prompts(tmp_path / "prompts.jsonl")
    argv = ["--label", "m", "--model", MINISTRAL_3_8B.hub_id, "--prompts", str(tmp_path / "prompts.jsonl")]
    with pytest.raises(SystemExit, match=r"no stratum \['tool_us'\]"):
        _dry_run(monkeypatch, caplog, [*argv, "--strata", "tool_us"])


class _Api:
    def __init__(self, token):
        self.token = token


def test_the_job_gets_the_selected_prompts_only(tmp_path, monkeypatch):
    monkeypatch.delitem(general_check.CALL_READERS, "inkling2")
    prompts = _mixed_prompts(tmp_path / "prompts.jsonl")
    uploaded, launched = {}, {}

    def upload_input(api, repo, label, local, name):
        uploaded[name] = read_jsonl(local)
        return f"runs/{label}/inputs/{name}"

    monkeypatch.setattr(hfjobs_replay, "read_token", lambda path: "token")
    monkeypatch.setattr(hfjobs_replay, "HfApi", _Api)
    monkeypatch.setattr(hfjobs_replay, "runs_repo", lambda api: "someone/runs")
    monkeypatch.setattr(hfjobs_replay, "upload_tree", lambda api, repo: "trees/grounded-x.tar.gz")
    monkeypatch.setattr(hfjobs_replay, "upload_input", upload_input)
    monkeypatch.setattr(hfjobs_replay, "launch", lambda api, **kwargs: launched.update(kwargs))
    argv = ["hfjobs_replay.py", "--token-file", "unused", "--label", "g", "--model", INKLING2_MINI.hub_id]
    monkeypatch.setattr(sys, "argv", [*argv, "--prompts", str(tmp_path / "prompts.jsonl")])
    hfjobs_replay.main()
    assert uploaded == {"replay_prompts.jsonl": prompts[:3]}
    assert launched["spec"]["tree"] == "trees/grounded-x.tar.gz" and launched["label"] == "g"
    argv[6] = MINISTRAL_3_8B.hub_id
    monkeypatch.setattr(sys, "argv", [*argv, "--prompts", str(tmp_path / "prompts.jsonl")])
    hfjobs_replay.main()
    assert uploaded == {"replay_prompts.jsonl": prompts}
