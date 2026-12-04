"""The HF Jobs general-check launcher without the network: its steps, the job a dry run plans, and the items a launch
uploads for a reply format the check reads no tool calls in: python -m pytest competition/grounded/test_hfjobs_general.py"""

import json
import logging
import sys

import general_check
import hfjobs_general
import pytest
from images import VLLM_IMAGE
from jsonl import read_jsonl, write_jsonl
from model_profiles import GEMMA4_26B_A4B, GPT_OSS_20B, INKLING2_MINI, QWEN3_5_4B

TASKS = ("math", "knowledge", "instruction_following", "tool_use")


def _items(tmp_path) -> str:
    path = tmp_path / "general_items.jsonl"
    write_jsonl(path, [{"id": f"{task}-{i}", "task": task} for i in range(2) for task in TASKS])
    return str(path)


def _main(monkeypatch, argv: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["hfjobs_general.py", "--token-file", "unused", *argv])
    hfjobs_general.main()


def _dry_run(monkeypatch, caplog, argv: list[str]) -> dict:
    with caplog.at_level(logging.INFO):
        _main(monkeypatch, ["--dry-run", *argv])
    return json.loads(caplog.records[-1].getMessage())


def test_each_step_runs_the_check_on_the_uploaded_items_into_its_own_directory():
    base, tuned = hfjobs_general.build_steps(QWEN3_5_4B.hub_id, {"base": [], "tuned": ["--adapter", "{in}/adapter"]})
    assert base == {
        "name": "base",
        "command": [
            "python3",
            "competition/grounded/general_eval.py",
            "--model",
            QWEN3_5_4B.hub_id,
            "--items",
            "{in}/general_items.jsonl",
            "--out",
            "{out}/base",
        ],
    }
    assert tuned["name"] == "tuned"
    assert tuned["command"][-4:] == ["--out", "{out}/tuned", "--adapter", "{in}/adapter"]


def test_a_dry_run_plans_the_base_and_the_fetched_adapter_on_every_item(tmp_path, monkeypatch, caplog):
    argv = ["--label", "general", "--model", QWEN3_5_4B.hub_id, "--items", _items(tmp_path)]
    argv += ["--adapter-run", "qwen4b-sft", "--step", "base=", "--step", "tuned=--adapter {in}/adapter --seeds 0"]
    plan = _dry_run(monkeypatch, caplog, argv)
    assert plan["image"] == VLLM_IMAGE
    assert plan["items"] == dict.fromkeys(TASKS, 2) and plan["left_out"] == {}
    spec = plan["spec"]
    assert spec["inputs"] == {"general_items.jsonl": "runs/general/inputs/general_items.jsonl"}
    assert spec["input_dirs"] == {"adapter": "runs/qwen4b-sft/adapter"}
    assert [step["name"] for step in spec["steps"]] == ["base", "tuned"]
    assert spec["steps"][1]["command"][-4:] == ["--adapter", "{in}/adapter", "--seeds", "0"]


def test_a_step_serves_the_adapter_exactly_when_the_job_fetches_it(tmp_path, monkeypatch, caplog):
    argv = ["--label", "x", "--model", QWEN3_5_4B.hub_id, "--items", _items(tmp_path), "--step", "base="]
    with pytest.raises(SystemExit, match="pass both or neither"):
        _dry_run(monkeypatch, caplog, [*argv, "--step", "tuned=--adapter {in}/adapter"])
    with pytest.raises(SystemExit, match="pass both or neither"):
        _dry_run(monkeypatch, caplog, [*argv, "--adapter-run", "qwen4b-sft"])


class _Api:
    """HfApi for a runs dataset that holds ``existing``."""

    existing: frozenset[str] = frozenset()

    def __init__(self, token: str) -> None:
        self.token = token

    def file_exists(self, repo: str, path: str, repo_type: str) -> bool:
        return path in self.existing


def _launch(monkeypatch, argv: list[str], existing: frozenset[str] = frozenset()) -> tuple[dict, dict]:
    """main() on fakes: the uploaded inputs (name: local path and its items) and the launched job's arguments."""
    uploads, launched = {}, {}

    def upload_input(api, repo, label, local, name):
        uploads[name] = (local, read_jsonl(local))

    monkeypatch.setattr(_Api, "existing", existing)
    monkeypatch.setattr(hfjobs_general, "HfApi", _Api)
    monkeypatch.setattr(hfjobs_general, "read_token", lambda path: "token")
    monkeypatch.setattr(hfjobs_general, "runs_repo", lambda api: "me/halo-kit-runs")
    monkeypatch.setattr(hfjobs_general, "upload_tree", lambda api, repo: "trees/grounded-x.tar.gz")
    monkeypatch.setattr(hfjobs_general, "upload_input", upload_input)
    monkeypatch.setattr(hfjobs_general, "launch", lambda api, **kwargs: launched.update(kwargs))
    _main(monkeypatch, argv)
    return uploads, launched


def test_a_format_the_check_reads_no_calls_in_uploads_its_items_without_the_tool_items(tmp_path, monkeypatch):
    monkeypatch.delitem(general_check.CALL_READERS, "inkling2")
    items = _items(tmp_path)
    uploads, launched = _launch(
        monkeypatch, ["--label", "ink", "--model", INKLING2_MINI.hub_id, "--items", items, "--step", "base="]
    )
    local, uploaded = uploads["general_items.jsonl"]
    assert local != items
    assert [item["task"] for item in uploaded] == [task for _ in range(2) for task in TASKS if task != "tool_use"]
    assert launched["spec"]["tree"] == "trees/grounded-x.tar.gz" and launched["token"] == "token"
    # A format the check reads calls in uploads the items file as it is.
    for model in (QWEN3_5_4B.hub_id, GPT_OSS_20B.hub_id, GEMMA4_26B_A4B.hub_id):
        uploads, _ = _launch(monkeypatch, ["--label", "x", "--model", model, "--items", items, "--step", "base="])
        assert uploads["general_items.jsonl"] == (items, read_jsonl(items))


def test_a_missing_adapter_fails_before_any_upload(tmp_path, monkeypatch):
    argv = ["--label", "x", "--model", QWEN3_5_4B.hub_id, "--items", _items(tmp_path), "--adapter-run", "none"]
    argv += ["--step", "tuned=--adapter {in}/adapter"]
    with pytest.raises(SystemExit, match="runs/none/adapter/adapter_config.json"):
        _launch(monkeypatch, argv)
    uploads, launched = _launch(monkeypatch, argv, frozenset({"runs/none/adapter/adapter_config.json"}))
    assert launched["spec"]["input_dirs"] == {"adapter": "runs/none/adapter"} and "general_items.jsonl" in uploads
