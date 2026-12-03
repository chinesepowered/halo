"""The HF Jobs plumbing without the network: what a tree holds and its name, the job runner's steps and checkpoint
handling, and the job specs both launchers build: python -m pytest competition/grounded/test_hf_runs.py"""

import pathlib

import hf_job
import hfjobs_eval
import hfjobs_train
import pytest
from hf_runs import ROOT, job_tag, tree_digest, tree_files


def _checkout(root: pathlib.Path) -> None:
    for name, text in {
        "halo/a.py": "a",
        "competition/grounded/b.py": "b",
        ".git/HEAD": "ref",
        "halo/__pycache__/a.cpython-312.pyc": "x",
        ".ruff_cache/x": "y",
        "run.log": "log",
    }.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


def test_a_tree_holds_the_checkout_without_git_caches_or_logs(tmp_path):
    _checkout(tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in tree_files(tmp_path)] == [
        "competition/grounded/b.py",
        "halo/a.py",
    ]


def test_a_tree_is_named_by_its_paths_and_bytes(tmp_path):
    _checkout(tmp_path)
    before = tree_digest(tmp_path, tree_files(tmp_path))
    (tmp_path / "run.log").write_text("another log")
    assert tree_digest(tmp_path, tree_files(tmp_path)) == before
    (tmp_path / "halo/a.py").write_text("changed")
    assert tree_digest(tmp_path, tree_files(tmp_path)) != before


def test_job_tags_keep_only_what_hf_jobs_accepts():
    assert job_tag("qwen-base-0.8b") == "qwen-base-0_8b"
    assert len(job_tag("x" * 100)) == 60


def test_the_runner_keeps_only_the_newest_checkpoint(tmp_path):
    output = tmp_path / "train"
    for step in (50, 100, 7):
        (output / f"checkpoint-{step}").mkdir(parents=True)
        (output / f"checkpoint-{step}" / "adapter_model.safetensors").write_text(str(step))
    (output / "trainer_log.jsonl").write_text("{}")
    assert hf_job.keep_newest_checkpoint(output, tmp_path / "adapter") == "checkpoint-100"
    assert (tmp_path / "adapter" / "adapter_model.safetensors").read_text() == "100"
    assert sorted(p.name for p in output.iterdir()) == ["trainer_log.jsonl"]
    assert hf_job.keep_newest_checkpoint(tmp_path / "empty", tmp_path / "none") is None


def test_a_step_runs_with_its_env_and_tees_to_its_log(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_job, "OUT", tmp_path)
    step = {"name": "s", "command": ["bash", "-c", "echo $MARK {out}; exit 3"], "env": {"MARK": "in-{in}"}}
    assert hf_job._run_step(step, tmp_path, {"PATH": "/usr/bin:/bin"}) == 3
    assert (tmp_path / "s.log").read_text() == f"in-{hf_job.IN} {tmp_path}\n"


def test_the_eval_job_scores_each_step_then_reports_it():
    steps = hfjobs_eval.build_steps(
        "Qwen/Qwen3.5-4B", ["standard", "hard"], {"off": ["--latency-probe", "20"]}, adapter=False
    )
    assert [s["name"] for s in steps] == ["off", "off.report"]
    assert steps[0]["command"][:4] == ["bash", "competition/grounded/run_eval.sh", "--model", "Qwen/Qwen3.5-4B"]
    assert steps[0]["command"][-4:] == ["--out", "{out}/off", "--latency-probe", "20"]
    assert "{out}/off/Qwen3.5-4B" in steps[1]["command"]
    assert steps[1]["continue_on_error"]
    served = hfjobs_eval.build_steps("Qwen/Qwen3.5-4B", ["all"], {"tuned": []}, adapter=True)
    assert served[0]["command"][-2:] == ["--adapter", "{in}/adapter"]
    assert "{out}/tuned/adapter" in served[1]["command"]


def test_the_train_job_fills_the_recipe_dataset_path_and_trains_from_the_tree(tmp_path):
    recipe = ROOT / "competition/grounded/sft-qwen3.8-27b-grounded-lora.yaml"
    assert hfjobs_train.recipe_data_paths(recipe) == ["/ftmeta/data/sft_train_qwen3.8-27b.jsonl"]
    (tmp_path / "hub.yaml").write_text("dataset:\n- HuggingFaceH4/ultrachat_200k@train_sft\n")
    with pytest.raises(SystemExit, match="no local dataset path"):
        hfjobs_train.recipe_data_paths(tmp_path / "hub.yaml")
    (step,) = hfjobs_train.build_steps("competition/grounded/x.yaml", ["--max_steps=3"])
    assert step["command"] == [
        "python",
        "scripts/training/sft.py",
        "competition/grounded/x.yaml",
        "--output_dir={out}/train",
        "--max_steps=3",
    ]
    assert step["env"]["PYTHONPATH"] == hfjobs_train.TREE_ROOT
