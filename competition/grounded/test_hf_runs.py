"""The HF Jobs and Modal plumbing without the network: what a tree holds and its name, the job runner's steps and
checkpoint handling, the job specs both launchers build, and what a Modal launch hands its CLI:
python -m pytest competition/grounded/test_hf_runs.py"""

import json
import pathlib
import subprocess

import compare_replies
import hf_job
import hf_runs
import hfjobs_eval
import hfjobs_train
import published
import pytest
import recipes
import yaml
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
        "Qwen/Qwen3.5-4B",
        ["standard", "hard"],
        {"base": ["--limit", "40"], "zero": ["--limit", "40", "--adapter", "{in}/adapter"]},
    )
    assert [s["name"] for s in steps] == ["base", "base.report", "zero", "zero.report"]
    assert steps[0]["command"][:4] == ["bash", "competition/grounded/run_eval.sh", "--model", "Qwen/Qwen3.5-4B"]
    assert steps[0]["command"][-4:] == ["--out", "{out}/base", "--limit", "40"]
    assert "--adapter" not in steps[0]["command"]
    # Each report reads the directory eval.py names after what the step serves.
    assert "{out}/base/Qwen3.5-4B" in steps[1]["command"]
    assert "{out}/zero/adapter" in steps[3]["command"]
    assert steps[1]["continue_on_error"]


def test_the_eval_job_fetches_one_adapter_or_several_by_name():
    assert hfjobs_eval.adapter_dirs([]) == {}
    assert hfjobs_eval.adapter_dirs(["sft-run"]) == {"adapter": "runs/sft-run/adapter"}
    assert hfjobs_eval.adapter_dirs(["r2=sft-run", "r3=grpo-run"]) == {
        "r2": "runs/sft-run/adapter",
        "r3": "runs/grpo-run/adapter",
    }
    with pytest.raises(SystemExit, match="name each"):
        hfjobs_eval.adapter_dirs(["sft-run", "grpo-run"])
    # Two adapters served in one job report under their own directories.
    steps = hfjobs_eval.build_steps(
        "m/Model", ["fresh"], {"r2": ["--adapter", "{in}/r2"], "r3": ["--adapter", "{in}/r3"]}
    )
    assert "{out}/r2/r2" in steps[1]["command"] and "{out}/r3/r3" in steps[3]["command"]


def test_the_train_job_trains_the_recipe_or_a_copy_naming_the_uploaded_rows():
    recipe = "competition/grounded/sft-qwen3.5-4b-grounded-lora.yaml"
    plain = hfjobs_train.build_spec("run", recipe, [], data=False)
    assert plain["steps"][0]["command"][2] == recipe and "place" not in plain and "inputs" not in plain
    spec = hfjobs_train.build_spec("run", recipe, ["--max_steps=3"], data=True)
    assert spec["inputs"] == {"sft.jsonl": "runs/run/inputs/sft.jsonl", "recipe.yaml": "runs/run/inputs/recipe.yaml"}
    assert spec["place"] == {hfjobs_train.DATA_PATH: "sft.jsonl", hfjobs_train.RECIPE_PATH: "recipe.yaml"}
    (step,) = spec["steps"]
    assert step["command"] == [
        "python",
        "scripts/training/sft.py",
        hfjobs_train.RECIPE_PATH,
        "--output_dir={out}/train",
        "--max_steps=3",
    ]
    assert step["env"]["PYTHONPATH"] == hfjobs_train.TREE_ROOT and spec["adapter_from"] == "{out}/train"


def test_a_recipe_copy_names_only_the_local_rows():
    text = (ROOT / "competition/grounded/sft-ministral3-8b-grounded-lora.yaml").read_text()
    original, copy = yaml.safe_load(text), yaml.safe_load(recipes.with_local_data(text, "/x/rows.jsonl"))
    assert copy["dataset"] == ["/x/rows.jsonl"]
    assert {k: v for k, v in copy.items() if k != "dataset"} == {k: v for k, v in original.items() if k != "dataset"}
    with pytest.raises(ValueError, match="names no dataset"):
        recipes.with_local_data("learning_rate: 1.0\n", "/x/rows.jsonl")


@pytest.mark.parametrize(
    ("recipe", "config"),
    [
        ("sft-glimmer-grounded-lora.yaml", "glimmer_sft"),
        ("offline-grpo-glimmer-grounded.yaml", "glimmer_grpo"),
        ("sft-qwen3.5-4b-grounded-lora.yaml", "qwen3.5-4b_sft"),
        ("sft-nemotron-3.5-lightning-grounded-lora.yaml", "nemotron_sft"),
        ("sft-ministral3-8b-grounded-lora.yaml", "ministral_sft"),
        ("sft-gpt-oss-20b-grounded-lora.yaml", "gpt-oss_sft"),
        ("sft-gemma4-26b-a4b-grounded-lora.yaml", "gemma4_sft"),
        ("sft-inkling2-mini-grounded-lora.yaml", "inkling_sft"),
        ("offline-grpo-inkling2-mini-grounded.yaml", "inkling_grpo"),
        ("offline-grpo-inkling2-mini-grounded-pass2.yaml", "inkling_grpo_pass2"),
        ("offline-grpo-gpt-oss-20b-grounded.yaml", "gpt-oss_grpo"),
        ("offline-grpo-gpt-oss-20b-grounded-pass2.yaml", "gpt-oss_grpo_pass2"),
    ],
)
def test_each_final_recipe_names_its_published_rows(recipe, config):
    dataset = yaml.safe_load((ROOT / "competition/grounded" / recipe).read_text())["dataset"]
    assert dataset == [f"{published.DATASET_REPO}:{config}"]


def test_replies_compare_by_item_and_seed(tmp_path):
    for run, text in (("a", "same"), ("b", "same")):
        (tmp_path / run).mkdir()
        rows = [{"id": "i1", "seed": 0, "generated": text}, {"id": 2, "seed": 0, "generated": "x"}]
        (tmp_path / run / "replies_seed0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    a, b = (compare_replies.load_generations(tmp_path / run) for run in ("a", "b"))
    assert compare_replies.differences(a, b) == []
    b[("i1", 0)] = "other"
    del b[("2", 0)]
    assert compare_replies.differences(a, b) == [("2", 0), ("i1", 0)]


def test_timeouts_read_as_seconds():
    assert [hf_runs.timeout_seconds(t) for t in ("30s", "90m", "6h", "1.5h")] == [30, 5400, 21600, 5400]
    with pytest.raises(SystemExit, match="number followed by"):
        hf_runs.timeout_seconds("2 hours")


class _Hub:
    """The two hub calls runs_repo makes: the token's account, and whether a dataset exists."""

    def __init__(self, existing):
        self.existing = existing

    def whoami(self):
        return {"name": "me"}

    def repo_exists(self, repo, repo_type):
        return repo_type == "dataset" and repo in self.existing


def test_the_runs_dataset_is_the_accounts_unless_the_environment_names_another(monkeypatch):
    hub = _Hub({"me/halo-kit-runs", "team/halo-kit-runs"})
    monkeypatch.delenv(hf_runs.RUNS_REPO_ENV, raising=False)
    assert hf_runs.runs_repo(hub) == "me/halo-kit-runs"
    monkeypatch.setenv(hf_runs.RUNS_REPO_ENV, "team/halo-kit-runs")
    assert hf_runs.runs_repo(hub) == "team/halo-kit-runs"
    monkeypatch.setenv(hf_runs.RUNS_REPO_ENV, "team/missing")
    with pytest.raises(SystemExit, match="team/missing does not exist"):
        hf_runs.runs_repo(hub)


def test_a_modal_launch_hands_the_token_only_through_the_cli_environment(monkeypatch):
    seen = {}

    def run(argv, env, **kwargs):
        seen["argv"] = argv
        seen["env"] = env
        seen["job"] = json.loads(pathlib.Path(argv[argv.index("--job-file") + 1]).read_text())
        return subprocess.CompletedProcess(
            argv, 0, stdout="build lines\nlabel-x: Modal call fc-1 on H200\n", stderr=""
        )

    monkeypatch.setattr(hf_runs.shutil, "which", lambda name: "/opt/bin/modal")
    monkeypatch.setattr(hf_runs.subprocess, "run", run)
    spec = {"label": "label-x", "steps": [{"name": "eval", "command": ["bash", "x.sh"]}]}
    started = hf_runs.launch(
        None,
        image="img",
        spec=spec,
        flavor="h200",
        timeout="2h",
        label="label-x",
        token="tok-secret",
        backend="modal",
    )
    assert started == "label-x: Modal call fc-1 on H200"
    assert seen["argv"][:3] == ["/opt/bin/modal", "run", "--detach"]
    assert seen["env"][hf_runs.MODAL_TOKEN_ENV] == "tok-secret"
    job = seen["job"]
    assert (job["image"], job["gpu"], job["timeout_seconds"]) == ("img", "H200", 7200)
    assert job["secret_env"] == hf_runs.MODAL_TOKEN_ENV and json.loads(job["env"]["RUN_SPEC"]) == spec
    assert job["command"] == ["python3", "-c", hf_runs.BOOTSTRAP]
    assert "tok-secret" not in json.dumps(job) and "tok-secret" not in " ".join(seen["argv"])


def test_a_flavor_with_no_modal_gpu_is_refused():
    with pytest.raises(SystemExit, match="has no Modal GPU"):
        hf_runs.modal_job(image="img", command=[], env={}, flavor="a10g-small", timeout="1h", label="x")
