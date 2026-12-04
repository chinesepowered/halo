"""Which image serves each profiled model, and the vLLM version run_eval.sh checks for before scoring in place:
python -m pytest competition/grounded/test_images.py"""

import importlib.util
import pathlib
import shutil
import subprocess
import sys

import pytest
from images import VLLM_IMAGE, VLLM_NIGHTLY_IMAGE, VLLM_VERSIONS, serving_image
from model_profiles import INKLING2_MINI, PROFILES

HERE = pathlib.Path(__file__).parent


def test_only_inkling_2_mini_needs_vllms_nightly():
    for profile in PROFILES.values():
        assert serving_image(profile.hub_id) == (VLLM_NIGHTLY_IMAGE if profile is INKLING2_MINI else VLLM_IMAGE)


def test_every_serving_image_records_the_vllm_version_it_carries():
    assert {serving_image(profile.hub_id) for profile in PROFILES.values()} <= VLLM_VERSIONS.keys()
    # The pinned image's tag names its version.
    assert f":vllm-{VLLM_VERSIONS[VLLM_IMAGE]}-" in VLLM_IMAGE


def test_the_command_line_prints_the_image_and_its_vllm_version():
    def printed(*model: str) -> str:
        command = [sys.executable, str(HERE / "images.py"), *model]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout

    assert printed(INKLING2_MINI.hub_id) == f"{VLLM_NIGHTLY_IMAGE} 0.35.0rc1.dev111\n"
    assert printed() == printed("Qwen/Qwen3.5-4B") == f"{VLLM_IMAGE} 0.32.0\n"


@pytest.mark.skipif(importlib.util.find_spec("vllm") is not None, reason="run_eval.sh would score with this vLLM")
def test_run_eval_names_the_models_image_and_vllm_where_it_cannot_score(tmp_path):
    # Neither the image's vLLM nor docker on PATH: run_eval.sh refuses, naming what it would run.
    for tool in ("python3", "dirname"):
        (tmp_path / tool).symlink_to(sys.executable if tool == "python3" else shutil.which(tool))

    def refusal(*args: str) -> str:
        command = [shutil.which("bash"), str(HERE / "run_eval.sh"), *args]
        done = subprocess.run(command, env={"PATH": str(tmp_path)}, capture_output=True, text=True, check=False)
        assert done.returncode == 1
        return done.stderr

    nightly = f"no vLLM 0.35.0rc1.dev111 here and no docker: run it inside {VLLM_NIGHTLY_IMAGE}"
    assert nightly in refusal("--adapter", "x", "--model", INKLING2_MINI.hub_id, "--seeds", "0")
    assert nightly in refusal(f"--model={INKLING2_MINI.hub_id}")
    assert f"no vLLM 0.32.0 here and no docker: run it inside {VLLM_IMAGE}" in refusal("--adapter", "x")
