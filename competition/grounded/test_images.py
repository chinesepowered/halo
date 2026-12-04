"""Which image serves each profiled model, as the launchers and run_eval.sh read it:
python -m pytest competition/grounded/test_images.py"""

import pathlib
import subprocess
import sys

from images import VLLM_IMAGE, VLLM_NIGHTLY_IMAGE, serving_image
from model_profiles import INKLING2_MINI, PROFILES

IMAGES = pathlib.Path(__file__).with_name("images.py")


def test_only_inkling_2_mini_needs_vllms_nightly():
    for profile in PROFILES.values():
        assert serving_image(profile.hub_id) == (VLLM_NIGHTLY_IMAGE if profile is INKLING2_MINI else VLLM_IMAGE)


def test_run_eval_reads_the_image_off_the_command_line():
    def printed(*model: str) -> str:
        return subprocess.run([sys.executable, str(IMAGES), *model], capture_output=True, text=True, check=True).stdout

    assert printed(INKLING2_MINI.hub_id) == f"{VLLM_NIGHTLY_IMAGE}\n"
    assert printed() == printed("Qwen/Qwen3.5-4B") == f"{VLLM_IMAGE}\n"
