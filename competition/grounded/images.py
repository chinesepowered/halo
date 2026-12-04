"""The container images the launchers run: the competition's pinned vLLM 1.3.0 build, which serves the eval and
sampling jobs of every model it can load; vLLM's nightly, which serves Inkling-2-Mini; and the Halo 1.3.0 training
image for Hopper GPUs. Run alone it prints the image that serves a model (VLLM_IMAGE when none is named) and the vLLM
version it carries, which run_eval.sh reads:
  python3 competition/grounded/images.py [<hub id>]"""

import sys

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
# vLLM main at 3d7020db, which registers Inkling-2-Mini's looped architecture (vLLM PR #69028).
VLLM_NIGHTLY_IMAGE = "vllm/vllm-openai:nightly-3d7020db2ea8e435eee38150c48bb758d9e34749"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# Each serving image's vLLM, as the package metadata inside it reports the version before its local label (+...).
VLLM_VERSIONS = {VLLM_IMAGE: "0.32.0", VLLM_NIGHTLY_IMAGE: "0.35.0rc1.dev111"}
# The models VLLM_IMAGE's vLLM cannot load, each with the image whose vLLM serves it.
_SERVING_IMAGES = {"thinkingmachines/Inkling-2-Mini": VLLM_NIGHTLY_IMAGE}


def serving_image(model: str) -> str:
    """The image whose vLLM serves ``model``, a hub id."""
    return _SERVING_IMAGES.get(model, VLLM_IMAGE)


if __name__ == "__main__":
    image = serving_image(sys.argv[1]) if len(sys.argv) > 1 else VLLM_IMAGE
    sys.stdout.write(f"{image} {VLLM_VERSIONS[image]}\n")
