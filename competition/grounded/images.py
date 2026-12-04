"""The container images the launchers run: the competition's pinned vLLM 1.3.0 build, which serves every eval and
sampling job, and the Halo 1.3.0 training image for Hopper GPUs."""

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
