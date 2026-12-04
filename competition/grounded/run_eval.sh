#!/usr/bin/env bash
# The official eval of the grounded cite-or-abstain task: scores a profiled model (Muse Glimmer 30B unless --model names
# another), alone or with a LoRA adapter, on the eval items at seeds 0, 1 and 2 (eval.py), and prints each seed's
# metrics with their mean ± std. One GPU, no token, nothing installed. Where the vLLM that imports is the version the
# pinned image carries (inside public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0) it runs eval.py directly; anywhere
# else it runs eval.py in that image with Docker, the checkout mounted read-only, so a host's own vLLM never scores.
#   bash competition/grounded/run_eval.sh                      # the base model
#   bash competition/grounded/run_eval.sh --adapter <hub id>   # the base model with a LoRA adapter
#   bash competition/grounded/run_eval.sh --model Qwen/Qwen3.5-4B --adapter <hub id>   # another profiled model
# Outputs go to $GROUNDED_EVAL_OUT (default /tmp/grounded-eval)/<model or adapter name>; eval.py --help lists the flags.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${GROUNDED_EVAL_OUT:-/tmp/grounded-eval}"
image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
vllm_version="$(sed -E 's/.*:vllm-([0-9.]+)-.*/\1/' <<<"$image")"

if python3 -c "import importlib.metadata as m, sys; sys.exit(m.version('vllm').split('+')[0] != sys.argv[1])" \
    "$vllm_version" 2>/dev/null; then
    exec python3 "$here/eval.py" --out "$out" "$@"
fi
if ! command -v docker >/dev/null 2>&1; then
    echo "run_eval.sh: no vLLM $vllm_version here and no docker: run it inside $image, or on a host with Docker and a GPU" >&2
    exit 1
fi
hf_home="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$out" "$hf_home"
exec docker run --rm --gpus all --ipc=host --entrypoint python3 \
    -e HF_HOME=/hf -v "$hf_home:/hf" -v "$root:/workspace:ro" -v "$out:$out" -w /workspace \
    "$image" competition/grounded/eval.py --out "$out" "$@"
