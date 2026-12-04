"""A trained LoRA adapter as the serving vLLM build loads it. vLLM's Inkling 2 LoRA keys an adapter by the release
checkpoint's module names, which transformers renames on load and PEFT saves under; for such a model the adapter is
written again with each tensor under the engine's module path (ENGINE_RENAMES) and its config's target_modules those
modules' names. eval.py writes that copy before vLLM loads an adapter; run alone, this writes it to a directory:
  python3 competition/grounded/engine_adapter.py --adapter <adapter dir> --out <dir> [--model <hub id>]"""

import argparse
import json
import pathlib
import re

from model_profiles import INKLING2_MINI
from safetensors.torch import load_file, save_file

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
# Inkling 2's attention linears as transformers names them, each inside its projection module (Halo's recipes target
# these), with the release checkpoint's names.
_INKLING2_ATTENTION = {
    "q_proj.linear": "wq_du",
    "k_proj.linear": "wk_dv",
    "v_proj.linear": "wv_dv",
    "relative_position_bias.linear": "wr_du",
    "o_proj.linear": "wo_ud",
}
# Each model whose vLLM LoRA names a module otherwise than PEFT saves it, with (pattern, replacement) pairs, each
# pattern matching a whole module path as PEFT keys it. vLLM then strips base_model.model. and maps model.llm. to
# model., under which Inkling 2 packs the q, k, v and relative projections into qkvr.
ENGINE_RENAMES: dict[str, tuple[tuple[str, str], ...]] = {
    INKLING2_MINI.hub_id: tuple(
        (rf"(.+)\.language_model\.layers\.(\d+)\.self_attn\.{re.escape(name)}", rf"\1.llm.layers.\2.attn.{stored}")
        for name, stored in _INKLING2_ATTENTION.items()
    ),
}


def resolve_engine_module(model: str, module: str) -> str:
    """``module``, a path as PEFT keys the adapter, under the one rename of ``model`` whose pattern matches it whole;
    raises on a module no pattern matches, which vLLM would load no LoRA for."""
    for pattern, replacement in ENGINE_RENAMES[model]:
        if match := re.fullmatch(pattern, module):
            return match.expand(replacement)
    raise ValueError(f"the adapter adapts {module}, where vLLM serves no LoRA on {model}: no ENGINE_RENAMES pattern")


def save_engine_adapter(model: str, source: str, target: str) -> None:
    """Write the adapter directory ``source`` into the directory ``target`` (created when missing) as vLLM loads it on
    ``model``: each tensor under resolve_engine_module's path, the config's target_modules those modules' names.
    Raises before any write on a tensor that is no LoRA matrix, and on per-module ranks or alphas, which PEFT keys by
    the paths the copy respells."""
    config = json.loads((pathlib.Path(source) / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError(f"{source} sets per-module ranks or alphas by module paths its engine copy respells")
    tensors = {}
    for key, tensor in load_file(pathlib.Path(source) / ADAPTER_WEIGHTS).items():
        module, marker, leaf = key.rpartition(".lora_")
        if not marker:
            raise ValueError(f"{source} holds {key}, which is no LoRA matrix: vLLM loads only an adapter's A and B")
        tensors[f"{resolve_engine_module(model, module)}{marker}{leaf}"] = tensor
    modules = sorted({key.rpartition(".lora_")[0].rpartition(".")[2] for key in tensors})
    directory = pathlib.Path(target)
    directory.mkdir(parents=True, exist_ok=True)
    save_file(tensors, directory / ADAPTER_WEIGHTS)
    (directory / ADAPTER_CONFIG).write_text(
        json.dumps(config | {"target_modules": modules}, indent=1), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", required=True, help="the adapter directory as PEFT saved it")
    parser.add_argument("--out", required=True, help="the directory to write the copy vLLM loads")
    parser.add_argument("--model", help="the base's hub id (default: the adapter config's base_model_name_or_path)")
    args = parser.parse_args()
    config = json.loads((pathlib.Path(args.adapter) / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    model = args.model or config["base_model_name_or_path"]
    if model not in ENGINE_RENAMES:
        raise SystemExit(f"vLLM loads {model}'s adapters under the names PEFT saves: serve {args.adapter} as it is")
    save_engine_adapter(model, args.adapter, args.out)


if __name__ == "__main__":
    main()
