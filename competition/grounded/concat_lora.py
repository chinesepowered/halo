"""Fold two LoRA adapters trained in sequence into one adapter on the first one's base. The second adapter trained on
the base with the first merged in, so the tuned model is W + dW1 + dW2. The result stacks the two adapters' factors
under rank r1 + r2 at scale 1 (lora_alpha equal to the rank), each B scaled by its own lora_alpha / r, which reproduces
dW1 + dW2 exactly: one adapter that vLLM serves on the original base, as the eval serves any SFT adapter."""

import argparse
import json
import logging
import math
from pathlib import Path

import torch
from hf_job import newest_checkpoint
from safetensors.torch import load_file, save_file

logger = logging.getLogger(__name__)

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
_FACTOR_SUFFIXES = (".lora_A.weight", ".lora_B.weight")


def read_adapter(directory: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    """An adapter directory's config and weights; refuses per-module rank or alpha patterns and tensors that are not
    LoRA factors, which the fold cannot carry."""
    config = json.loads((directory / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    for pattern in ("rank_pattern", "alpha_pattern"):
        if config.get(pattern):
            raise ValueError(f"{directory}: {pattern} is set; the fold assumes one rank and alpha for every module")
    weights = load_file(str(directory / ADAPTER_WEIGHTS))
    other = sorted(key for key in weights if not key.endswith(_FACTOR_SUFFIXES))
    if other:
        raise ValueError(f"{directory}: tensors other than LoRA factors, such as {other[0]}, cannot be folded")
    return config, weights


def adapter_directory(path: Path) -> Path:
    """``path`` when it holds an adapter, else the newest checkpoint-<step> of the training output directory ``path``;
    raises when it holds neither."""
    if (path / ADAPTER_CONFIG).is_file():
        return path
    newest = newest_checkpoint(path)
    if newest is None:
        raise FileNotFoundError(f"{path} holds no {ADAPTER_CONFIG} and no checkpoint-<step> directory")
    return newest


def lora_scale(config: dict) -> float:
    """The factor PEFT applies to B @ A: lora_alpha / r, or lora_alpha / sqrt(r) under rsLoRA."""
    rank = int(config["r"])
    return config["lora_alpha"] / (math.sqrt(rank) if config.get("use_rslora") else rank)


def module_names(weights: dict[str, torch.Tensor]) -> set[str]:
    """The adapted modules: every key with its factor suffix removed."""
    return {key.removesuffix(".lora_A.weight").removesuffix(".lora_B.weight") for key in weights}


def fold(first: tuple[dict, dict], second: tuple[dict, dict]) -> tuple[dict, dict[str, torch.Tensor]]:
    """The folded adapter's config and weights; raises when the two adapt different modules."""
    (config1, weights1), (config2, weights2) = first, second
    if module_names(weights1) != module_names(weights2):
        missing = sorted(module_names(weights1) ^ module_names(weights2))
        raise ValueError(f"the adapters adapt different modules, such as {missing[0]}")
    scale1, scale2 = lora_scale(config1), lora_scale(config2)
    folded = {}
    for name in sorted(module_names(weights1)):
        a1, b1 = weights1[f"{name}.lora_A.weight"], weights1[f"{name}.lora_B.weight"]
        a2, b2 = weights2[f"{name}.lora_A.weight"], weights2[f"{name}.lora_B.weight"]
        dtype = a1.dtype
        folded[f"{name}.lora_A.weight"] = torch.cat([a1.float(), a2.float()], dim=0).to(dtype).contiguous()
        folded[f"{name}.lora_B.weight"] = (
            torch.cat([b1.float() * scale1, b2.float() * scale2], dim=1).to(dtype).contiguous()
        )
    rank = int(config1["r"]) + int(config2["r"])
    config = {**config1, "r": rank, "lora_alpha": rank, "use_rslora": False}
    return config, folded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True, type=Path, help="the adapter trained on the base (SFT)")
    parser.add_argument(
        "--second",
        required=True,
        type=Path,
        help="the adapter trained on base + first, merged, or that run's output directory (its newest checkpoint)",
    )
    parser.add_argument("--out", required=True, type=Path, help="directory for the folded adapter")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    second = adapter_directory(args.second)
    config, weights = fold(read_adapter(args.first), read_adapter(second))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / ADAPTER_CONFIG).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    save_file(weights, str(args.out / ADAPTER_WEIGHTS), metadata={"format": "pt"})
    logger.info(
        "folded %d modules of %s at rank %d into %s", len(module_names(weights)), second, config["r"], args.out
    )


if __name__ == "__main__":
    main()
