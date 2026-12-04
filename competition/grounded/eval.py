"""The grounded cite-or-abstain eval: render each item as Halo trains on it, generate every seed's reply in vLLM (the
base model, or the base plus a LoRA adapter), and score the replies with scoring.py. The model's profile
(model_profiles.py) sets its revision, template, reasoning render, sampling and how a reply splits.

Writes replies_seed<N>.jsonl and metrics.json under --out and logs the per-seed table with its mean ± std."""

import argparse
import json
import logging
import pathlib
import statistics
import tempfile
import time
from typing import get_args

import scoring
import torch
from engine_adapter import ENGINE_RENAMES, save_engine_adapter
from huggingface_hub import HfFileSystem, snapshot_download
from jsonl import read_jsonl
from model_profiles import GLIMMER, ModelProfile, load_tokenizer, prompt_token_ids, require_profile
from published import dataset_file
from vllm import LLM, SamplingParams, TokensPrompt
from vllm import __version__ as vllm_version
from vllm.config.lora import MaxLoRARanks
from vllm.lora.request import LoRARequest

logger = logging.getLogger(__name__)

# The published eval items, which --items replaces.
EVAL_ITEMS = (dataset_file("eval/eval_items_v2.jsonl"),)
# A request's sampling seed is seed * SEED_STRIDE + the item's position, so every reply has its own stream.
SEED_STRIDE = 100_000


def template_variable(text: str) -> tuple[str, object]:
    """``name=value`` as a template variable: the value as JSON where it parses (false, 3, null), else the text."""
    name, separator, value = text.partition("=")
    if not (separator and name):
        raise argparse.ArgumentTypeError(f"{text!r} is not name=value")
    try:
        return name, json.loads(value)
    except json.JSONDecodeError:
        return name, value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--items",
        nargs="+",
        default=list(EVAL_ITEMS) or None,
        required=not EVAL_ITEMS,
        help="eval item files, scored together: JSONL files or hf://datasets/<repo>@<revision>/<file> paths",
    )
    parser.add_argument("--model", default=GLIMMER.hub_id, help="base model: a hub id model_profiles.PROFILES holds")
    parser.add_argument("--revision", help="model revision (default: the one the model's SFT recipe pins)")
    parser.add_argument("--adapter", help="LoRA adapter on top of --model: hub id or local directory")
    parser.add_argument("--adapter-revision", help="adapter revision on the hub")
    parser.add_argument("--seeds", default="0,1,2", help="comma-separated sampling seeds (default 0,1,2)")
    parser.add_argument("--temperature", type=float, help="default: the model profile's")
    parser.add_argument("--top-p", type=float, help="default: the model profile's")
    parser.add_argument("--top-k", type=int, help="default: the model profile's")
    parser.add_argument("--max-tokens", type=int, default=4096, help="generation budget, reasoning included")
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--reasoning-strength", help="render the system prompt at this level instead of the pinned one (analysis only)"
    )
    parser.add_argument(
        "--template-kwargs",
        nargs="*",
        type=template_variable,
        help="chat-template variables (name=value, the value read as JSON where it parses) to render under instead of "
        "the pinned ones (analysis only); `reasoning_effort=low` turns a thinking-off Qwen profile's thinking on at low",
    )
    parser.add_argument("--limit", type=int, help="score only the first N items (smoke tests)")
    parser.add_argument(
        "--latency-probe", type=int, default=0, help="then time N requests spread over the items, one at a time"
    )
    parser.add_argument("--out", default=str(pathlib.Path(tempfile.gettempdir()) / "grounded-eval"))
    return parser.parse_args()


def load_items(sources: list[str], limit: int | None) -> list[dict]:
    """The eval items of every source in order, each a local JSONL file or an ``hf://`` path, the first ``limit`` of
    them when set. Raises on a source with no items or an id two items share."""
    items = []
    for source in sources:
        if source.startswith("hf://"):
            with HfFileSystem().open(source, "r", encoding="utf-8") as handle:
                loaded = [json.loads(line) for line in handle if line.strip()]
        else:
            loaded = read_jsonl(source)
        if not loaded:
            raise ValueError(f"{source} holds no items")
        items.extend(loaded)
    ids = [str(item["id"]) for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"item ids repeat across {sources}, e.g. {next(i for i in ids if ids.count(i) > 1)}")
    return items[:limit] if limit else items


def render_prompts(
    tokenizer,
    profile: ModelProfile,
    items: list[dict],
    reasoning_strength: str | None = None,
    template_kwargs: dict[str, object] | None = None,
) -> tuple[list[str], list[list[int]]]:
    """Each item's prompt text and ids: the profile's pinned render (or the analysis one ``reasoning_strength`` and
    ``template_kwargs`` ask for) with the generation prompt, tokenized as Halo tokenizes a training row."""
    texts = [profile.render_prompt(tokenizer, item, reasoning_strength, template_kwargs) for item in items]
    return texts, [prompt_token_ids(tokenizer, text) for text in texts]


def resolve_adapter(adapter: str, revision: str | None, profile: ModelProfile) -> tuple[str, int]:
    """The directory vLLM loads the adapter from and the smallest max_lora_rank vLLM accepts that holds its rank: the
    adapter downloaded from the hub unless ``adapter`` is a directory, written into a temporary directory under the
    engine's module names where vLLM names them otherwise (engine_adapter.ENGINE_RENAMES)."""
    path = adapter if pathlib.Path(adapter).is_dir() else snapshot_download(adapter, revision=revision)
    rank = json.loads((pathlib.Path(path) / "adapter_config.json").read_text())["r"]
    fitting = [r for r in get_args(MaxLoRARanks) if r >= rank]
    if not fitting:
        raise ValueError(f"adapter rank {rank} exceeds vLLM's largest max_lora_rank {max(get_args(MaxLoRARanks))}")
    if profile.hub_id in ENGINE_RENAMES:
        engine = tempfile.mkdtemp(prefix="engine-adapter-")
        save_engine_adapter(profile.hub_id, path, engine)
        path = engine
    return path, min(fitting)


def build_engine(args: argparse.Namespace, profile: ModelProfile, revision: str | None, lora_rank: int | None) -> LLM:
    """One vLLM engine for every request: text only, LoRA slots sized to the adapter when there is one."""
    lora = {} if lora_rank is None else {"enable_lora": True, "max_lora_rank": lora_rank, "max_loras": 1}
    if lora and profile.engine_lora_modules:
        lora["lora_target_modules"] = list(profile.engine_lora_modules)
    text_only = {"limit_mm_per_prompt": {"image": 0, "video": 0}} if profile.multimodal else {}
    return LLM(
        model=args.model,
        revision=revision,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        seed=0,
        **text_only,
        **lora,
        **profile.engine_kwargs,
    )


def sampling(args: argparse.Namespace, seed: int) -> SamplingParams:
    """Sampling for one request; special tokens stay in the text so its reasoning and answer can be split."""
    return SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        seed=seed,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
    )


def time_single_requests(
    llm: LLM, prompts: list[TokensPrompt], args: argparse.Namespace, lora: LoRARequest | None, count: int
) -> dict[str, float]:
    """Seconds per reply (mean and median) and output tokens of ``count`` requests spread evenly over the items and
    sent one at a time, so runs on the same items time the same prompts."""
    seconds, tokens = [], []
    for index in range(0, len(prompts), max(1, len(prompts) // count))[:count]:
        start = time.perf_counter()
        output = llm.generate([prompts[index]], sampling(args, index), lora_request=lora, use_tqdm=False)[0]
        seconds.append(time.perf_counter() - start)
        tokens.append(len(output.outputs[0].token_ids))
    return {
        "requests": len(seconds),
        "mean_seconds": statistics.fmean(seconds),
        "median_seconds": statistics.median(seconds),
        "mean_output_tokens": statistics.fmean(tokens),
        "output_tokens_per_second": sum(tokens) / sum(seconds),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()
    profile = require_profile(args.model)
    if args.template_kwargs is not None:
        args.template_kwargs = dict(args.template_kwargs)
    for name in ("temperature", "top_p", "top_k"):
        if getattr(args, name) is None:
            setattr(args, name, getattr(profile, name))
    seeds = [int(s) for s in args.seeds.split(",")]
    revision = args.revision or profile.revision
    items = load_items(args.items, args.limit)
    out = pathlib.Path(args.out) / pathlib.Path(args.adapter or args.model).name
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(args.model, revision)
    texts, prompt_ids = render_prompts(tokenizer, profile, items, args.reasoning_strength, args.template_kwargs)
    prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids]
    longest = max(len(p["prompt_token_ids"]) for p in prompts)
    if longest + args.max_tokens > args.max_model_len:
        raise ValueError(f"a prompt of {longest} tokens plus --max-tokens {args.max_tokens} exceeds --max-model-len")
    adapter_path, lora_rank = (
        resolve_adapter(args.adapter, args.adapter_revision, profile) if args.adapter else (None, None)
    )
    lora = LoRARequest("adapter", 1, adapter_path) if adapter_path else None

    start = time.perf_counter()
    llm = build_engine(args, profile, revision, lora_rank)
    load_seconds = time.perf_counter() - start

    requests = [(seed, index) for seed in seeds for index in range(len(items))]
    start = time.perf_counter()
    outputs = llm.generate(
        [prompts[index] for _, index in requests],
        [sampling(args, seed * SEED_STRIDE + index) for seed, index in requests],
        lora_request=lora,
    )
    generate_seconds = time.perf_counter() - start

    replies = []
    for (seed, index), output in zip(requests, outputs, strict=True):
        completion = output.outputs[0]
        prefix, reasoning, answer = profile.split_turn(texts[index], completion.text)
        replies.append(
            {
                "id": items[index]["id"],
                "seed": seed,
                "answer": answer,
                "reasoning": reasoning,
                "generated": completion.text,
                "turn_prefix": prefix,
                "reply_format": profile.reply_format,
                "finish_reason": completion.finish_reason,
                "prompt_tokens": len(prompts[index]["prompt_token_ids"]),
                "output_tokens": len(completion.token_ids),
            }
        )
    for seed in seeds:
        with open(out / f"replies_seed{seed}.jsonl", "w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in replies if r["seed"] == seed)

    output_tokens = sum(r["output_tokens"] for r in replies)
    result = scoring.report(scoring.score_replies(items, replies))
    result["run"] = {
        "model": args.model,
        "revision": revision,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "items": args.items,
        "item_count": len(items),
        "seeds": seeds,
        "sampling": {k: getattr(args, k) for k in ("temperature", "top_p", "top_k", "max_tokens")},
        "reasoning_strength": args.reasoning_strength or "pinned",
        "template_kwargs": profile.eval_template_kwargs if args.template_kwargs is None else args.template_kwargs,
        "reply_format": profile.reply_format,
        "vllm": vllm_version,
        "gpu": torch.cuda.get_device_name(),
        "load_seconds": load_seconds,
        "generate_seconds": generate_seconds,
        "output_tokens": output_tokens,
        "output_tokens_per_second": output_tokens / generate_seconds,
        "truncated_replies": sum(r["finish_reason"] == "length" for r in replies),
    }
    if args.latency_probe:
        result["run"]["latency"] = time_single_requests(llm, prompts, args, lora, args.latency_probe)
    with open(out / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    logger.info("\n%s", scoring.format_table(result["per_seed"], result["summary"]))
    logger.info("run: %s", json.dumps(result["run"]))
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
