"""Generate the general-skills check's replies in vLLM with eval.py's engine, LoRA slot, prompt tokenization, seeds and
sampling (the base model, or the base plus a LoRA adapter), and score them with general_check.py. Writes
replies_seed<N>.jsonl and metrics.json under --out/<model or adapter name> and logs the per-seed table.
  python3 competition/grounded/general_eval.py [--items general_items.jsonl] [--adapter <dir or hub id>]
general_check.py compare <base>/metrics.json <tuned>/metrics.json then sets the tuned run against the base."""

import argparse
import json
import logging
import pathlib
import tempfile
import time

import general_check
import torch
from eval import SEED_STRIDE, build_engine, load_items, resolve_adapter, sampling, template_variable
from model_profiles import GLIMMER, load_tokenizer, prompt_token_ids, require_profile
from published import dataset_file
from scoring import format_table
from vllm import TokensPrompt
from vllm import __version__ as vllm_version
from vllm.lora.request import LoRARequest

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--items",
        nargs="+",
        default=[dataset_file("general/general_items.jsonl")],
        help="the items build_general_items.py wrote: JSONL files or hf://datasets/<repo>@<revision>/<file> paths "
        "(default: the published ones)",
    )
    parser.add_argument("--model", default=GLIMMER.hub_id, help="base model: a hub id model_profiles.PROFILES holds")
    parser.add_argument("--revision", help="model revision (default: the profile's)")
    parser.add_argument("--adapter", help="LoRA adapter on top of --model: hub id or local directory")
    parser.add_argument("--adapter-revision", help="adapter revision on the hub")
    parser.add_argument("--seeds", default="0,1,2", help="comma-separated sampling seeds (default 0,1,2)")
    parser.add_argument("--temperature", type=float, help="default: the model profile's")
    parser.add_argument("--top-p", type=float, help="default: the model profile's")
    parser.add_argument("--top-k", type=int, help="default: the model profile's")
    parser.add_argument(
        "--presence-penalty", type=float, default=0.0, help="vLLM's presence penalty (default 0, analysis only)"
    )
    parser.add_argument("--max-tokens", type=int, default=4096, help="generation budget, reasoning included")
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--no-system-prompt", action="store_true", help="render no system prompt, as a user would (analysis only)"
    )
    parser.add_argument(
        "--reasoning-strength",
        help="state this level in the neutral system prompt instead of the pinned one (analysis only)",
    )
    parser.add_argument(
        "--template-kwargs",
        nargs="*",
        type=template_variable,
        help="chat-template variables (name=value) to render under instead of the pinned ones; the flag with none "
        "renders under the template's own defaults, such as thinking on (analysis only)",
    )
    parser.add_argument("--limit", type=int, help="score only the first N items (smoke tests; the tasks interleave)")
    parser.add_argument("--out", default=str(pathlib.Path(tempfile.gettempdir()) / "general-check"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()
    profile = require_profile(args.model)
    for name in ("temperature", "top_p", "top_k"):
        if getattr(args, name) is None:
            setattr(args, name, getattr(profile, name))
    seeds = [int(s) for s in args.seeds.split(",")]
    revision = args.revision or profile.revision
    items = load_items(args.items, args.limit)
    general_check.reject_unscorable(items, profile.reply_format)
    out = pathlib.Path(args.out) / pathlib.Path(args.adapter or args.model).name
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(args.model, revision)
    template_kwargs = None if args.template_kwargs is None else dict(args.template_kwargs)
    system = not args.no_system_prompt
    texts = [
        general_check.render_prompt(tokenizer, profile, item, system, args.reasoning_strength, template_kwargs)
        for item in items
    ]
    prompts = [TokensPrompt(prompt_token_ids=prompt_token_ids(tokenizer, text)) for text in texts]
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
                "task": items[index]["task"],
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
    result = general_check.report(general_check.score_replies(items, replies))
    result["run"] = {
        "model": args.model,
        "revision": revision,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "items": args.items,
        "item_count": len(items),
        "seeds": seeds,
        "sampling": {k: getattr(args, k) for k in ("temperature", "top_p", "top_k", "presence_penalty", "max_tokens")},
        "system_prompt": general_check.system_prompt(args.reasoning_strength or profile.reasoning_strength)
        if system
        else None,
        "template_kwargs": profile.eval_template_kwargs if template_kwargs is None else template_kwargs,
        "reply_format": profile.reply_format,
        "vllm": vllm_version,
        "gpu": torch.cuda.get_device_name(),
        "load_seconds": load_seconds,
        "generate_seconds": generate_seconds,
        "output_tokens": output_tokens,
        "output_tokens_per_second": output_tokens / generate_seconds,
        "truncated_replies": sum(r["finish_reason"] == "length" for r in replies),
    }
    with open(out / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    logger.info("\n%s", format_table(result["per_seed"], result["summary"]))
    logger.info("run: %s", json.dumps(result["run"]))
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
