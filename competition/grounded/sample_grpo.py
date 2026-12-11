"""Sample rollouts in vLLM for offline GRPO and self-distillation: --samples completions for each selected item from a
model profile's weights (its base, a merged SFT checkpoint, or the base plus a LoRA adapter), each prompt rendered and
each sample drawn as eval.py does, one request per sample so each has its own seed.

Writes --out, one row per item with its prompt, its distinct completions as Halo's trainers read them and how often
each was drawn (`counts`), plus the template level its prompt rendered at where the render has one
(`reasoning_effort`), and <out>.report.json. A sample is dropped, and counted by reason, when it was cut at
--max-tokens, ended on a token the template does not close the turn with, is no turn of the profile's template, does
not render back to the text the model wrote, or makes a row longer than an SFT config's max_length. With
--answer-only a sample keeps its answer alone (the eval's reply parser reads it), and that answer-only turn must
render back."""

import argparse
import json
import logging
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
import yaml
from eval import build_engine, render_prompts, resolve_adapter, sampling, template_variable
from grpo_rollouts import (
    answer_only,
    build_renderer,
    distinct_completions,
    renders_back,
    select_items,
    turn_opening,
    turn_shape,
)
from jsonl import read_jsonl, write_jsonl
from model_profiles import GLIMMER, PROFILES, ROOT, load_tokenizer, require_profile
from prompts import build_messages
from vllm import TokensPrompt
from vllm.lora.request import LoRARequest

logger = logging.getLogger(__name__)

TRAINING_CONFIG = Path(__file__).with_name("offline-grpo-glimmer-grounded.yaml")
# A request's sampling seed is seed * SEED_STRIDE + its index, so every sample has its own stream.
SEED_STRIDE = 10_000_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", required=True, help="the prompt pool: train items JSONL")
    parser.add_argument("--prompts", type=int, help="items to sample (default all)")
    parser.add_argument("--samples", type=int, default=8, help="completions per item")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude", help="items JSONL whose ids are left out of the pool, such as the SFT items")
    parser.add_argument(
        "--model", default=GLIMMER.hub_id, help="the weights: a profile's hub id, a merged checkpoint, or the base"
    )
    parser.add_argument("--profile", help="the model profile's hub id (default: --model, when it names one)")
    parser.add_argument("--revision", help="model revision (default: the profile's, for its own hub id)")
    parser.add_argument("--adapter", help="an SFT LoRA adapter on top of --model")
    parser.add_argument("--adapter-revision", help="adapter revision on the hub")
    parser.add_argument(
        "--config",
        default=str(TRAINING_CONFIG),
        help="the training YAML the rows feed, which must render with the profile's template: offline GRPO's prompt "
        "and completion caps, or SFT's max_length, bound the samples (default: Glimmer's offline GRPO)",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, help="default: the profile's")
    parser.add_argument("--top-k", type=int, help="default: the profile's")
    parser.add_argument(
        "--presence-penalty", type=float, default=0.0, help="vLLM's presence penalty (default 0, analysis only)"
    )
    parser.add_argument("--max-tokens", type=int, default=1024, help="generation budget, reasoning included")
    parser.add_argument("--max-model-len", type=int, default=16384, help="the eval's engine window (eval.py)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--template-kwargs",
        nargs="*",
        type=template_variable,
        help="chat-template variables (name=value, the value read as JSON where it parses) to sample under instead of "
        "the profile's pinned ones; a reasoning_effort among them is the level the rows carry",
    )
    parser.add_argument(
        "--answer-only",
        action="store_true",
        help="keep each sample's answer without its reasoning, read with the eval's reply parser",
    )
    parser.add_argument("--out", required=True, help="rollouts JSONL to write")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()
    if args.profile is None and args.model not in PROFILES:
        raise SystemExit(f"--model {args.model} is no profile's hub id: name its profile with --profile")
    profile = require_profile(args.profile or args.model)
    args.top_p = profile.top_p if args.top_p is None else args.top_p
    args.top_k = profile.top_k if args.top_k is None else args.top_k
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    trained = config.get("chat_template")
    if (trained and (ROOT / trained).resolve()) != (
        profile.chat_template and (ROOT / profile.chat_template).resolve()
    ):
        raise ValueError(f"{Path(args.config).name} trains on {trained}, but eval.py renders {profile.chat_template}")
    revision = args.revision or (profile.revision if args.model == profile.hub_id else None)
    exclude = frozenset(str(item["id"]) for item in read_jsonl(args.exclude)) if args.exclude else frozenset()
    items = select_items(read_jsonl(args.items), args.prompts, args.seed, exclude)
    if not items:
        raise SystemExit(f"{args.items} holds no items to sample")

    tokenizer = load_tokenizer(args.model, revision)
    variables = profile.eval_template_kwargs if args.template_kwargs is None else dict(args.template_kwargs)
    level = variables.get("reasoning_effort")
    render = build_renderer(tokenizer, profile, level)
    shape = turn_shape(render, tokenizer)
    prompts = [build_messages(item, profile.reasoning_strength) for item in items]
    texts, prompt_ids = render_prompts(tokenizer, profile, items, template_kwargs=variables)
    openings = [turn_opening(text, render(prompt)) for text, prompt in zip(texts, prompts, strict=True)]
    # Training's completion opens with the turn's opening, so a reply cut by nothing must fit both.
    opening = max(len(tokenizer(text, add_special_tokens=False)["input_ids"]) for text in set(openings))
    if "max_completion_length" in config and args.max_tokens + opening > config["max_completion_length"]:
        raise SystemExit(f"--max-tokens {args.max_tokens} plus the turn's opening exceeds max_completion_length")
    # Counted with the turn's opening, which training puts in the completion: tokens to spare.
    longest = max(len(ids) for ids in prompt_ids)
    if longest > config.get("max_prompt_length", longest) or longest + args.max_tokens > args.max_model_len:
        raise ValueError(
            f"a prompt of {longest} tokens does not fit max_prompt_length {config.get('max_prompt_length')} or, with "
            f"--max-tokens {args.max_tokens}, --max-model-len {args.max_model_len}"
        )
    max_length = config.get("max_length")
    adapter_path, lora_rank = (
        resolve_adapter(args.adapter, args.adapter_revision, profile) if args.adapter else (None, None)
    )
    lora = LoRARequest("adapter", 1, adapter_path) if adapter_path else None

    start = time.perf_counter()
    llm = build_engine(args, profile, revision, lora_rank)
    load_seconds = time.perf_counter() - start
    requests = [(index, sample) for index in range(len(items)) for sample in range(args.samples)]
    start = time.perf_counter()
    outputs = llm.generate(
        [TokensPrompt(prompt_token_ids=prompt_ids[index]) for index, _ in requests],
        [sampling(args, args.seed * SEED_STRIDE + n) for n in range(len(requests))],
        lora_request=lora,
    )
    generate_seconds = time.perf_counter() - start

    drawn: dict[int, list] = {index: [] for index in range(len(items))}
    dropped: Counter = Counter()
    output_tokens = []
    for (index, _), output in zip(requests, outputs, strict=True):
        completion = output.outputs[0]
        output_tokens.append(len(completion.token_ids))
        if completion.finish_reason != "stop":
            dropped["cut_at_max_tokens"] += 1
            continue
        stop = tokenizer.convert_ids_to_tokens(completion.token_ids[-1])
        tail = shape.tail(stop)
        if tail is None:
            dropped["ended_without_turn_end"] += 1
            continue
        closing = len(tokenizer(tail[len(stop) :], add_special_tokens=False)["input_ids"])
        if args.answer_only:
            kept = answer_only(shape, profile, texts[index], openings[index], completion.text, tail)
            messages, turn = kept if kept else (None, "")
            reply_tokens = len(tokenizer(turn[len(openings[index]) :], add_special_tokens=False)["input_ids"])
        else:
            turn = openings[index] + completion.text + tail
            messages = shape.completion(turn)
            reply_tokens = len(completion.token_ids) + closing
        if messages is None:
            dropped["unparsed"] += 1
        elif not renders_back(render, prompts[index], messages, turn):
            dropped["renders_differently"] += 1
        elif max_length and len(prompt_ids[index]) + reply_tokens > max_length:
            dropped["over_max_length"] += 1
        else:
            drawn[index].append(messages)

    rows = []
    for index, item in enumerate(items):
        completions, counts = distinct_completions(drawn[index])
        if completions:
            row = {"item_id": item["id"], "prompt": prompts[index], "completions": completions, "counts": counts}
            rows.append(row if level is None else {**row, "reasoning_effort": level})
    write_jsonl(args.out, rows)
    kept = sum(len(completions) for completions in drawn.values())
    report = {
        "model": args.model,
        "profile": profile.hub_id,
        "revision": revision,
        "adapter": args.adapter,
        "template_kwargs": variables,
        "answer_only": args.answer_only,
        "items": len(items),
        "rows": len(rows),
        "samples": len(requests),
        "kept_samples": kept,
        "distinct_completions": sum(len(row["completions"]) for row in rows),
        "dropped": dict(dropped),
        "with_reasoning": sum(c[0]["reasoning_content"] is not None for row in rows for c in row["completions"]),
        "sampling": {k: getattr(args, k) for k in ("temperature", "top_p", "top_k", "max_tokens", "seed")},
        "prompt_tokens": {"median": statistics.median(map(len, prompt_ids)), "max": longest},
        "output_tokens": {"mean": statistics.fmean(output_tokens), "max": max(output_tokens)},
        "gpu": torch.cuda.get_device_name(),
        "load_seconds": round(load_seconds, 1),
        "generate_seconds": round(generate_seconds, 1),
        "output_tokens_per_second": round(sum(output_tokens) / generate_seconds, 1),
    }
    Path(f"{args.out}.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    logger.info("%s", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
