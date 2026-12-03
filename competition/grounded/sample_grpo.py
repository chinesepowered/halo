"""Sample the offline-GRPO rollouts in vLLM: --samples completions for each selected item, from the SFT model (its
merged checkpoint, or the base plus its LoRA adapter), each prompt rendered and each sample drawn as eval.py does, one
request per sample so each has its own seed.

Writes --out, one row per item with its prompt, its distinct completions as Halo's offline GRPO reads them and how
often each was drawn (`counts`), and <out>.report.json. A sample is dropped, and counted by reason, when it was cut at
--max-tokens, ended on a token other than <|eot|>, or does not render back to the text the model wrote."""

import argparse
import json
import logging
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
import yaml
from eval import build_engine, render_prompts, resolve_adapter, sampling
from grpo_rollouts import (
    GENERATION_PROMPT,
    TURN_END,
    build_renderer,
    completion_messages,
    distinct_completions,
    renders_back,
    select_items,
)
from jsonl import read_jsonl, write_jsonl
from model_profiles import GLIMMER
from prompts import build_messages
from transformers import AutoTokenizer
from vllm import TokensPrompt
from vllm.lora.request import LoRARequest

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
TRAINING_CONFIG = Path(__file__).with_name("offline-grpo-glimmer-grounded.yaml")
# A request's sampling seed is seed * SEED_STRIDE + its index, so every sample has its own stream.
SEED_STRIDE = 10_000_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", required=True, help="the RL prompt pool: train items JSONL")
    parser.add_argument("--prompts", type=int, help="items to sample (default all)")
    parser.add_argument("--samples", type=int, default=8, help="completions per item")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude", help="items JSONL whose ids are left out of the pool, such as the SFT items")
    parser.add_argument(
        "--model", default=GLIMMER.hub_id, help="the merged SFT checkpoint, or the base with --adapter"
    )
    parser.add_argument("--revision", help=f"model revision (default {GLIMMER.revision} for {GLIMMER.hub_id})")
    parser.add_argument("--adapter", help="the SFT LoRA adapter on top of --model")
    parser.add_argument("--adapter-revision", help="adapter revision on the hub")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=1024, help="generation budget, reasoning included")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--out", required=True, help="rollouts JSONL to write")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()
    config = yaml.safe_load(TRAINING_CONFIG.read_text(encoding="utf-8"))
    if (ROOT / config["chat_template"]).resolve() != (ROOT / GLIMMER.chat_template).resolve():
        raise ValueError(
            f"{TRAINING_CONFIG.name} trains on {config['chat_template']}, but eval.py renders {GLIMMER.chat_template}"
        )
    revision = args.revision or (GLIMMER.revision if args.model == GLIMMER.hub_id else None)
    exclude = frozenset(str(item["id"]) for item in read_jsonl(args.exclude)) if args.exclude else frozenset()
    items = select_items(read_jsonl(args.items), args.prompts, args.seed, exclude)
    if not items:
        raise SystemExit(f"{args.items} holds no items to sample")

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    # Training's completion opens with the generation prompt, so a reply cut by nothing must fit both.
    opening = len(tokenizer(GENERATION_PROMPT, add_special_tokens=False)["input_ids"])
    if args.max_tokens + opening > config["max_completion_length"]:
        raise SystemExit(f"--max-tokens {args.max_tokens} plus the turn's opening exceeds max_completion_length")
    prompt_ids = render_prompts(tokenizer, GLIMMER, items)[1]
    # Counted with the generation prompt, which training puts in the completion: two tokens to spare.
    longest = max(len(ids) for ids in prompt_ids)
    if longest > config["max_prompt_length"] or longest + args.max_tokens > args.max_model_len:
        raise ValueError(
            f"a prompt of {longest} tokens does not fit max_prompt_length {config['max_prompt_length']} or, with "
            f"--max-tokens {args.max_tokens}, --max-model-len {args.max_model_len}"
        )
    adapter_path, lora_rank = resolve_adapter(args.adapter, args.adapter_revision) if args.adapter else (None, None)
    lora = LoRARequest("adapter", 1, adapter_path) if adapter_path else None
    turn_end = tokenizer.convert_tokens_to_ids(TURN_END)
    render = build_renderer(tokenizer, GLIMMER.template_text)

    start = time.perf_counter()
    llm = build_engine(args, GLIMMER, revision, lora_rank)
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
        if completion.token_ids[-1] != turn_end:
            dropped["ended_without_eot"] += 1
            continue
        messages = completion_messages(completion.text)
        if messages is None:
            dropped["unparsed"] += 1
        elif not renders_back(render, build_messages(items[index]), messages, completion.text):
            dropped["renders_differently"] += 1
        else:
            drawn[index].append(messages)

    rows = []
    for index, item in enumerate(items):
        completions, counts = distinct_completions(drawn[index])
        if completions:
            rows.append(
                {"item_id": item["id"], "prompt": build_messages(item), "completions": completions, "counts": counts}
            )
    write_jsonl(args.out, rows)
    kept = sum(len(completions) for completions in drawn.values())
    report = {
        "model": args.model,
        "revision": revision,
        "adapter": args.adapter,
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
