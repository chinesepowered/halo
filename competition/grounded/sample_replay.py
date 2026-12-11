"""Sample the base model's own replies to the replay prompts (build_replay_prompts.py) in vLLM in the general check's
eval mode (general_eval.py's prompt: the neutral system prompt and the profile's template variables; eval.py's engine
and seeds; the profile's sampling), and write the kept replies as SFT rows (replay_rows.py) for mix_sft.py, with
<out>.report.json: an answer as the assistant turn, a tool prompt's one call as the assistant's tool_calls beside its
tools. A prompt longer than the recipe's max_length, or than --max-model-len less --max-tokens, is skipped.
  python3 competition/grounded/sample_replay.py --model Qwen/Qwen3.5-4B --prompts replay_prompts.jsonl \\
      --out replay_sft.jsonl [--config <the SFT recipe the rows feed; default the profile's>]"""

import argparse
import json
import logging
import statistics
import time
from collections import Counter
from pathlib import Path

import general_check
import torch
import yaml
from eval import SEED_STRIDE, build_engine, sampling
from grpo_rollouts import build_renderer, turn_shape
from jsonl import read_jsonl, write_jsonl
from model_profiles import ROOT, load_tokenizer, require_profile
from replay_rows import Sample, prepare, replay_row, require_prompts, tool_row, uniform_rows, verify_renders
from vllm import TokensPrompt

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", required=True, help="the replay prompts build_replay_prompts.py wrote")
    parser.add_argument("--model", required=True, help="the base model: a hub id model_profiles.PROFILES holds")
    parser.add_argument("--revision", help="model revision (default: the profile's)")
    parser.add_argument("--config", help="the SFT recipe the rows feed (default: the profile's)")
    parser.add_argument("--seed", type=int, default=0)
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
        "--limit", type=int, help="sample only the first N prompts (smoke tests; the strata interleave)"
    )
    parser.add_argument("--out", required=True, help="replay SFT rows JSONL to write")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()
    profile = require_profile(args.model)
    for name in ("temperature", "top_p", "top_k"):
        if getattr(args, name) is None:
            setattr(args, name, getattr(profile, name))
    if args.config is None and profile.recipe is None:
        raise SystemExit(f"{profile.hub_id}'s profile names no SFT recipe: pass --config")
    config_path = Path(args.config) if args.config else ROOT / profile.recipe
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    trained = config.get("chat_template")
    if (trained and (ROOT / trained).resolve()) != (
        profile.chat_template and (ROOT / profile.chat_template).resolve()
    ):
        raise ValueError(
            f"{config_path.name} trains on {trained}, but the general check renders {profile.chat_template}"
        )
    records = require_prompts(read_jsonl(args.prompts))[: args.limit]
    if any(record.get("tools") for record in records) and "tool_use" not in general_check.scorable_tasks(
        profile.reply_format
    ):
        raise SystemExit(f"no call reader for the {profile.reply_format!r} reply format: leave out the tool prompts")
    revision = args.revision or profile.revision

    tokenizer = load_tokenizer(args.model, revision)
    level = profile.eval_template_kwargs.get("reasoning_effort")
    shape = turn_shape(build_renderer(tokenizer, profile, level), tokenizer)
    prompts = [prepare(tokenizer, profile, record, level) for record in records]
    max_length = config.get("max_length")
    fitting = [
        prompt
        for prompt in prompts
        if len(prompt.ids) + args.max_tokens <= args.max_model_len and (not max_length or len(prompt.ids) < max_length)
    ]
    dropped = Counter({"prompt_too_long": len(prompts) - len(fitting)})

    start = time.perf_counter()
    llm = build_engine(args, profile, revision, None)
    load_seconds = time.perf_counter() - start
    start = time.perf_counter()
    outputs = llm.generate(
        [TokensPrompt(prompt_token_ids=prompt.ids) for prompt in fitting],
        [sampling(args, args.seed * SEED_STRIDE + index) for index in range(len(fitting))],
    )
    generate_seconds = time.perf_counter() - start

    rows, kept, output_tokens = [], Counter(), []
    for prompt, output in zip(fitting, outputs, strict=True):
        completion = output.outputs[0]
        output_tokens.append(len(completion.token_ids))
        stop = tokenizer.convert_ids_to_tokens(completion.token_ids[-1]) if completion.token_ids else ""
        sample = Sample(completion.text, completion.finish_reason, stop, len(completion.token_ids))
        if prompt.tools:
            row, reason = tool_row(prompt, sample, profile, tokenizer, level, max_length)
        else:
            row, reason = replay_row(prompt, sample, shape, profile, tokenizer, level, max_length)
        if row is None:
            dropped[f"{prompt.record.get('stratum')}: {reason}"] += 1
        else:
            rows.append(row)
            kept[prompt.record.get("stratum")] += 1
    written = uniform_rows(rows)
    verify_renders(profile, tokenizer, rows, written)
    write_jsonl(args.out, written)
    report = {
        "model": args.model,
        "revision": revision,
        "config": str(config_path),
        "template_kwargs": profile.eval_template_kwargs,
        "prompts": len(prompts),
        "rows": len(written),
        "kept_by_stratum": dict(kept),
        "dropped": {reason: count for reason, count in dropped.items() if count},
        "with_reasoning": sum(row["messages"][-1].get("reasoning_content") is not None for row in written),
        "with_tool_calls": sum(bool(row["messages"][-1].get("tool_calls")) for row in written),
        "sampling": {k: getattr(args, k) for k in ("temperature", "top_p", "top_k", "max_tokens", "seed")},
        "prompt_tokens": {
            "median": statistics.median(len(p.ids) for p in prompts),
            "max": max(len(p.ids) for p in prompts),
        },
        "output_tokens": {"mean": statistics.fmean(output_tokens), "max": max(output_tokens)} if output_tokens else {},
        "gpu": torch.cuda.get_device_name(),
        "load_seconds": round(load_seconds, 1),
        "generate_seconds": round(generate_seconds, 1),
    }
    Path(f"{args.out}.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    logger.info("%s", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
