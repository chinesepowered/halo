"""Write the SFT dataset from train items: one {"messages": [system, user, assistant]} row per item, the prompt
rendered by prompts.build_messages at the model profile's reasoning line, so training sees exactly what the eval
sends, and the assistant turn the item's reference reply. A profile whose template takes a level gives every row that
level as `reasoning_effort`, which the recipe's reasoning_effort_field hands to the template. Refuses any item that is
not from a train split.

With --tokenizer, every row is also rendered through the profile's chat template and tokenized: a row whose ids do not
open with the eval prompt's ids for its item stops the build, as does a row longer than --max-length (which the
trainer would drop); the token length distribution, overall and per item kind, goes to <out>.lengths.json.
"""

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path

import numpy as np
from jsonl import read_jsonl, write_jsonl
from model_profiles import GLIMMER, ModelProfile, prompt_token_ids, require_profile
from prompts import build_messages
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

TRAIN_SPLITS = {"train", "hard_train"}


def build_rows(items: list[dict], profile: ModelProfile) -> list[dict]:
    """One SFT row per item: the prompt messages at the profile's reasoning line plus the reference reply, and the
    profile's template level when it has one."""
    level = {} if profile.reasoning_effort is None else {"reasoning_effort": profile.reasoning_effort}
    return [
        {
            "messages": [
                *build_messages(item, profile.reasoning_strength),
                {"role": "assistant", "content": item["reference_reply"]},
            ],
            **level,
        }
        for item in items
    ]


def length_report(rows: list[dict], items: list[dict], tokenizer, profile: ModelProfile, max_length: int) -> dict:
    """Return the token-length summary of the rows rendered through the profile's template. Raises when a row's ids do
    not open with its item's eval prompt ids, or when a row exceeds ``max_length``."""
    lengths = []
    for row, item in zip(rows, items, strict=True):
        ids = prompt_token_ids(tokenizer, profile.render_row(tokenizer, row))
        prompt = prompt_token_ids(tokenizer, profile.render_prompt(tokenizer, item))
        if ids[: len(prompt)] != prompt:
            raise SystemExit(f"item {item['id']}: the training row does not open with the eval prompt's ids")
        lengths.append(len(ids))
    over = [n for n in lengths if n > max_length]
    if over:
        raise SystemExit(
            f"{len(over)} rows exceed max_length {max_length} (longest {max(over)}); the trainer drops them"
        )

    def summary(values: list[int]) -> dict:
        return {"rows": len(values), "max": max(values)} | {
            f"p{q}": int(np.percentile(values, q)) for q in (50, 90, 99)
        }

    kinds = [item["kind"] for item in items]
    by_kind = {
        k: summary([n for n, kind in zip(lengths, kinds, strict=True) if kind == k]) for k in sorted(set(kinds))
    }
    return summary(lengths) | {"tokens": sum(lengths), "by_kind": by_kind}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", nargs="+", required=True, help="train items JSONL files (standard and hard)")
    parser.add_argument("--exclude", nargs="*", default=[], help="items JSONL files whose ids are left out")
    parser.add_argument("--out", required=True, help="SFT JSONL to write")
    parser.add_argument("--model", default=GLIMMER.hub_id, help="the base model: a hub id model_profiles holds")
    parser.add_argument("--seed", type=int, default=0, help="row order shuffle")
    parser.add_argument("--tokenizer", help="tokenizer directory or hub id, for the prefix check and length report")
    parser.add_argument(
        "--chat-template", help="the pinned chat template (optional: the profile names it; must match)"
    )
    parser.add_argument("--max-length", type=int, default=8192)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    profile = require_profile(args.model)
    if args.chat_template and Path(args.chat_template).read_text(encoding="utf-8") != profile.template_text:
        raise SystemExit(f"--chat-template {args.chat_template} is not {args.model}'s pinned template")
    excluded = {str(item["id"]) for path in args.exclude for item in read_jsonl(path)}
    loaded = [item for path in args.items for item in read_jsonl(path)]
    items = [item for item in loaded if str(item["id"]) not in excluded]
    logger.info("%d items, %d left out by --exclude", len(loaded), len(loaded) - len(items))
    splits = Counter(item["split"] for item in items)
    if not set(splits) <= TRAIN_SPLITS:
        raise SystemExit(f"SFT rows come from train items only; {args.items} hold {dict(splits)}")
    random.Random(args.seed).shuffle(items)
    rows = build_rows(items, profile)
    write_jsonl(args.out, rows)
    abstentions = sum(not item["answerable"] for item in items)
    logger.info("%d rows %s, %d abstentions -> %s", len(rows), dict(splits), abstentions, args.out)
    if args.tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        report = length_report(rows, items, tokenizer, profile, args.max_length)
        Path(args.out).with_suffix(".lengths.json").write_text(json.dumps(report, indent=1) + "\n")
        logger.info("token lengths: %s", {k: v for k, v in report.items() if k != "by_kind"})


if __name__ == "__main__":
    main()
