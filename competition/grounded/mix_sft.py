"""Mix grounded SFT rows with replay rows (sample_replay.py), so a fine-tune keeps its base model's general behaviour:
the replay rows make up --replay-share of the mix (every replay row when there are too few), drawn and shuffled with
--seed. Both files must be built for --model's profile, with the same columns but the tools column (replay's tool rows
declare their tools there) and template level. Every row of the mix gets one column set and every message one key set
(replay_rows.uniform_rows), and each row is rendered under the profile's template before and after, to prove that
changes nothing; a mix with tool rows trains with tools_field: tools. Writes --out and <out>.report.json.
  python competition/grounded/mix_sft.py --model Qwen/Qwen3.5-4B --grounded <sft rows> --replay replay_sft.jsonl \\
      --out <mixed rows> [--replay-share 0.3] [--seed 0]"""

import argparse
import hashlib
import json
import logging
import pathlib
import random
from collections.abc import Sequence

from jsonl import read_jsonl, write_jsonl
from model_profiles import load_tokenizer, require_profile
from replay_rows import TOOLS_COLUMN, uniform_rows, verify_renders

logger = logging.getLogger(__name__)

REPLAY_SHARE = 0.3


def replay_target(grounded: int, share: float) -> int:
    """How many replay rows make ``share`` of a mix that holds ``grounded`` grounded rows; raises on a share outside
    [0, 1)."""
    if not 0 <= share < 1:
        raise ValueError(f"a replay share of {share} is outside [0, 1)")
    return round(share * grounded / (1 - share))


def mix(grounded: Sequence[dict], replay: Sequence[dict], share: float, seed: int) -> list[dict]:
    """Every grounded row and replay_target's count of replay rows (all of them when fewer), drawn and then shuffled
    together with ``seed``; raises when the rows differ in their columns (the tools column aside) or template level."""
    columns = {tuple(sorted(set(row) - {TOOLS_COLUMN})) for row in [*grounded, *replay]}
    if len(columns) != 1:
        raise ValueError(f"the rows hold different columns {sorted(columns)}: build both files for one profile")
    levels = {row.get("reasoning_effort") for row in [*grounded, *replay]}
    if len(levels) != 1:
        raise ValueError(f"the rows render at different levels {sorted(map(str, levels))}: build both for one profile")
    rng = random.Random(seed)
    mixed = [*grounded, *rng.sample(list(replay), min(len(replay), replay_target(len(grounded), share)))]
    rng.shuffle(mixed)
    return mixed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the profile both files were built for (its hub id)")
    parser.add_argument("--grounded", required=True, help="the grounded SFT rows (build_sft.py or build_rft.py)")
    parser.add_argument("--replay", required=True, help="the replay rows (sample_replay.py)")
    parser.add_argument("--out", required=True, help="the mixed SFT rows to write")
    parser.add_argument(
        "--replay-share", type=float, default=REPLAY_SHARE, help=f"replay's share of the mix (default {REPLAY_SHARE})"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    profile = require_profile(args.model)
    grounded, replay = read_jsonl(args.grounded), read_jsonl(args.replay)
    if not grounded or not replay:
        raise SystemExit(f"{args.grounded if not grounded else args.replay} holds no rows")
    mixed = mix(grounded, replay, args.replay_share, args.seed)
    written = uniform_rows(mixed)
    verify_renders(profile, load_tokenizer(profile.hub_id, profile.revision), mixed, written)
    write_jsonl(args.out, written)
    target, used = replay_target(len(grounded), args.replay_share), len(written) - len(grounded)
    if used < target:
        logger.warning(
            "only %d replay rows for %d wanted: the mix is %.1f%% replay", used, target, 100 * used / len(written)
        )
    report = {
        "grounded": len(grounded),
        "replay_available": len(replay),
        "replay_wanted": target,
        "replay_used": used,
        "rows": len(written),
        "replay_share": round(used / len(written), 4),
        "seed": args.seed,
        "tool_rows": sum(row.get(TOOLS_COLUMN) is not None for row in written),
        "columns": list(written[0]),
        "message_keys": list(written[0]["messages"][0]),
        "sha256": hashlib.sha256(pathlib.Path(args.out).read_bytes()).hexdigest(),
    }
    if report["tool_rows"]:
        logger.info(
            "%d rows declare tools in the %r column: train with tools_field: tools", report["tool_rows"], TOOLS_COLUMN
        )
    pathlib.Path(f"{args.out}.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    logger.info("%s", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
