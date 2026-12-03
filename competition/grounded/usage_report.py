"""Report the usage ledger: calls, tokens in and out per service and model, by purpose, and an estimated cost when
per-million-token prices are given."""

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

from jsonl import read_jsonl

logger = logging.getLogger(__name__)


def summarize(records: list[dict], prices: dict[str, list[float]]) -> dict:
    """Return per service:model totals (calls, tokens, USD when priced) and per service:model:purpose tokens."""
    totals: dict[str, dict] = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
    purposes: dict[str, int] = defaultdict(int)
    for record in records:
        name = f"{record['service']}:{record['model']}"
        row = totals[name]
        row["calls"] += 1
        row["prompt_tokens"] += record["prompt_tokens"]
        row["completion_tokens"] += record["completion_tokens"]
        purposes[f"{name}:{record['purpose']}"] += record["prompt_tokens"] + record["completion_tokens"]
    for name, row in totals.items():
        if name in prices:
            price_in, price_out = prices[name]
            row["usd"] = round((row["prompt_tokens"] * price_in + row["completion_tokens"] * price_out) / 1e6, 2)
    by_service: dict[str, int] = defaultdict(int)
    for name, row in totals.items():
        by_service[name.split(":", 1)[0]] += row["prompt_tokens"] + row["completion_tokens"]
    return {"by_service_tokens": dict(by_service), "by_model": dict(totals), "by_purpose_tokens": dict(purposes)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--prices", help='JSON file: {"service:model": [usd per 1M in, usd per 1M out]}')
    parser.add_argument("--out", help="write the report JSON here as well")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    prices = json.loads(Path(args.prices).read_text()) if args.prices else {}
    report = summarize(read_jsonl(args.ledger), prices)
    text = json.dumps(report, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")
    logger.info("%s", text)


if __name__ == "__main__":
    main()
