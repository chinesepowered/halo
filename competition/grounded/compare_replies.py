"""Whether two eval runs (eval.py output directories) generated the same text for every item and seed, as a zero
adapter must against its base on the same requests: logs how many match and the first differences, and exits 1 when
any reply differs or one run lacks it.
  python competition/grounded/compare_replies.py <run a> <run b>
"""

import argparse
import logging
import pathlib
import sys

from jsonl import read_jsonl

logger = logging.getLogger(__name__)


def load_generations(run: pathlib.Path) -> dict[tuple[str, int], str]:
    """Each reply's generated text by (item id, seed); raises when the run holds no replies."""
    generations = {
        (str(reply["id"]), int(reply["seed"])): reply["generated"]
        for path in sorted(run.glob("replies_seed*.jsonl"))
        for reply in read_jsonl(path)
    }
    if not generations:
        raise SystemExit(f"{run} holds no replies_seed*.jsonl")
    return generations


def differences(a: dict[tuple[str, int], str], b: dict[tuple[str, int], str]) -> list[tuple[str, int]]:
    """The (item id, seed) keys whose generations differ or that one run lacks, sorted."""
    return sorted(key for key in a.keys() | b.keys() if a.get(key) != b.get(key))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs=2, type=pathlib.Path, help="two eval.py output directories")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    a, b = (load_generations(run) for run in args.runs)
    differing = differences(a, b)
    logger.info("%d of %d replies identical", len(a.keys() | b.keys()) - len(differing), len(a.keys() | b.keys()))
    for key in differing[:5]:
        logger.info("differs: %s\n  a: %r\n  b: %r", key, (a.get(key) or "")[:300], (b.get(key) or "")[:300])
    sys.exit(1 if differing else 0)


if __name__ == "__main__":
    main()
