"""Price each rollout completion with the White Circle term of a rewards YAML, as score_offline_grpo.py does (Halo's
own reward function and row scoring), but paced (whitecircle_pacing.py), on the compact context by default
(whitecircle_context.py), and resumable: each verdict is appended to --verdicts as it arrives, and a rerun sends only
the completions without one. --output is score_offline_grpo.py's: the rows with the completions that got a score and
their `rewards`; a completion still unscored is left out and counted, and rerunning the same command retries it.
--dry-run counts the checks a run would send and the hours they take at --rate, and calls nothing."""

import argparse
import asyncio
import hashlib
import json
import logging
import time
from pathlib import Path

from jsonl import read_jsonl
from pacing import Pacer
from whitecircle_context import COMPACT_SYSTEM, RELATED_CHARS, RELATED_PASSAGES
from whitecircle_pacing import DEFAULT_ATTEMPTS, DEFAULT_RATE, PacedWhiteCircleScorer, term_from_config

from halo.entrypoints.offline_reward_scoring import ROWS_PER_BATCH, score_rows
from halo.log import configure_cli_logging
from halo.rewards.samples import ScoringSample, samples_from_completions
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.terms import WhiteCircleTerm
from halo.rewards.trl_reward_functions import ScorerRewardFunction

logger = logging.getLogger(__name__)


def sample_key(sample: ScoringSample) -> str:
    """A completion's identity in the verdict file: the digest of its prompt and its messages."""
    payload = json.dumps([sample.prompt, sample.completion], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verdict_fingerprint(term: WhiteCircleTerm, compact: bool) -> str:
    """The digest of what a verdict depends on: the environment, region, view and policies, and the context the judge
    read; not the weight."""
    fields = [term.environment_id, str(term.region), str(term.view), list(term.policies), list(term.checklist)]
    context = [RELATED_PASSAGES, RELATED_CHARS, COMPACT_SYSTEM] if compact else "full prompt"
    return hashlib.sha256(json.dumps([fields, context]).encode("utf-8")).hexdigest()


def read_verdict_file(path: Path, fingerprint: str) -> tuple[list[dict], bool]:
    """A verdict file's records after its header, and whether its last line was cut short by an interruption (that
    line is left out); raises when the file was written for another term or context. No file, or an empty one, holds
    none."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    if not lines:
        return [], False
    records, cut = [], False
    for number, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if number != len(lines) - 1:
                raise
            cut = True
    if not records or records[0].get("term") != fingerprint:
        raise SystemExit(f"{path} holds verdicts for another term or context; move it, or pass another --verdicts")
    return records[1:], cut


def verdicts_by_key(records: list[dict]) -> dict[str, ScoreResult]:
    return {
        record["key"]: ScoreResult(record["score"], record["metrics"], detail=record["detail"]) for record in records
    }


class StoredVerdictScorer(PacedWhiteCircleScorer):
    """The paced scorer answering a completion the verdict file already holds without a request, and appending each
    new verdict to the file, flushed, as it arrives."""

    def __init__(self, term: WhiteCircleTerm, pacer: Pacer, attempts: int, compact: bool, path: Path):
        super().__init__(term, pacer, attempts, compact)
        fingerprint = verdict_fingerprint(term, compact)
        records, cut = read_verdict_file(path, fingerprint)
        self.verdicts = verdicts_by_key(records)
        # Rewritten whole when new or cut short, so every append starts on a line of its own.
        self._file = path.open("a" if path.exists() and records and not cut else "w", encoding="utf-8")
        if self._file.mode == "w":
            if cut:
                logger.warning("%s: its last line was cut short by an interruption; dropping it", path)
            for record in [{"term": fingerprint}, *records]:
                self._write(record)

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        key = sample_key(sample)
        known = self.verdicts.get(key)
        if known is not None:
            self.counts["reused"] += 1
            return known
        result = await super().score_one(sample)
        if result.score is not None:
            self.verdicts[key] = result
            self._write({"key": key, "score": result.score, "metrics": result.metrics, "detail": result.detail})
        return result

    async def aclose(self) -> None:
        await super().aclose()
        self._file.close()

    def _write(self, record: dict) -> None:
        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._file.flush()


def rollout_samples(rows: list[dict]) -> list[ScoringSample]:
    """Every completion of every row, as the reward function hands it to the scorer."""
    return [
        sample
        for row in rows
        for sample in samples_from_completions([row["prompt"]] * len(row["completions"]), row["completions"])
    ]


def plan(args: argparse.Namespace, term: WhiteCircleTerm, rows: list[dict]) -> dict:
    """The dry run: completions, those the verdict file already holds, and the checks and hours a run would take."""
    keys = [sample_key(sample) for sample in rollout_samples(rows)]
    known = verdicts_by_key(read_verdict_file(Path(args.verdicts), verdict_fingerprint(term, args.compact))[0])
    checks = sum(key not in known for key in set(keys)) + 1
    return {
        "rows": len(rows),
        "completions": len(keys),
        "already_scored": sum(key in known for key in keys),
        "checks_to_send": checks,
        "hours_at_rate": round(checks / args.rate / 3600, 2),
        "term": {"name": term.name, "weight": term.weight, "view": str(term.view), "policies": len(term.policies)},
    }


async def score(args: argparse.Namespace, term: WhiteCircleTerm, rows: list[dict], pacer: Pacer) -> dict:
    """Probe the term, then write --output batch by batch through Halo's row scoring; returns the run's counts."""
    await PacedWhiteCircleScorer(term, pacer, args.attempts, args.compact).verify()
    scorer = StoredVerdictScorer(term, pacer, args.attempts, args.compact, Path(args.verdicts))
    function = ScorerRewardFunction(term, scorer, prompt_column=None, reference_column=None)
    written = dropped = 0
    started = time.monotonic()
    try:
        with open(args.output, "w", encoding="utf-8") as out:
            for start in range(0, len(rows), ROWS_PER_BATCH):
                batch = rows[start : start + ROWS_PER_BATCH]
                scored, batch_dropped = await score_rows(batch, [function], [term.weight], answer_field=None)
                out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in scored)
                out.flush()
                written, dropped = written + len(scored), dropped + batch_dropped
                logger.info(
                    "rows %d/%d, %d completions unscored so far, %s, %.0f s",
                    start + len(batch),
                    len(rows),
                    dropped,
                    dict(scorer.counts),
                    time.monotonic() - started,
                )
    finally:
        await scorer.aclose()
    if not written:
        raise SystemExit(f"no row of {args.input} kept a scored completion; check the term and the API")
    return {"rows_written": written, "completions_unscored": dropped, **dict(scorer.counts)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rewards_config", help="the filled rewards YAML (whitecircle_config.py)")
    parser.add_argument("--input", required=True, help="sample_grpo.py's rollouts JSONL")
    parser.add_argument("--output", required=True, help="the rows with their rewards, as score_offline_grpo.py writes")
    parser.add_argument("--verdicts", help="verdicts received so far (default <output>.verdicts.jsonl)")
    parser.add_argument("--term", default="grounding", help="the whitecircle term of the rewards YAML")
    parser.add_argument("--rate", type=float, default=DEFAULT_RATE, help="requests per second, with no burst")
    parser.add_argument("--attempts", type=int, default=DEFAULT_ATTEMPTS, help="tries of a rate-limited completion")
    parser.add_argument(
        "--compact",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="send the judge the question and the cited or related passages, not the whole prompt",
    )
    parser.add_argument("--dry-run", action="store_true", help="count the checks a run would send; call nothing")
    args = parser.parse_args()
    args.verdicts = args.verdicts or f"{args.output}.verdicts.jsonl"
    configure_cli_logging()
    term = term_from_config(args.rewards_config, args.term)
    rows = read_jsonl(args.input)
    if not rows:
        raise SystemExit(f"{args.input} holds no rows")
    if args.dry_run:
        logger.info("dry run: %s", json.dumps(plan(args, term, rows), indent=1))
        return
    outcome = asyncio.run(score(args, term, rows, Pacer(args.rate)))
    logger.info("%s", json.dumps(outcome, indent=1))
    if outcome["completions_unscored"]:
        logger.warning(
            "%d completions have no verdict; rerun the same command to retry only those",
            outcome["completions_unscored"],
        )


if __name__ == "__main__":
    main()
