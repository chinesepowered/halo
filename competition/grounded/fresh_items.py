"""Make fresh eval items of the published kinds with one command: crawl pages from a date window (crawl.py), bundle
them (split.py), write and verify items as our own fresh run did (make_items.py, verify_items.py,
add_answer_variants.py), drop what overlaps the published data, keep the recorded mix and audit the result
(check_overlap.py, qa_report.py, validate_items.py). Writes <out>/fresh_items.jsonl, which run_eval.sh --items
scores; a re-run with the same --out resumes, and --dry-run prints the commands and calls no service."""

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Self

from documents import normalize_url
from huggingface_hub import HfApi, hf_hub_download
from jsonl import read_jsonl, write_jsonl
from published import DATASET_REPO, DATASET_REVISION
from scoring import normalize
from split import drop_overlap_with_heldout
from teacher_client import SERVICES
from verify_items import select

logger = logging.getLogger(__name__)

SCRIPTS = Path(__file__).resolve().parent
# The published files at published.DATASET_REVISION: the documents a fresh crawl must not fetch again, and every eval
# and train items file the fresh items must not overlap.
PUBLISHED_DOCUMENTS = (
    "documents/documents_eval.jsonl",
    "documents/documents_pilot.jsonl",
    "documents/documents_train.jsonl",
)
PUBLISHED_ITEMS = (
    "eval/eval_items_v2.jsonl",
    "eval/items_eval_final_variants.jsonl",
    "eval/items_hard_eval.jsonl",
    "train/items_hard_train.jsonl",
    "train/items_rl_v2_clean.jsonl",
    "train/items_similar_to_heldout.jsonl",
    "train/items_train.jsonl",
    "train/pool_sft_v2.jsonl",
)
TEACHER = "zai-org/GLM-5.3"
# GLM-5.3 on Nebius at its default reasoning spends the whole output budget reasoning and writes no items.
TEACHER_PARAMS = {"nebius": {"reasoning_effort": "low"}}
# The verifier, gpt-4.1-mini, by its model id on each service that serves it.
VERIFIERS = {"openrouter": "openai/gpt-4.1-mini", "openai": "gpt-4.1-mini"}


@dataclass(frozen=True)
class Split:
    """One split split.py builds: the teacher's output budget on its bundles and the largest share of abstaining items
    verification and the final pick keep."""

    max_tokens: int
    abstaining_share: float


# Standard, then hard.
SPLITS = {"eval": Split(6000, 0.25), "hard_eval": Split(10000, 0.3)}


@dataclass(frozen=True)
class Key:
    """Where a script gets one service's key: the file ``file`` names, else the environment variable ``env``."""

    file: str | None
    env: str

    @classmethod
    def for_service(cls, file: str | None, service: str) -> Self:
        """A model service's key: the file given, else $<SERVICE>_API_KEY."""
        return cls(file, f"{service.upper()}_API_KEY")

    @property
    def missing(self) -> bool:
        return self.file is None and not os.environ.get(self.env, "").strip()


@dataclass(frozen=True)
class Command:
    """One script run: its arguments, the environment variable whose value it reads as its key file on stdin, and
    the variable it must not inherit (one it would read in place of its key file)."""

    argv: tuple[str, ...]
    stdin_env: str | None = None
    unset_env: str | None = None

    def shell(self) -> str:
        """The run as a shell line that does the same, naming the key's variable and never its value."""
        line = shlex.join(self.argv)
        if self.unset_env:
            line = f"env -u {self.unset_env} {line}"
        return f"printenv {self.stdin_env} | {line}" if self.stdin_env else line

    def run(self) -> int:
        """Run the script and return its exit code."""
        env = {name: value for name, value in os.environ.items() if name != self.unset_env}
        stdin = os.environ[self.stdin_env] if self.stdin_env else None
        return subprocess.run(self.argv, input=stdin, text=True, env=env, check=False).returncode


def keyed(argv: list, key: Key, reads_env: bool = False) -> Command:
    """``argv`` with its key: the key file when one is given (and its variable unset, for a script that reads that
    variable first), else the variable, which the script reads itself or gets on stdin as its key file."""
    argv = [str(arg) for arg in argv]
    if key.file:
        return Command((*argv, "--key-file", key.file), unset_env=key.env if reads_env else None)
    if reads_env:
        return Command(tuple(argv))
    return Command((*argv, "--key-file", "/dev/stdin"), stdin_env=key.env)


def plain(argv: list) -> Command:
    return Command(tuple(str(arg) for arg in argv))


def run_script(command: Command, dry_run: bool, may_fail: bool = False) -> None:
    """Print the command (dry run) or run it; a failure stops the run unless ``may_fail``."""
    if dry_run:
        sys.stdout.write(command.shell() + "\n")
        return
    logger.info("$ %s", command.shell())
    code = command.run()
    if code and not may_fail:
        raise SystemExit(f"{Path(command.argv[1]).name} exited with {code}; fix the cause and re-run to resume")


def run_step(description: str, action: Callable[[], object], dry_run: bool) -> None:
    """Print what an in-process step does (dry run) or do it."""
    if dry_run:
        sys.stdout.write(f"# in-process: {description}\n")
        return
    logger.info("%s", description)
    action()


def note(text: str, dry_run: bool) -> None:
    """Say why a step is left out: in the printed plan (dry run) or the log."""
    if dry_run:
        sys.stdout.write(f"# {text}\n")
    else:
        logger.info("%s", text)


def download_published(published: Path) -> None:
    """Fetch the published files at the pinned revision into ``published``, each once; raises when that revision holds
    a documents, eval or train file the lists above leave out."""
    wanted = (*PUBLISHED_DOCUMENTS, *PUBLISHED_ITEMS)
    folders = {name.split("/")[0] for name in wanted}
    listed = HfApi().list_repo_files(DATASET_REPO, repo_type="dataset", revision=DATASET_REVISION)
    unlisted = sorted(f for f in listed if f.endswith(".jsonl") and f.split("/")[0] in folders and f not in wanted)
    if unlisted:
        raise SystemExit(f"{DATASET_REPO}@{DATASET_REVISION} also holds {unlisted}: add them to PUBLISHED_*")
    for name in wanted:
        hf_hub_download(DATASET_REPO, name, repo_type="dataset", revision=DATASET_REVISION, local_dir=published)


def require_window(crawl_log: Path, start: date, end: date) -> None:
    """Raise when ``crawl_log`` records a crawl of another window, which a re-run would extend instead of replace."""
    if crawl_log.exists():
        window = json.loads(crawl_log.read_text())["search_window"]
        if window != [start.isoformat(), end.isoformat()]:
            raise SystemExit(f"{crawl_log.parent} holds a crawl of {window[0]} to {window[1]}: pass another --out")


def drop_published_documents(crawl: Path, kept: Path, published: Path) -> None:
    """Write to ``kept`` the crawled documents that repeat, retell or share a title or URL with no published document,
    by split.py's rule and thresholds between train and held-out documents, with a report of the others; raises when
    none is left."""
    docs = read_jsonl(crawl / "docs_eval.jsonl")
    held = [doc for name in PUBLISHED_DOCUMENTS for doc in read_jsonl(published / name)]
    fresh, dropped, _ = drop_overlap_with_heldout(docs, held, jaccard=0.2, cosine=0.5)
    if not fresh:
        raise SystemExit(f"none of the {len(docs)} crawled documents is left: widen the window or raise --max-scrapes")
    kept.mkdir(exist_ok=True)
    write_jsonl(kept / "docs_eval.jsonl", fresh)
    report = {"crawled": len(docs), "kept": len(fresh), "dropped": dropped}
    (kept / "filter_report.json").write_text(json.dumps(report, indent=1) + "\n")


def holds_items_of(path: Path, source: Path) -> bool:
    """Whether ``path`` holds the items of ``source``, by id and in order; add_answer_variants.py rewrites every item,
    so its output is current when it does."""
    return path.exists() and [i["id"] for i in read_jsonl(path)] == [i["id"] for i in read_jsonl(source)]


def assemble(out: Path, totals: dict[str, int]) -> None:
    """Drop each verified item the overlap audit flags (its question, or a document) and each whose question an
    earlier item asks, then keep each split's recorded mix (verify_items.select, seed 0): fresh_items.jsonl, standard
    items first, and fresh_items.report.json."""
    audit = json.loads((out / "overlap_candidates.json").read_text())
    similar = {pair["heldout"] for pair in audit["similar_questions"]}
    repeated = {question.strip().lower() for question in audit["repeated_questions"]}
    documents = set(audit["shared_doc_ids"]) | {pair["heldout"] for pair in audit["near_duplicates"]}
    urls = set(audit["shared_urls"])
    verified, dropped, picked, asked = {}, {}, {}, {}
    for split, setting in SPLITS.items():
        items, kept = read_jsonl(out / f"items_{split}_final_variants.jsonl"), []
        for item in items:
            question = normalize(item["question"])
            if str(item["id"]) in similar or item["question"].strip().lower() in repeated:
                dropped[item["id"]] = "question_like_a_published_one"
            elif any(d["doc_id"] in documents or normalize_url(d["url"]) in urls for d in item["documents"]):
                dropped[item["id"]] = "document_like_a_published_one"
            elif question in asked:
                dropped[item["id"]] = f"repeats_question_of:{asked[question]}"
            else:
                asked[question] = item["id"]
                kept.append(item)
        verified[split] = len(items)
        picked[split] = select(kept, totals[split], setting.abstaining_share, 0)
    fresh = [item for items in picked.values() for item in items]
    write_jsonl(out / "fresh_items.jsonl", fresh)
    report = {
        "verified": verified,
        "dropped": dropped,
        "written": {split: len(items) for split, items in picked.items()},
        "written_by_kind": dict(Counter(item["kind"] for item in fresh)),
        "written_abstaining": sum(not item["answerable"] for item in fresh),
        "bundles": len({item["bundle_id"] for item in fresh}),
        "documents": len({doc["doc_id"] for item in fresh for doc in item["documents"]}),
    }
    (out / "fresh_items.report.json").write_text(json.dumps(report, indent=1) + "\n")
    if not fresh:
        raise SystemExit(f"no fresh item is left: see {out / 'fresh_items.report.json'}")


def crawl_credits(crawl_log: Path) -> str:
    """The Firecrawl credits the crawl log counts, or a placeholder before the crawl has run."""
    return str(json.loads(crawl_log.read_text())["credits_total"]) if crawl_log.exists() else "<crawl log credits>"


def _positive(text: str) -> int:
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive whole number")
    return int(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="start", type=date.fromisoformat, required=True, help="first day, YYYY-MM-DD")
    parser.add_argument("--to", dest="end", type=date.fromisoformat, required=True, help="last day, YYYY-MM-DD")
    parser.add_argument("--out", required=True, help="output directory; a re-run with the same one resumes")
    parser.add_argument("--max-scrapes", type=_positive, default=100, help="pages to scrape (our run: 100)")
    parser.add_argument("--queries", help="search queries YAML with an eval pass (default: crawl.py's)")
    parser.add_argument(
        "--per-query", type=_positive, help="search results per source and query (default: crawl.py's)"
    )
    parser.add_argument("--service", choices=sorted(SERVICES), default="nebius", help="the teacher's service")
    parser.add_argument("--teacher", default=TEACHER, help="the teacher's model id on --service")
    parser.add_argument(
        "--teacher-params",
        type=json.loads,
        help="the teacher's extra request parameters as a JSON object (default: TEACHER_PARAMS of --service)",
    )
    parser.add_argument("--firecrawl-key-file", help="file holding the Firecrawl key (default: $FIRECRAWL_API_KEY)")
    parser.add_argument(
        "--teacher-key-file", help="file holding the teacher service's key (default: $<SERVICE>_API_KEY, e.g. NEBIUS)"
    )
    parser.add_argument(
        "--verifier-service",
        choices=sorted(VERIFIERS),
        default="openrouter",
        help="the verifier's service (our run: openai)",
    )
    parser.add_argument(
        "--verifier-key-file",
        help="file holding the verifier service's key (default: $<SERVICE>_API_KEY, e.g. OPENROUTER)",
    )
    parser.add_argument("--token-cap", type=_positive, help="tokens per model service in the run's ledger")
    parser.add_argument("--standard-items", type=_positive, default=110, help="standard items to keep")
    parser.add_argument("--hard-items", type=_positive, default=90, help="hard items to keep")
    parser.add_argument("--dry-run", action="store_true", help="print the commands; download and call nothing")
    args = parser.parse_args()
    if args.start > args.end:
        parser.error(f"--from {args.start} is after --to {args.end}")
    if args.teacher_params is not None and not isinstance(args.teacher_params, dict):
        parser.error("--teacher-params is not a JSON object")
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    out = Path(args.out)
    published, crawl, kept = out / "published", out / "crawl", out / "crawl_filtered"
    ledger, dry_run = out / "usage.jsonl", args.dry_run
    firecrawl = Key(args.firecrawl_key_file, "FIRECRAWL_API_KEY")
    teacher = Key.for_service(args.teacher_key_file, args.service)
    verifier = Key.for_service(args.verifier_key_file, args.verifier_service)
    for key, flag in (
        (firecrawl, "--firecrawl-key-file"),
        (teacher, "--teacher-key-file"),
        (verifier, "--verifier-key-file"),
    ):
        if key.file and not Path(key.file).is_file():
            raise SystemExit(f"{flag} {key.file} is not a file")
        if key.missing:
            if not dry_run:
                raise SystemExit(f"no key: pass {flag} or set {key.env}")
            note(f"no key yet: pass {flag} or set {key.env}", dry_run)
    require_window(crawl / "crawl_log_eval.json", args.start, args.end)
    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)
    python = sys.executable
    cap = ["--token-cap", args.token_cap] if args.token_cap else []
    published_items = [published / name for name in PUBLISHED_ITEMS]

    run_step(
        f"download the published documents and items files of {DATASET_REPO}@{DATASET_REVISION} into {published}",
        lambda: download_published(published),
        dry_run,
    )
    search = ["--queries", args.queries] if args.queries else []
    search += ["--per-query", args.per_query] if args.per_query else []
    window = ["--search-from", args.start, "--search-to", args.end, "--accept-from", args.start]
    exclude = ["--exclude", *(published / name for name in PUBLISHED_DOCUMENTS)]
    crawl_args = [python, SCRIPTS / "crawl.py", "--pass-name", "eval", "--out-dir", crawl, *window, *search]
    crawl_args += ["--max-scrapes", args.max_scrapes, *exclude]
    run_script(keyed(crawl_args, firecrawl, reads_env=True), dry_run)
    run_step(
        f"keep the crawled documents no published document repeats or retells, in {kept / 'docs_eval.jsonl'}",
        lambda: drop_published_documents(crawl, kept, published),
        dry_run,
    )
    unbuilt = [split for split in SPLITS if not (out / f"bundles_{split}.jsonl").exists()]
    if unbuilt:
        bundle = [python, SCRIPTS / "split.py", "--crawl-dir", kept, "--out-dir", out, "--splits", *unbuilt]
        run_script(plain(bundle), dry_run)
    else:
        note(f"split.py: the bundles in {out} stay as an earlier run built them", dry_run)
    model = ["--service", args.service, "--teacher", args.teacher, "--ledger", ledger, *cap]
    params = TEACHER_PARAMS.get(args.service, {}) if args.teacher_params is None else args.teacher_params
    for split, setting in SPLITS.items():
        make = [python, SCRIPTS / "make_items.py", "--data-dir", out, "--split", split, *model]
        make += ["--max-tokens", setting.max_tokens, *(["--params", json.dumps(params)] if params else [])]
        run_script(keyed(make, teacher), dry_run)
    for split, setting in SPLITS.items():
        verify = [python, SCRIPTS / "verify_items.py", "--data-dir", out, "--split", split, "--ledger", ledger]
        verify += ["--verifier-service", args.verifier_service, "--verifier", VERIFIERS[args.verifier_service]]
        verify += ["--unanswerable-share", setting.abstaining_share, *cap]
        run_script(keyed(verify, verifier), dry_run)
    review = out / "freshness_review.json"
    run_step(
        f"write {review} with no hand verdicts: split.py already dropped every document documents.is_fresh flags",
        lambda: review.write_text(json.dumps({"kept_on_review": {}, "flagged": {}}) + "\n"),
        dry_run,
    )
    stale = [python, SCRIPTS / "filter_stale.py", "--data-dir", out, "--splits", *SPLITS, "--review", review]
    run_script(plain([*stale, "--out", out / "stale_documents.json"]), dry_run)
    variants = {split: out / f"items_{split}_final_variants.jsonl" for split in SPLITS}
    for split, path in variants.items():
        source = out / f"items_{split}_final.jsonl"
        if holds_items_of(path, source):
            note(f"add_answer_variants.py: {path} already holds the items of {source}", dry_run)
        else:
            add = [python, SCRIPTS / "add_answer_variants.py", "--items", source, "--out", path, *model]
            run_script(keyed(add, teacher), dry_run)
    audit = [python, SCRIPTS / "check_overlap.py", "--train", *published_items, "--heldout"]
    candidates = out / "overlap_candidates.json"
    if not dry_run:
        candidates.unlink(missing_ok=True)
    run_script(plain([*audit, *variants.values(), "--out", candidates]), dry_run, may_fail=True)
    if not dry_run and not candidates.exists():
        raise SystemExit(f"check_overlap.py wrote no {candidates}")
    totals = {"eval": args.standard_items, "hard_eval": args.hard_items}
    run_step(
        f"drop the items it flags and repeated questions, keep {totals} items, in {out / 'fresh_items.jsonl'}",
        lambda: assemble(out, totals),
        dry_run,
    )
    fresh = out / "fresh_items.jsonl"
    run_script(plain([*audit, fresh, "--out", out / "overlap_report.json"]), dry_run)
    qa = [python, SCRIPTS / "qa_report.py", "--data-dir", out, "--train", *published_items, "--heldout", fresh]
    qa += ["--ledger", ledger, "--firecrawl-credits", crawl_credits(crawl / "crawl_log_eval.json")]
    run_script(plain([*qa, "--out", out / "qa_report.json"]), dry_run)
    run_script(plain([python, SCRIPTS / "validate_items.py", fresh]), dry_run)
    if not dry_run:
        logger.info("wrote %s; score it with: bash competition/grounded/run_eval.sh --items %s", fresh, fresh)


if __name__ == "__main__":
    main()
