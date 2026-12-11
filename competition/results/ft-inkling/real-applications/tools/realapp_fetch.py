"""Real-application trial, steps 1-3 of the pre-registered protocol: search each question's query once, scrape the
candidates rank by rank across questions with the pipeline's own client and document code, keep the first 3 accepted
pages per question, and build one bundle per question with the pipeline's bundle code.

Usage: python realapp_fetch.py <grounded code dir> <questions.jsonl> <firecrawl key file> <work dir>
Writes under <work dir>: searches.jsonl, candidates.jsonl, scrapes.jsonl, raw_scrapes.jsonl, pages.jsonl,
bundles.jsonl, items.jsonl and fetch_log.json. Never prints the key."""

import json
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, date, datetime
from pathlib import Path

code_dir, questions_path, key_file, work = sys.argv[1:5]
sys.path.insert(0, code_dir)

from crawl import FirecrawlClient, process_scrape, tbs_window  # noqa: E402
from documents import normalize_url, reject_url  # noqa: E402
from prompts import render_documents  # noqa: E402
from split import GLIMMER, Units, bundle_documents, load_tokenizer  # noqa: E402

SEARCH_FROM, SEARCH_TO = date(2026, 12, 5), date(2026, 12, 11)
ACCEPT_FROM = date(2026, 12, 5)
PER_SOURCE = 5
KEEP = 3
CREDIT_STOP = 145
STEALTH_CREDITS = 5  # the most one scrape can cost (Firecrawl's stealth retry)
BUDGET = 5920  # the eval's hard-bundle document budget: 6000 minus split.QUESTION_ALLOWANCE
WORKERS = 3

out = Path(work)
out.mkdir(parents=True, exist_ok=True)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


questions = [json.loads(line) for line in open(questions_path, encoding="utf-8") if line.strip()]
client = FirecrawlClient(Path(key_file).read_text().strip())
balance_before = client.remaining_credits()
started = now()
today = datetime.now(UTC).date()
tbs = tbs_window(SEARCH_FROM, SEARCH_TO)

# 1. One search per question, web and news, 5 per source, in the window.
searches, candidates = [], {}
for q in questions:
    credits_before = client.credits
    results = client.search(q["query"], tbs, PER_SOURCE)
    searched_at = now()
    searches.append(
        {
            "question_id": q["id"],
            "query": q["query"],
            "tbs": tbs,
            "searched_at": searched_at,
            "credits": client.credits - credits_before,
            "results": results,
        }
    )
    # crawl.py's order within a query: by rank, news before web at the same rank.
    ordered = sorted(results, key=lambda r: (r["rank"], r["source"] != "news"))
    seen, kept = set(), []
    for row in ordered:
        key = normalize_url(row["url"])
        reason = "repeated_url" if key in seen else reject_url(row["url"])
        seen.add(key)
        kept.append(row | {"question_id": q["id"], "skip": reason})
    candidates[q["id"]] = kept
write_jsonl(out / "searches.jsonl", searches)
write_jsonl(out / "candidates.jsonl", [c for q in questions for c in candidates[q["id"]]])
print(f"searches done: {client.credits} credits reported", flush=True)

# 2. Scrape rank by rank across questions; one scrape per URL, its outcome reused by any question that lists it.
queues = {q["id"]: [c for c in candidates[q["id"]] if c["skip"] is None] for q in questions}
accepted: dict[str, list[dict]] = {q["id"]: [] for q in questions}
question_by_id = {q["id"]: q for q in questions}
raw_by_url: dict[str, dict] = {}
scrape_log, raw_rows = [], []
lock = threading.Lock()


def scrape(url: str) -> dict:
    raw = client.scrape(url)
    return raw | {"fetched_at": now()}


def evaluate(qid: str, candidate: dict, raw: dict) -> dict:
    """The pipeline's outcome for one candidate of one question (crawl.process_scrape)."""
    c = candidate | {"category": qid, "query": question_by_id[qid]["query"]}
    result = process_scrape(raw, c, ACCEPT_FROM, today)
    return result


stopped_for_credits = False
position = 0
with ThreadPoolExecutor(max_workers=WORKERS) as pool:
    while True:
        # This round: each question still short of KEEP pages offers its candidate at `position`.
        round_items = []
        for q in questions:
            qid = q["id"]
            if len(accepted[qid]) < KEEP and position < len(queues[qid]):
                round_items.append((qid, queues[qid][position]))
        if not round_items:
            break
        to_fetch = []
        for qid, cand in round_items:
            key = normalize_url(cand["url"])
            if key not in raw_by_url and key not in {normalize_url(u) for u in to_fetch}:
                to_fetch.append(cand["url"])
        in_flight: dict = {}
        queue = iter(to_fetch)
        exhausted = False
        while True:
            while not exhausted and len(in_flight) < WORKERS:
                if client.credits + STEALTH_CREDITS * (len(in_flight) + 1) > CREDIT_STOP:
                    stopped_for_credits = True
                    exhausted = True
                    break
                url = next(queue, None)
                if url is None:
                    exhausted = True
                    break
                in_flight[pool.submit(scrape, url)] = url
            if not in_flight:
                break
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                url = in_flight.pop(future)
                raw = future.result()
                raw_by_url[normalize_url(url)] = raw
                raw_rows.append({"url": url} | raw)
                print(f"scraped {raw.get('credits', 0)}cr {'ERR ' + raw['error'] if raw.get('error') else 'ok'} {url[:100]}", flush=True)
        # Outcomes in question order for this round, from the scrapes now in hand.
        for qid, cand in round_items:
            raw = raw_by_url.get(normalize_url(cand["url"]))
            if raw is None:
                continue  # not scraped: the credit stop
            result = evaluate(qid, cand, raw)
            row = {
                "question_id": qid,
                "position": position,
                "rank": cand["rank"],
                "source": cand["source"],
                "url": cand["url"],
                "fetched_at": raw["fetched_at"],
                "credits": raw.get("credits", 0),
                "outcome": result["outcome"],
                "reason": result.get("reason"),
                "published": result.get("published"),
                "date_source": result.get("date_source"),
                "words": result.get("words"),
            }
            if result["outcome"] == "keep" and len(accepted[qid]) < KEEP:
                doc = result["doc"] | {"fetched_at": raw["fetched_at"], "search_rank": cand["rank"], "search_source": cand["source"]}
                accepted[qid].append(doc)
                row["kept_as"] = f"D{len(accepted[qid])}"
            scrape_log.append(row)
        if stopped_for_credits:
            break
        position += 1

write_jsonl(out / "scrapes.jsonl", scrape_log)
write_jsonl(out / "raw_scrapes.jsonl", raw_rows)
pages = [doc | {"question_id": qid} for qid, docs in accepted.items() for doc in docs]
write_jsonl(out / "pages.jsonl", pages)
print(f"scraping done: {client.credits} credits reported, stopped_for_credits={stopped_for_credits}", flush=True)

# 3. One bundle per question: pages in search order, each cut to its leading passages within an equal share of the
# budget (split.Units.leading), passages numbered by split.bundle_documents.
tokenizer = load_tokenizer(GLIMMER)
bundles, items = [], []
for q in questions:
    docs = accepted[q["id"]]
    if not docs:
        bundles.append({"bundle_id": f"realapp-{q['id']}", "question_id": q["id"], "documents": [], "retrieval_failure": True})
        continue
    cutter = Units(docs, tokenizer, BUDGET)
    cap = BUDGET // len(docs)
    units = [cutter.leading(d["doc_id"], cap) for d in docs]
    by_id = {d["doc_id"]: d for d in docs}
    documents = bundle_documents(units, by_id)
    for document, d in zip(documents, docs, strict=True):
        document |= {"final_url": d["final_url"], "fetched_at": d["fetched_at"], "date_source": d["date_source"], "source_passage_count": len(d["passages"])}
    tokens = len(tokenizer.encode(render_documents(documents)).ids)
    bundle = {"bundle_id": f"realapp-{q['id']}", "question_id": q["id"], "tokens": tokens, "cap_per_document": cap, "documents": documents}
    bundles.append(bundle)
    items.append(
        {
            "id": q["id"],
            "bundle_id": bundle["bundle_id"],
            "question": q["question"],
            "documents": documents,
            # eval.py's scorer needs gold answers for answerable items and this trial has none, so every item is
            # marked unanswerable for the scorer only; the pre-registered expectation is `trial_expected`.
            "answerable": False,
            "trial_expected": q["expected"],
        }
    )
write_jsonl(out / "bundles.jsonl", bundles)
write_jsonl(out / "items.jsonl", items)
balance_after = client.remaining_credits()
log = {
    "started": started,
    "finished": now(),
    "search_window": [SEARCH_FROM.isoformat(), SEARCH_TO.isoformat()],
    "accept_from": ACCEPT_FROM.isoformat(),
    "per_source": PER_SOURCE,
    "credits_reported": client.credits,
    "credits_search": sum(s["credits"] for s in searches),
    "credits_scrape": sum(r.get("credits", 0) for r in raw_rows),
    "balance_before": balance_before,
    "balance_after": balance_after,
    "credits_by_balance": None if balance_after is None or balance_before is None else balance_before - balance_after,
    "scrapes": len(raw_rows),
    "stopped_for_credits": stopped_for_credits,
    "pages_per_question": {q["id"]: len(accepted[q["id"]]) for q in questions},
    "bundle_tokens": {b["question_id"]: b.get("tokens") for b in bundles},
}
(out / "fetch_log.json").write_text(json.dumps(log, indent=1) + "\n")
print(json.dumps(log, indent=1))
