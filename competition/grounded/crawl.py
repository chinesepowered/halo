"""Crawl one pass of fresh documents with Firecrawl: search each query over a date window, scrape the results to
markdown, clean and filter them, and split the keepers into passages.

Writes, under --out-dir: candidates_<pass>.jsonl (search results), raw_<pass>.jsonl (scraped markdown and metadata),
scrapes_<pass>.jsonl (one outcome per scraped URL), docs_<pass>.jsonl (accepted documents) and crawl_log_<pass>.json
(counts and credits). Re-running resumes: searched queries and scraped URLs are not fetched again. --reprocess
rebuilds the outcomes and documents from the raw scrapes with no network call.
"""

import argparse
import json
import logging
import os
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import requests
import yaml
from documents import (
    doc_id_for,
    english_ratio,
    extract_body,
    is_fresh,
    normalize_url,
    reject_body,
    reject_url,
    resolve_published,
    site_of,
    split_passages,
)
from jsonl import append_jsonl, read_jsonl

logger = logging.getLogger(__name__)

API = "https://api.firecrawl.dev/v2"


class FirecrawlClient:
    """Firecrawl v2 search and scrape with retries on rate limits and server errors; sums reported credits."""

    def __init__(self, key: str, timeout: int = 120):
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        self.timeout = timeout
        self.credits = 0
        self._lock = threading.Lock()

    def remaining_credits(self) -> int | None:
        """Return the team's remaining credits, or None when the endpoint does not answer."""
        try:
            response = self.session.get(f"{API}/team/credit-usage", timeout=30)
            return int(response.json()["data"]["remainingCredits"])
        except (requests.RequestException, KeyError, ValueError, TypeError):
            return None

    def search(self, query: str, tbs: str, limit: int) -> list[dict]:
        """Return web and news results for a query, each with url, title, description, search_date and source."""
        body = {"query": query, "limit": limit, "sources": [{"type": "web"}, {"type": "news"}], "tbs": tbs}
        response = self._post("search", body)
        if response is None or response.status_code != 200:
            logger.warning("search %r failed: %s", query, None if response is None else response.status_code)
            return []
        payload = response.json()
        self._add_credits(payload.get("creditsUsed", 0))
        results = []
        for source, rows in (payload.get("data") or {}).items():
            for rank, row in enumerate(rows or []):
                if row.get("url"):
                    results.append(
                        {
                            "url": row["url"],
                            "title": row.get("title") or "",
                            "description": row.get("description") or row.get("snippet") or "",
                            "search_date": row.get("date"),
                            "source": source,
                            "rank": rank,
                        }
                    )
        return results

    def scrape(self, url: str) -> dict:
        """Return {markdown, metadata, credits} for a page, or {error} when the scrape fails."""
        body = {"url": url, "formats": ["markdown"], "onlyMainContent": True, "blockAds": True}
        body |= {"removeBase64Images": True, "timeout": 30000, "maxAge": 7 * 24 * 3600 * 1000}
        response = self._post("scrape", body)
        if response is None:
            return {"error": "no_response"}
        try:
            payload = response.json()
        except ValueError:
            return {"error": f"http_{response.status_code}"}
        if response.status_code != 200 or not payload.get("success"):
            return {"error": f"http_{response.status_code}"}
        data = payload.get("data") or {}
        metadata = data.get("metadata") or {}
        credits = int(metadata.get("creditsUsed", 1) or 0)
        self._add_credits(credits)
        return {"markdown": data.get("markdown") or "", "metadata": metadata, "credits": credits}

    def _add_credits(self, credits: int) -> None:
        with self._lock:
            self.credits += int(credits or 0)

    def _post(self, path: str, body: dict) -> requests.Response | None:
        for attempt in range(5):
            try:
                response = self.session.post(f"{API}/{path}", json=body, timeout=self.timeout)
            except requests.RequestException as error:
                logger.warning("%s attempt %d: %s", path, attempt + 1, type(error).__name__)
                time.sleep(2**attempt)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                delay = float(response.headers.get("Retry-After") or 3 * 2**attempt)
                time.sleep(min(delay, 60))
                continue
            return response
        return None


def tbs_window(start: date, end: date) -> str:
    """Return the search engine's custom date-range filter for [start, end]."""
    return f"cdr:1,cd_min:{start.month}/{start.day}/{start.year},cd_max:{end.month}/{end.day}/{end.year}"


def process_scrape(raw: dict, candidate: dict, accept_from: date, today: date) -> dict:
    """Return the outcome of one scraped page: a drop reason, or the accepted document under `doc`."""
    outcome = {"url": candidate["url"], "category": candidate["category"], "query": candidate["query"]}
    if raw.get("error"):
        return outcome | {"outcome": "drop", "reason": raw["error"]}
    url_reason = reject_url(candidate["url"])
    if url_reason:
        return outcome | {"outcome": "drop", "reason": url_reason}
    metadata = raw.get("metadata") or {}
    status = int(metadata.get("statusCode") or 200)
    if status != 200:
        return outcome | {"outcome": "drop", "reason": f"http_{status}"}
    title = (metadata.get("ogTitle") or metadata.get("title") or candidate.get("title") or "").strip()
    paragraphs = extract_body(raw.get("markdown") or "", title)
    language = metadata.get("language")
    reason = reject_body(title, paragraphs, language if isinstance(language, str) else None)
    words = sum(len(p.split()) for p in paragraphs)
    outcome |= {"words": words, "english_ratio": round(english_ratio("\n".join(paragraphs)), 3)}
    if reason:
        return outcome | {"outcome": "drop", "reason": reason}
    published, date_source = resolve_published(metadata, paragraphs, candidate.get("search_date"), today)
    outcome |= {"published": published.isoformat() if published else None, "date_source": date_source}
    if published is None:
        return outcome | {"outcome": "drop", "reason": "no_date"}
    if not accept_from <= published <= today + timedelta(days=1):
        return outcome | {"outcome": "drop", "reason": "date_out_of_window"}
    passages = split_passages(paragraphs)
    if len(passages) < 3:
        return outcome | {"outcome": "drop", "reason": "too_few_passages"}
    if not is_fresh(title, passages, candidate["url"]):
        return outcome | {"outcome": "drop", "reason": "stale_content"}
    doc = {
        "doc_id": doc_id_for(candidate["url"]),
        "url": candidate["url"],
        "final_url": metadata.get("url") or candidate["url"],
        "title": title,
        "site": site_of(candidate["url"]),
        "published": published.isoformat(),
        "date_source": date_source,
        "category": candidate["category"],
        "query": candidate["query"],
        "words": words,
        "paragraphs": paragraphs,
        "passages": passages,
    }
    return outcome | {"outcome": "keep", "doc": doc}


class Quota:
    """Caps accepted documents per domain category and per site, and stops scraping a site whose first two scrapes
    yielded no document."""

    def __init__(self, category_cap: int, site_cap: int):
        self.category_cap, self.site_cap = category_cap, site_cap
        self.categories: Counter = Counter()
        self.sites: Counter = Counter()
        self.misses: Counter = Counter()

    def is_open(self, category: str, site: str) -> bool:
        return self.categories[category] < self.category_cap and self.sites[site] < self.site_cap

    def worth_scraping(self, category: str, site: str) -> bool:
        return self.is_open(category, site) and not (self.misses[site] >= 2 and self.sites[site] == 0)

    def take(self, category: str, site: str) -> None:
        self.categories[category] += 1
        self.sites[site] += 1

    def miss(self, site: str) -> None:
        self.misses[site] += 1


def interleave(candidates_by_query: dict[tuple[str, str], list[dict]]) -> list[dict]:
    """Order candidates rank by rank across all queries, so every domain and query gets its best results first."""
    ordered = []
    depth = max((len(v) for v in candidates_by_query.values()), default=0)
    for rank in range(depth):
        for rows in candidates_by_query.values():
            if rank < len(rows):
                ordered.append(rows[rank])
    return ordered


def gather_candidates(client: FirecrawlClient, args, queries: dict, out: Path) -> list[dict]:
    """Search every query not searched before, append its results, and return all candidates in scrape order."""
    path = out / f"candidates_{args.pass_name}.jsonl"
    done = {(r["category"], r["query"]) for r in read_jsonl(path)}
    tbs = tbs_window(date.fromisoformat(args.search_from), date.fromisoformat(args.search_to))
    for category, items in queries.items():
        for query in items:
            if (category, query) in done:
                continue
            results = client.search(query, tbs, args.per_query)
            logger.info("search %-24s %-45r %d results", category, query, len(results))
            for row in results:
                append_jsonl(path, row | {"category": category, "query": query})
            if not results:
                append_jsonl(path, {"category": category, "query": query, "url": None})
    by_query: dict[tuple[str, str], list[dict]] = {}
    for row in read_jsonl(path):
        if row.get("url"):
            by_query.setdefault((row["category"], row["query"]), []).append(row)
    for rows in by_query.values():
        rows.sort(key=lambda r: (r["rank"], r["source"] != "news"))
    return interleave(by_query)


def excluded_urls(paths: list[str]) -> set[str]:
    """Return normalized URLs already scraped or accepted by other passes."""
    urls = set()
    for path in paths:
        for row in read_jsonl(Path(path)):
            for key in ("url", "final_url"):
                if row.get(key):
                    urls.add(normalize_url(row[key]))
            if row.get("doc"):
                urls.add(normalize_url(row["doc"]["url"]))
    return urls


def crawl(args, queries: dict, out: Path, today: date) -> None:
    """Fetch and process one pass, resuming from what earlier runs already wrote."""
    key = os.environ.get("FIRECRAWL_API_KEY") or Path(args.key_file).read_text().strip()
    client = FirecrawlClient(key)
    credits_before = client.remaining_credits()
    candidates = gather_candidates(client, args, queries, out)
    raw_path, outcome_path = out / f"raw_{args.pass_name}.jsonl", out / f"scrapes_{args.pass_name}.jsonl"
    docs_path = out / f"docs_{args.pass_name}.jsonl"
    outcomes = read_jsonl(outcome_path)
    scraped = {normalize_url(o["url"]) for o in outcomes}
    quota = Quota(args.category_cap, args.site_cap)
    for o in outcomes:
        if o["outcome"] == "keep":
            quota.take(o["category"], o["doc"]["site"])
        elif o.get("reason") != "quota_full":
            quota.miss(site_of(o["url"]))
    skip = excluded_urls(args.exclude) | scraped
    accept_from = date.fromisoformat(args.accept_from)
    pending = []
    url_drops: Counter = Counter()
    for candidate in candidates:
        key_url = normalize_url(candidate["url"])
        if key_url in skip:
            continue
        skip.add(key_url)
        reason = reject_url(candidate["url"])
        if reason:
            url_drops[reason] += 1
            continue
        pending.append(candidate)
    logger.info("%d candidates to consider, %d dropped by URL: %s", len(pending), sum(url_drops.values()), url_drops)
    budget = args.max_scrapes - len(outcomes)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        in_flight: dict = {}
        queue = iter(pending)
        exhausted = False
        while True:
            while not exhausted and len(in_flight) < args.workers and budget > 0:
                candidate = next(queue, None)
                if candidate is None:
                    exhausted = True
                    break
                if not quota.worth_scraping(candidate["category"], site_of(candidate["url"])):
                    continue
                in_flight[pool.submit(client.scrape, candidate["url"])] = candidate
                budget -= 1
            if not in_flight:
                break
            finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished:
                candidate = in_flight.pop(future)
                raw = future.result()
                append_jsonl(raw_path, {"url": candidate["url"], "candidate": candidate} | raw)
                result = process_scrape(raw, candidate, accept_from, today)
                result["credits"] = raw.get("credits", 0)
                if result["outcome"] == "keep":
                    if quota.is_open(candidate["category"], result["doc"]["site"]):
                        quota.take(candidate["category"], result["doc"]["site"])
                        append_jsonl(docs_path, result["doc"])
                    else:
                        result |= {"outcome": "drop", "reason": "quota_full"}
                        result.pop("doc")
                else:
                    quota.miss(site_of(candidate["url"]))
                append_jsonl(outcome_path, result)
                logger.info("%-4s %-22s %s", result["outcome"], result.get("reason", ""), candidate["url"][:110])
    write_log(args, out, client.credits, credits_before, client.remaining_credits(), url_drops)


def reprocess(args, out: Path, today: date) -> None:
    """Rebuild outcomes and documents from the raw scrapes, applying the current cleaning, filters and quotas."""
    accept_from = date.fromisoformat(args.accept_from)
    quota = Quota(args.category_cap, args.site_cap)
    outcome_path, docs_path = out / f"scrapes_{args.pass_name}.jsonl", out / f"docs_{args.pass_name}.jsonl"
    outcome_path.unlink(missing_ok=True)
    docs_path.unlink(missing_ok=True)
    for raw in read_jsonl(out / f"raw_{args.pass_name}.jsonl"):
        candidate = raw["candidate"]
        result = process_scrape(raw, candidate, accept_from, today)
        result["credits"] = raw.get("credits", 0)
        if result["outcome"] == "keep":
            if quota.is_open(candidate["category"], result["doc"]["site"]):
                quota.take(candidate["category"], result["doc"]["site"])
                append_jsonl(docs_path, result["doc"])
            else:
                result |= {"outcome": "drop", "reason": "quota_full"}
                result.pop("doc")
        append_jsonl(outcome_path, result)
    write_log(args, out, 0, None, None, Counter())


def write_log(args, out: Path, run_credits: int, before: int | None, after: int | None, url_drops: Counter) -> None:
    """Write the pass's summary: searches, scrapes, outcomes, documents per domain, and credits."""
    path = out / f"crawl_log_{args.pass_name}.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    outcomes = read_jsonl(out / f"scrapes_{args.pass_name}.jsonl")
    candidates = read_jsonl(out / f"candidates_{args.pass_name}.jsonl")
    docs = read_jsonl(out / f"docs_{args.pass_name}.jsonl")
    runs = previous.get("runs", [])
    if before is not None:
        runs.append(
            {
                "finished": datetime.now(UTC).isoformat(timespec="seconds"),
                "credits_reported": run_credits,
                "remaining_before": before,
                "remaining_after": after,
                "credits_by_balance": None if after is None else before - after,
            }
        )
    log = {
        "pass": args.pass_name,
        "search_window": [args.search_from, args.search_to],
        "accept_from": args.accept_from,
        "queries": len({(c["category"], c["query"]) for c in candidates}),
        "search_results": sum(1 for c in candidates if c.get("url")),
        "url_drops_last_run": dict(url_drops) or previous.get("url_drops_last_run", {}),
        "scraped": len(outcomes),
        "outcomes": dict(Counter(o.get("reason", "keep") for o in outcomes)),
        "documents": len(docs),
        "documents_by_category": dict(Counter(d["category"] for d in docs)),
        "date_sources": dict(Counter(d["date_source"].split(":")[0] for d in docs)),
        "scrape_credits": sum(o.get("credits", 0) for o in outcomes),
        "runs": runs,
        "credits_total": sum(r["credits_by_balance"] or r["credits_reported"] for r in runs),
    }
    path.write_text(json.dumps(log, indent=1) + "\n")
    logger.info("pass %s: %d documents, credits so far %d", args.pass_name, len(docs), log["credits_total"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pass-name", required=True, help="crawl pass: a top-level key of the queries file")
    parser.add_argument("--queries", default=str(Path(__file__).with_name("queries.yaml")))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--key-file", help="file holding the Firecrawl key, when FIRECRAWL_API_KEY is unset")
    parser.add_argument("--search-from", required=True, help="search window start, YYYY-MM-DD")
    parser.add_argument("--search-to", required=True, help="search window end, YYYY-MM-DD")
    parser.add_argument("--accept-from", required=True, help="earliest publication date kept, YYYY-MM-DD")
    parser.add_argument("--per-query", type=int, default=15, help="results per source (web, news) per query")
    parser.add_argument("--category-cap", type=int, default=80, help="documents kept per domain category")
    parser.add_argument("--site-cap", type=int, default=6, help="documents kept per site")
    parser.add_argument("--max-scrapes", type=int, default=400, help="scrapes in this pass, across runs")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--exclude", nargs="*", default=[], help="JSONL files whose URLs this pass must not scrape")
    parser.add_argument("--reprocess", action="store_true", help="rebuild outcomes and documents from raw scrapes")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    today = datetime.now(UTC).date()
    if args.reprocess:
        reprocess(args, out, today)
        return
    queries = yaml.safe_load(Path(args.queries).read_text())[args.pass_name]
    crawl(args, queries, out, today)


if __name__ == "__main__":
    main()
