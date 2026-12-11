"""Fallback bundles for the questions the registered rule left without a page: from the scrapes already made (no new
search or scrape), the first 3 candidates in search order whose scrape succeeded and whose page the pipeline's
documents.extract_body and documents.split_passages turn into at least one passage, with none of crawl.process_scrape's
length, language, date or freshness filters. Same bundle rule as the registered bundles.

Usage: python realapp_fallback.py <grounded code dir> <questions.jsonl> <work dir>
Reads work/{candidates,scrapes,raw_scrapes,bundles,items}.jsonl; writes work/fallback_pages.jsonl,
work/bundles_all.jsonl and work/items_all.jsonl (the registered bundles and items unchanged, the fallback ones added)."""

import json
import sys
from datetime import date
from pathlib import Path

code_dir, questions_path, work = sys.argv[1:4]
sys.path.insert(0, code_dir)

from documents import doc_id_for, extract_body, normalize_url, resolve_published, site_of, split_passages  # noqa: E402
from prompts import render_documents  # noqa: E402
from split import GLIMMER, Units, bundle_documents, load_tokenizer  # noqa: E402

KEEP = 3
BUDGET = 5920
TODAY = date(2026, 12, 11)  # the fetch day, as crawl.process_scrape used it
out = Path(work)


def read(name: str) -> list[dict]:
    return [json.loads(line) for line in (out / name).open(encoding="utf-8") if line.strip()]


questions = [json.loads(line) for line in open(questions_path, encoding="utf-8") if line.strip()]
bundles, items = read("bundles.jsonl"), read("items.jsonl")
empty = [b["question_id"] for b in bundles if not b["documents"]]
raw_by_url = {normalize_url(r["url"]): r for r in read("raw_scrapes.jsonl")}
drop_reason = {(s["question_id"], normalize_url(s["url"])): s.get("reason") for s in read("scrapes.jsonl")}
candidates = read("candidates.jsonl")
tokenizer = load_tokenizer(GLIMMER)
by_question = {q["id"]: q for q in questions}

fallback_pages, new_bundles, new_items = [], [], []
for qid in empty:
    docs = []
    for cand in (c for c in candidates if c["question_id"] == qid and c["skip"] is None):
        raw = raw_by_url.get(normalize_url(cand["url"]))
        if raw is None or raw.get("error"):
            continue
        metadata = raw.get("metadata") or {}
        title = (metadata.get("ogTitle") or metadata.get("title") or cand.get("title") or "").strip()
        paragraphs = extract_body(raw.get("markdown") or "", title)
        passages = split_passages(paragraphs) if paragraphs else []
        if not passages:
            continue
        published, date_source = resolve_published(metadata, paragraphs, cand.get("search_date"), TODAY)
        docs.append(
            {
                "doc_id": doc_id_for(cand["url"]),
                "url": cand["url"],
                "final_url": metadata.get("url") or cand["url"],
                "title": title,
                "site": site_of(cand["url"]),
                "published": published.isoformat() if published else None,
                "date_source": date_source,
                "category": qid,
                "query": by_question[qid]["query"],
                "words": sum(len(p.split()) for p in paragraphs),
                "paragraphs": paragraphs,
                "passages": passages,
                "fetched_at": raw["fetched_at"],
                "search_rank": cand["rank"],
                "search_source": cand["source"],
                "registered_rule_drop_reason": drop_reason.get((qid, normalize_url(cand["url"]))),
                "question_id": qid,
                "fallback": True,
            }
        )
        if len(docs) == KEEP:
            break
    fallback_pages.extend(docs)
    if not docs:
        continue
    cutter = Units(docs, tokenizer, BUDGET)
    cap = BUDGET // len(docs)
    units = [cutter.leading(d["doc_id"], cap) for d in docs]
    documents = bundle_documents(units, {d["doc_id"]: d for d in docs})
    for document, d in zip(documents, docs, strict=True):
        document |= {
            "final_url": d["final_url"],
            "fetched_at": d["fetched_at"],
            "date_source": d["date_source"],
            "source_passage_count": len(d["passages"]),
            "registered_rule_drop_reason": d["registered_rule_drop_reason"],
        }
    tokens = len(tokenizer.encode(render_documents(documents)).ids)
    bundle_id = f"realapp-{qid}-fallback"
    new_bundles.append(
        {"bundle_id": bundle_id, "question_id": qid, "fallback": True, "tokens": tokens, "cap_per_document": cap, "documents": documents}
    )
    new_items.append(
        {
            "id": qid,
            "bundle_id": bundle_id,
            "question": by_question[qid]["question"],
            "documents": documents,
            "answerable": False,
            "trial_expected": by_question[qid]["expected"],
            "fallback": True,
        }
    )

with (out / "fallback_pages.jsonl").open("w", encoding="utf-8") as handle:
    handle.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in fallback_pages)
all_bundles = [b for b in bundles if b["documents"]] + new_bundles
order = {q["id"]: n for n, q in enumerate(questions)}
all_items = sorted(items + new_items, key=lambda item: order[item["id"]])
with (out / "bundles_all.jsonl").open("w", encoding="utf-8") as handle:
    handle.writelines(json.dumps(b, ensure_ascii=False) + "\n" for b in sorted(all_bundles, key=lambda b: order[b["question_id"]]))
with (out / "items_all.jsonl").open("w", encoding="utf-8") as handle:
    handle.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in all_items)
for b in new_bundles:
    print(b["question_id"], "pages", len(b["documents"]), "tokens", b["tokens"], [(d["url"][:70], d["registered_rule_drop_reason"], d["published"]) for d in b["documents"]])
print("items", len(all_items), "fallback", len(new_items), "empty after fallback", [q for q in empty if q not in {b["question_id"] for b in new_bundles}])
