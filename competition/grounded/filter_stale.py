"""Drop held-out items whose bundle holds a stale document.

documents.is_fresh flags candidate documents of each split; a hand review file (--review) records a verdict for every
one, keeping those that are clearly fresh. Writes stale_documents.json (flagged and kept documents, with counts) and,
for each split, items_<split>_final.jsonl without the items of bundles that hold a flagged document; the original
items files stay as they are. Refuses to run while a flagged candidate has no verdict in the review file.
"""

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from documents import is_fresh, text_years
from jsonl import read_jsonl, write_jsonl

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="directory holding documents_<split> and items_<split>")
    parser.add_argument("--splits", nargs="+", default=["pilot", "eval"])
    parser.add_argument("--review", required=True, help="JSON of hand verdicts: kept_on_review and flagged, by url")
    parser.add_argument("--out", required=True, help="stale_documents.json to write")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    data = Path(args.data_dir)
    review = json.loads(Path(args.review).read_text())
    report = {
        "rule": "documents.is_fresh: a document is stale when its title and text name years (2000-2099), none of them "
        "2026 or later, and its URL path names no year of 2026 or later. Held-out documents it flags were reviewed by "
        "hand (text and URL): 'flagged' ones are old or undatable, 'kept_on_review' ones are clearly fresh.",
        "key": "url: match against items[].documents[].url",
        "flagged": [],
        "kept_on_review": [],
        "counts": {},
    }
    for split in args.splits:
        docs = read_jsonl(data / f"documents_{split}.jsonl")
        candidates = [d for d in docs if not is_fresh(d["title"], d["passages"], d["url"])]
        unreviewed = [d["url"] for d in candidates if d["url"] not in review["kept_on_review"] | review["flagged"]]
        if unreviewed:
            raise SystemExit(f"{split}: add a verdict to {args.review} for each of {unreviewed}")
        flagged = set()
        for doc in candidates:
            years = sorted(text_years(" ".join([doc["title"], *doc["passages"]])))
            entry = {"split": split, "url": doc["url"], "doc_id": doc["doc_id"], "title": doc["title"], "years": years}
            if doc["url"] in review["kept_on_review"]:
                report["kept_on_review"].append(entry | {"reason": review["kept_on_review"][doc["url"]]})
            else:
                report["flagged"].append(entry | {"note": review["flagged"][doc["url"]]})
                flagged.add(doc["url"])
        items = read_jsonl(data / f"items_{split}.jsonl")
        final = [i for i in items if not any(d["url"] in flagged for d in i["documents"])]
        write_jsonl(data / f"items_{split}_final.jsonl", final)
        bundles = read_jsonl(data / f"bundles_{split}.jsonl")
        report["counts"][split] = {
            "documents": len(docs),
            "rule_flags": len(candidates),
            "flagged": len(flagged),
            "kept_on_review": len(candidates) - len(flagged),
            "bundles": len(bundles),
            "bundles_with_flagged": sum(any(d["url"] in flagged for d in b["documents"]) for b in bundles),
            "items": len(items),
            "items_final": len(final),
            "items_final_by_kind": dict(Counter(i["kind"] for i in final)),
        }
        logger.info("%s: %d of %d items kept -> items_%s_final.jsonl", split, len(final), len(items), split)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
