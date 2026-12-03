"""The eval report's tables on hand-written replies: python -m pytest competition/grounded/test_eval_report.py"""

import json

import eval_report
from prompts import ABSTENTION


def _item(item_id: str, kind: str, answerable: bool) -> dict:
    passages = [{"pid": "D1.P1", "text": "The budget is $412 million."}]
    return {
        "id": item_id,
        "kind": kind,
        "documents": [{"title": "t", "passages": passages}],
        "question": "q",
        "answerable": answerable,
        "gold_answer": "$412 million" if answerable else None,
        "gold_passages": ["D1.P1"] if answerable else [],
    }


def _reply(item_id: str, seed: int, text: str, prefix: str = "<think>\n\n</think>\n\n") -> dict:
    return {"id": item_id, "seed": seed, "generated": text, "turn_prefix": prefix, "reply_format": "think"}


def test_replies_are_split_again_and_summarized_per_kind(tmp_path):
    items = [_item("a", "single", True), _item("u", "unanswerable", False)]
    replies = [
        _reply("a", 0, "It is $412 million [D1.P1]."),
        _reply("u", 0, ABSTENTION),
        _reply("a", 1, "It is $412 million."),  # no citation: wrong
        _reply("u", 1, "still thinking", prefix="<think>\n"),  # never closed: no answer
    ]
    for seed in (0, 1):
        rows = [r for r in replies if r["seed"] == seed]
        (tmp_path / f"replies_seed{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    loaded = eval_report.load_replies(tmp_path)
    assert [r["answer"] for r in loaded if r["id"] == "u"] == [ABSTENTION, None]
    summary = eval_report.subset_summary(items, loaded)
    assert summary["per_seed"][0]["grounded_score"] == 100.0
    assert summary["per_seed"][1]["grounded_score"] == 0.0
    assert summary["kinds"]["single"]["correct"] == {"mean": 0.5, "std": summary["kinds"]["single"]["correct"]["std"]}
    assert summary["kinds"]["unanswerable"]["items"] == 1
    lines = eval_report.format_subset("all", summary)
    assert lines[0] == "== all (2 items)"
    assert any(line.startswith("grounded_score") and "50.0 ± 70.7" in line for line in lines)
