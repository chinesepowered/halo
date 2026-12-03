"""Bundles from split.py through make_items.py's command line, dry run: the request each bundle kind sends.

Run: python -m pytest competition/grounded/test_make_items.py
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonl import write_jsonl
from split import build_bundles, build_hard_bundles
from test_split import WordTokenizer

MAKE_ITEMS = Path(__file__).with_name("make_items.py")


def _docs(n: int) -> list[dict]:
    return [
        {
            "doc_id": f"doc{k}",
            "title": f"Title {k}",
            "url": f"https://e.com/{k}",
            "published": "2026-11-20",
            "category": "local",
            "passages": [" ".join(f"topic{k}word{i}" for i in range(30)) for _ in range(4)],
        }
        for k in range(n)
    ]


def _dry_run(data: Path, split: str) -> list[dict]:
    command = [sys.executable, str(MAKE_ITEMS), "--data-dir", str(data), "--split", split, "--service", "baseten"]
    command += ["--teacher", "t", "--key-file", str(data / "missing_key"), "--ledger", str(data / "ledger.jsonl")]
    text = subprocess.run([*command, "--dry-run"], capture_output=True, text=True, check=True).stdout
    decoder, requests, at = json.JSONDecoder(), [], 0
    while True:
        while at < len(text) and text[at].isspace():
            at += 1
        if at == len(text):
            break
        request, at = decoder.raw_decode(text, at)
        requests.append(request)
    assert not (data / "ledger.jsonl").exists()
    return requests


@pytest.mark.parametrize("hard", [True, False])
def test_split_bundles_run_through_the_dry_run(tmp_path, hard):
    docs = _docs(6)
    if hard:
        split = "hard_pilot"
        bundles = build_hard_bundles(docs[:2], docs, docs, split, WordTokenizer(), budget=3000, seed=0)
    else:
        split = "eval"
        bundles = build_bundles(docs, split, 2, WordTokenizer(), budget=400, seed=0, sizes=[0.0, 1.0, 0.0])
    write_jsonl(tmp_path / f"bundles_{split}.jsonl", bundles)
    requests = _dry_run(tmp_path, split)
    assert [r["bundle_id"] for r in requests] == [b["bundle_id"] for b in bundles[:2]]
    prompt = requests[0]["request"]["messages"][1]["content"]
    assert requests[0]["base_url"] == "https://inference.baseten.co/v1"
    if hard:
        focus_a, focus_b = bundles[0]["focus"]
        assert f"Documents {focus_a} and {focus_b} are the focus" in prompt and 'kind "near_miss"' in prompt
    else:
        assert 'kind "multi"' in prompt and "focus" not in prompt
