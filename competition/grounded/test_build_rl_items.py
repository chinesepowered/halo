"""The offline-GRPO prompt pool: python -m pytest competition/grounded/test_build_rl_items.py"""

import json
import sys

import build_rl_items
import pytest
from prompts import build_messages


def _item(split: str, bundle: int, n: int, answerable: bool = True) -> dict:
    prefix = "train-r1" if split == "train" else "hard_train"
    passages = [{"pid": "D1.P1", "text": f"text {split} {bundle} {n}"}]
    return {
        "id": f"{split}-{bundle}-{n}",
        "split": split,
        "bundle_id": f"{prefix}-{bundle:04d}",
        "kind": "single" if answerable else "unanswerable",
        "answerable": answerable,
        "documents": [{"doc_id": "d", "title": "t", "passages": passages}],
        "question": f"What does {split} bundle {bundle} item {n} say?",
        "reference_reply": "It says text [D1.P1].",
    }


def _write(path, rows) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


@pytest.fixture
def files(tmp_path):
    standard = [_item("train", b, n, answerable=n == 0) for b in range(10) for n in range(2)]
    hard = [_item("hard_train", b, n) for b in range(5) for n in range(2)]
    trained = [item for item in standard if item["bundle_id"] < "train-r1-0005"]
    trained += [item for item in hard if item["bundle_id"] < "hard_train-0002"]
    sft = [{"messages": [*build_messages(item), {"role": "assistant", "content": "x"}]} for item in trained]
    return {
        "standard": _write(tmp_path / "standard.jsonl", standard),
        "hard": _write(tmp_path / "hard.jsonl", hard),
        "sft": _write(tmp_path / "sft.jsonl", sft),
        "trained": {item["question"] for item in trained},
        "out": tmp_path / "pool.jsonl",
    }


def _run(monkeypatch, files, count: int) -> list[dict]:
    argv = ["build_rl_items.py", "--items", files["standard"], files["hard"], "--sft", files["sft"]]
    argv += ["--min-bundle", "train=5", "hard_train=2", "--count", str(count), "--out", str(files["out"])]
    monkeypatch.setattr(sys, "argv", argv)
    build_rl_items.main()
    return [json.loads(line) for line in files["out"].read_text(encoding="utf-8").splitlines()]


def test_the_pool_holds_no_sft_question_and_keeps_the_sft_mix(monkeypatch, files):
    pool = _run(monkeypatch, files, count=12)
    assert len(pool) == 12 and not {item["question"] for item in pool} & files["trained"]
    assert all(build_rl_items.bundle_number(item) >= (5 if item["split"] == "train" else 2) for item in pool)
    # Ten standard and four hard items trained: 12 x 10/14 rounds to 9 standard, 3 hard.
    assert sum(item["split"] == "train" for item in pool) == 9


def test_a_short_pool_takes_every_eligible_item(monkeypatch, files):
    pool = _run(monkeypatch, files, count=30)
    assert len(pool) == 10 + 6


def test_a_split_that_runs_short_gives_its_place_to_the_others():
    assert build_rl_items.split_targets(
        1000, {"train": 0.55, "hard_train": 0.45}, {"train": 800, "hard_train": 300}
    ) == {
        "train": 700,
        "hard_train": 300,
    }
