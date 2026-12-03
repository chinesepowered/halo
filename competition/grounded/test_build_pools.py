"""The SFT and offline-GRPO pools: python -m pytest competition/grounded/test_build_pools.py"""

import json
import sys

import build_pools
import pytest


def _item(split: str, n: int, answerable: bool, question: str | None = None) -> dict:
    return {
        "id": f"{split}-{n}",
        "split": split,
        "kind": "single" if answerable else "unanswerable",
        "answerable": answerable,
        "question": question or f"What does {split} item {n} say?",
    }


def _write(path, rows) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def _run(monkeypatch, tmp_path, files: list[str], rl_count: int) -> tuple[list[dict], list[dict], dict]:
    sft, rl = tmp_path / "sft.jsonl", tmp_path / "rl.jsonl"
    argv = [
        "build_pools.py",
        "--items",
        *files,
        "--rl-count",
        str(rl_count),
        "--sft-out",
        str(sft),
        "--rl-out",
        str(rl),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    build_pools.main()

    def read(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    return read(sft), read(rl), json.loads((tmp_path / "rl.jsonl.report.json").read_text(encoding="utf-8"))


def test_a_question_asked_twice_reaches_one_pool_once(monkeypatch, tmp_path):
    standard = [_item("train", n, answerable=n % 5 != 0) for n in range(40)]
    hard = [_item("hard_train", n, answerable=n % 5 != 0) for n in range(20)]
    # The same question with other case, spacing and punctuation, in the other split.
    hard.append(_item("hard_train", 99, True, question="  what DOES train item 3 say ? "))
    files = [_write(tmp_path / "standard.jsonl", standard), _write(tmp_path / "hard.jsonl", hard)]

    sft, rl, report = _run(monkeypatch, tmp_path, files, rl_count=15)

    assert report["repeated_questions_dropped"] == 1
    assert "hard_train-99" not in {item["id"] for item in sft + rl}
    assert len(sft) + len(rl) == 60 and len(rl) == 15
    assert not {item["id"] for item in sft} & {item["id"] for item in rl}
    # 40 standard and 20 hard items: 15 x 2/3 is 10 standard RL items, a fifth of them unanswerable as in the split.
    assert sum(item["split"] == "train" for item in rl) == 10
    assert sum(not item["answerable"] for item in rl if item["split"] == "train") == 2
    assert [item["id"] for item in sft] == [item["id"] for item in standard + hard[:20] if item not in rl]


def test_the_split_is_the_same_for_a_seed():
    items = [_item("train", n, answerable=n % 3 != 0) for n in range(30)]
    first = build_pools.split_pools(items, 10, seed=7)
    assert build_pools.split_pools(items, 10, seed=7) == first
    assert build_pools.split_pools(items, 10, seed=8)[1] != first[1]


def test_more_rl_items_than_the_pool_holds_is_refused():
    with pytest.raises(ValueError, match="asked for 5 RL items from 4"):
        build_pools.split_pools([_item("train", n, True) for n in range(4)], 5, seed=0)


def test_an_eval_item_is_refused(monkeypatch, tmp_path):
    files = [_write(tmp_path / "eval.jsonl", [_item("eval", 0, True)])]
    with pytest.raises(SystemExit, match="train items only"):
        _run(monkeypatch, tmp_path, files, rl_count=1)


def test_a_repeated_id_is_refused(monkeypatch, tmp_path):
    files = [
        _write(tmp_path / "a.jsonl", [_item("train", 0, True)]),
        _write(tmp_path / "b.jsonl", [_item("train", 0, True)]),
    ]
    with pytest.raises(SystemExit, match="1 item ids repeat"):
        _run(monkeypatch, tmp_path, files, rl_count=1)
