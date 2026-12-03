"""Mixing grounded SFT rows with replay rows, with a tokenizer built in memory: the replay share, a seeded draw and
shuffle, refused mixes, and a file `datasets` reads as one messages struct:
python -m pytest competition/grounded/test_mix_sft.py"""

import json
import sys

import datasets
import mix_sft
import pytest
from jsonl import read_jsonl, write_jsonl
from mix_sft import mix, replay_target
from model_profiles import QWEN3_5_4B
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast


def _tokenizer(*_) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")


def _grounded(n: int) -> list[dict]:
    return [
        {
            "messages": [
                {"role": "system", "content": "Cite the passages."},
                {"role": "user", "content": f"Question {i}?"},
                {"role": "assistant", "content": f"Answer {i} [D1.P1]."},
            ]
        }
        for i in range(n)
    ]


def _replay(n: int, reasoning: bool = False) -> list[dict]:
    return [
        {
            "messages": [
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": f"Prompt {i}?"},
                {"role": "assistant", "content": f"Reply {i}.", "reasoning_content": "Think." if reasoning else None},
            ]
        }
        for i in range(n)
    ]


@pytest.mark.parametrize(
    ("grounded", "share", "target"), [(3016, 0.3, 1293), (100, 0.0, 0), (100, 0.5, 100), (7, 0.3, 3)]
)
def test_replay_target(grounded, share, target):
    assert replay_target(grounded, share) == target


@pytest.mark.parametrize("share", [1.0, -0.1])
def test_a_share_outside_zero_to_one_is_refused(share):
    with pytest.raises(ValueError, match="outside"):
        replay_target(10, share)


def test_the_mix_keeps_every_grounded_row_and_draws_and_shuffles_by_seed():
    grounded, replay = _grounded(70), _replay(100)
    mixed = mix(grounded, replay, 0.3, seed=0)
    assert len(mixed) == 100 and sum(row in grounded for row in mixed) == 70
    assert mix(grounded, replay, 0.3, seed=0) == mixed
    assert mix(grounded, replay, 0.3, seed=1) != mixed
    # Shuffled together: the replay rows are spread through the file, not appended.
    positions = [i for i, row in enumerate(mixed) if row["messages"][1]["content"].startswith("Prompt")]
    assert positions[0] < 30 and positions[-1] > 70


def test_too_few_replay_rows_all_go_in():
    mixed = mix(_grounded(70), _replay(10), 0.3, seed=0)
    assert len(mixed) == 80


def _tool_rows(n: int) -> list[dict]:
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]
    call = {"type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}
    return [
        {
            "messages": [
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": f"Call f {i}."},
                {"role": "assistant", "content": "", "tool_calls": [call]},
            ],
            "tools": json.dumps(tools),
        }
        for i in range(n)
    ]


def test_tool_rows_mix_in_with_their_tools_column(tmp_path, monkeypatch):
    write_jsonl(tmp_path / "grounded.jsonl", _grounded(7))
    write_jsonl(tmp_path / "replay.jsonl", [*_replay(2), *_tool_rows(1)])
    monkeypatch.setattr(mix_sft, "load_tokenizer", _tokenizer)
    argv = ["mix_sft.py", "--model", QWEN3_5_4B.hub_id, "--grounded", str(tmp_path / "grounded.jsonl")]
    argv += ["--replay", str(tmp_path / "replay.jsonl"), "--out", str(tmp_path / "mixed.jsonl")]
    monkeypatch.setattr(sys, "argv", argv)
    mix_sft.main()
    rows = read_jsonl(tmp_path / "mixed.jsonl")
    report = json.loads((tmp_path / "mixed.jsonl.report.json").read_text(encoding="utf-8"))
    assert report["tool_rows"] == 1 and report["columns"] == ["messages", "tools"]
    assert sum(row["tools"] is None for row in rows) == 9
    loaded = datasets.load_dataset("json", data_files=str(tmp_path / "mixed.jsonl"), split="train")
    assert loaded.features["tools"] == datasets.Value("string")
    assert loaded.features["messages"].feature["tool_calls"].feature["function"]["arguments"] == datasets.Value(
        "string"
    )


def test_rows_of_different_profiles_are_refused():
    with pytest.raises(ValueError, match="different columns"):
        mix(_grounded(5), [{**row, "reasoning_effort": "low"} for row in _replay(5)], 0.3, seed=0)
    leveled = [{**row, "reasoning_effort": "low"} for row in _grounded(5)]
    with pytest.raises(ValueError, match="different levels"):
        mix(leveled, [{**row, "reasoning_effort": "high"} for row in _replay(5)], 0.3, seed=0)


def test_the_command_writes_a_mix_datasets_reads_as_one_struct(tmp_path, monkeypatch, caplog):
    write_jsonl(tmp_path / "grounded.jsonl", _grounded(14))
    write_jsonl(tmp_path / "replay.jsonl", _replay(3, reasoning=True))
    monkeypatch.setattr(mix_sft, "load_tokenizer", _tokenizer)
    argv = ["mix_sft.py", "--model", QWEN3_5_4B.hub_id, "--grounded", str(tmp_path / "grounded.jsonl")]
    argv += ["--replay", str(tmp_path / "replay.jsonl"), "--out", str(tmp_path / "mixed.jsonl")]
    monkeypatch.setattr(sys, "argv", argv)
    mix_sft.main()
    rows = read_jsonl(tmp_path / "mixed.jsonl")
    report = json.loads((tmp_path / "mixed.jsonl.report.json").read_text(encoding="utf-8"))
    # Six wanted for 30% of a mix with 14 grounded rows; the three there are all go in, and the log says so.
    assert report | {"sha256": None} == {
        "grounded": 14,
        "replay_available": 3,
        "replay_wanted": 6,
        "replay_used": 3,
        "rows": 17,
        "replay_share": round(3 / 17, 4),
        "seed": 0,
        "tool_rows": 0,
        "columns": ["messages"],
        "message_keys": ["role", "content", "reasoning_content"],
        "sha256": None,
    }
    assert any("only 3 replay rows for 6 wanted" in record.getMessage() for record in caplog.records)
    assert {tuple(message) for row in rows for message in row["messages"]} == {
        ("role", "content", "reasoning_content")
    }
    loaded = datasets.load_dataset("json", data_files=str(tmp_path / "mixed.jsonl"), split="train")
    assert loaded.features["messages"].feature["reasoning_content"] == datasets.Value("string")
