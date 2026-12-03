"""JSONL record files: read, write and append one JSON object per line."""

import json
from pathlib import Path


def read_jsonl(path: Path | str) -> list[dict]:
    """Return the records of a JSONL file, or [] when it does not exist."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path | str, records: list[dict]) -> None:
    """Write records to a JSONL file, replacing it."""
    with Path(path).open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_jsonl(path: Path | str, record: dict) -> None:
    """Append one record to a JSONL file, flushed before returning."""
    with Path(path).open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
