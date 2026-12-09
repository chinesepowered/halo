"""How the eval reads its item files: local JSONL files or hf:// paths, refused when one holds no items or two items
share an id."""

import json

from huggingface_hub import HfFileSystem
from jsonl import read_jsonl


def load_items(sources: list[str], limit: int | None) -> list[dict]:
    """The eval items of every source in order, each a local JSONL file or an ``hf://`` path, the first ``limit`` of
    them when set. Raises on a source with no items or an id two items share."""
    items = []
    for source in sources:
        if source.startswith("hf://"):
            with HfFileSystem().open(source, "r", encoding="utf-8") as handle:
                loaded = [json.loads(line) for line in handle if line.strip()]
        else:
            loaded = read_jsonl(source)
        if not loaded:
            raise ValueError(f"{source} holds no items")
        items.extend(loaded)
    ids = [str(item["id"]) for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"item ids repeat across {sources}, e.g. {next(i for i in ids if ids.count(i) > 1)}")
    return items[:limit] if limit else items
