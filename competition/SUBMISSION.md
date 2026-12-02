# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @chinesepowered
- Branch of the public fork that holds the final code: work

## What changed and why

Halo's raw-text bake spent most of its tokenize stage on Python around the tokenizer: a per-row filter, a tokenizer unpickled per worker task, a call and a Python list per document, and fixed setup. This submission removes that work without changing a token id.

- Forked map workers read the map callable from inherited memory; the rejected-row filter reads Arrow offsets in process and skips itself when nothing is rejected (`halo/data/pipeline/coordinated_map.py`, `rejected_rows.py`).
- Raw text is tokenized a batch per map call, one HF call or one gigatoken call per document, and the ids fill the map's Arrow columns through one masked copy, with no Python list per row (`halo/data/pipeline/text_rows.py`).
- Gigatoken's per-document call returns numpy ids, so the bake never imports awkward, whose 311 modules the image compiles from source on every run.
- HALO_TOKENIZER_BACKEND switches the backend without a config edit, and one serialization of the tokenizer builds gigatoken's encoder and keys the map cache (`halo/model_loading/tokenizer_backend.py`, `map_cache_key.py`).
- A plain map forks its workers in a doubling tree, not one by one from the parent, and datasets loads their shard files as its own pool's output (`halo/data/pipeline/fork_tree.py`).
- Before a multi-worker map forks, it returns the memory Arrow's allocator kept from the load, so each fork copies fewer page tables.
- The stage's sample load converts one local parquet file to its memory-mapped Arrow cache, each batch decoded while the one before it is written, and publishes it through the dataset cache protocol (`halo/data/sources/parquet_file.py`).
- The stage's tokenizer load runs with Python's cyclic collector paused, which the objects allocated for each merge and vocabulary entry would otherwise wake, and counts the vocabulary for a DEBUG log only (`prepare_dataset_tool.py`, `tokenizer_setup.py`).
- While a parquet input converts in a forked child, the bake builds and verifies gigatoken's encoder in its own process. Both hold the GIL, so a second thread could not overlap them (`halo/data/sources/parquet_file.py`, `tokenizer_backend.py`).
- A gigatoken run leaves the caller's tokenizer as loaded: the base's check left a four-token truncation on it, which a saved tokenizer.json kept (`tokenizer_backend.py`).

## Result

Measured in text-tokens/s over the row's pinned FineWeb-Edu sample on 16 pinned CPUs, 3 interleaved repeats per side
after a discarded warm-up each, base `db5cca3f2f52`. The base runs the row's `tokenizer_backend: hf`; this
commit runs with `HALO_TOKENIZER_BACKEND=gigatoken`, which the base does not read: **2,678,333.6 without the
change, 24,218,731.3 with it (9.04x)**. Every repeat passed the kit's checks, so the token ids match
the base bit for bit. Like for like, each pair in one Modal container: 5.02x with both sides on gigatoken (`gigatoken-both-sides.json`) and 1.95x with both on the default HF backend (`hf-backend.json`), measured on an earlier commit and base; the manifest's notes give the rates. Every part of the change sits in Halo's layer over HF libraries: the `datasets` map every bake runs (its inherited workers, fork tree and Arrow columns), the `transformers` tokenizer call and the map's cache key; the HF-backend pair measures it with no third-party library.

## How to reproduce

```bash
HALO_TOKENIZER_BACKEND=gigatoken python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

Run it in a checkout of the base commit and of this one, on 16 CPUs: about 2 minutes, downloads
included, no GPU work. With the variable set, `compare.py run qwen3-4b-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32` measures both sides
together; we ran it on Modal through `competition/harness/cpu_row.py`.

## What it builds on

- [gigatoken](https://github.com/marcelroed/gigatoken), the Rust tokenizer Halo already offered as a backend. What this
  submission adds is the list under "What changed and why".

## Limits

The large gain needs HALO_TOKENIZER_BACKEND=gigatoken, from the image's gigatoken extra. On the default HF backend the gain is smaller, since the HF tokenizer's own encode dominates. What remains is mostly fixed cost (decoding the parquet sample on one thread, loading the tokenizer and building gigatoken's encoder from it, and forking the map workers), which a larger corpus amortizes. Only the raw-text path tokenizes in batches; chat rows still tokenize one row per call, though the forked workers and the filter speed them too. GPU training steps are untouched. The manifest's notes say where and how we measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
