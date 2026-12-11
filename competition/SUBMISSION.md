# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): nemotron-3.5-lightning-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @chinesepowered
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

Halo's raw-text bake spent much of its tokenize stage on Python around the tokenizer. This submission removes that work without changing a token id.

- A plain map forks its workers in a doubling tree, not one by one from the parent; each reads the map callable from inherited memory, and datasets loads their shards as its own pool's output (`halo/data/pipeline/fork_tree.py`, `halo/data/pipeline/coordinated_map.py`).
- Raw text is tokenized a batch per map call, and the ids fill the map's Arrow columns through one masked copy instead of a Python list per row (`halo/data/pipeline/text_rows.py`). On the HF backend, transformers' own fast call becomes one `encode_batch_fast` per batch, with the same options and no character offsets, which the bake never reads. The rejected-row filter reads Arrow offsets in process and skips itself when nothing is rejected (`halo/data/pipeline/rejected_rows.py`).
- A raw-text map cuts worker shards at near-equal text bytes, in a directory datasets never reads, so datasets cannot complete a partial set at its own row cuts. Before the workers fork, the map returns the memory Arrow's allocator kept from the load, so each fork copies fewer page tables.
- A local parquet input such as the row's FineWeb-Edu sample converts to a memory-mapped Arrow cache, each batch decoded while the one before it is written (`halo/data/sources/parquet_file.py`). The tokenizer loads with Python's cyclic collector paused (`halo/model_loading/tokenizer_setup.py`), and the map cache key hashes the tokenizer's serialization as it comes instead of re-dumping it as sorted JSON (`halo/data/pipeline/map_cache_key.py`).
- Three changes touch only the gigatoken backend, which the row does not run (`halo/model_loading/tokenizer_backend.py`): numpy ids in place of awkward arrays, the encoder built while the input converts, and the caller's tokenizer left as loaded.

## Result

In the kit's result block, the change raises the row's rate from 4,966,270.1 to 10,484,606.8 text-tokens/s, 2.1112 times the base. Both sides ran 3 interleaved repeats after a discarded warm-up each, on 16 pinned CPUs with the row's `tokenizer_backend: hf`. Every repeat passed the kit's checks, so the token ids match the base bit for bit.

The same code speeds up this model's data-processing row, `nemotron-3.5-lightning-data-processing-cpu16`, which runs the whole bake of the same FineWeb-Edu raw text, packing included. There the kit's result block gives a gain of 1.6661 at 3 interleaved repeats per side, every check passed, measured at `94e9a1fb`, whose `halo/` tree this branch shares (`competition/results/nemotron-3.5-lightning-data-processing-cpu16/`). Our own benchmark measures 5.62x with both sides on gigatoken (`gigatoken-both-sides.json`, at `0cad642929fb`). The change is entered unchanged in four optimization tracks (opt-gemma, opt-gpt-oss, opt-mistral and opt-nemotron); opt-hf and opt-meta carry it inside step-time entries.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

Run it on 16 CPUs, with no GPU, in a checkout of the base commit and of this one. It takes about 2 minutes with downloads. `compare.py run nemotron-3.5-lightning-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32` measures both sides together.

## What it builds on

Our own benchmark runs [gigatoken](https://github.com/marcelroed/gigatoken), the Rust tokenizer Halo already offered as a backend, on both sides. The row runs nothing outside HF's libraries on either side.

## Limits

On the row's HF backend, the tokenizer's own encode is most of what remains and caps the gain. Most of the rest is fixed cost that a larger corpus amortizes: decoding the parquet sample on one thread, loading the tokenizer and forking the map workers. Chat rows still tokenize one row per call. GPU training steps are untouched.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
