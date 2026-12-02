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

Halo's raw-text bake spent most of its tokenize stage on Python around the tokenizer: a per-row filter, a tokenizer unpickled per worker task, a call and a Python list per document, and fixed setup. This submission removes that work without changing a token id.

- Forked map workers read the map callable from inherited memory, and the rejected-row filter reads Arrow offsets in process, skipping itself when nothing is rejected (`halo/data/pipeline/coordinated_map.py`, `rejected_rows.py`).
- Raw text is tokenized a batch per map call, as one HF tokenizer call or one gigatoken call per document, and the flat offsets and ids fill the Arrow columns the map stores through one masked copy, with no Python list per row (`halo/data/pipeline/text_rows.py`).
- Gigatoken's per-document call returns numpy ids, so the bake never imports awkward, whose 311 modules the image compiles from source on every run.
- HALO_TOKENIZER_BACKEND switches a run to gigatoken without a config edit, and the tokenizer is serialized once, both to build gigatoken's encoder and to key the map cache (`halo/model_loading/tokenizer_backend.py`, `halo/data/pipeline/map_cache_key.py`).
- A plain map forks its workers in a doubling tree, each mapping its shard once it has forked its own children, where datasets' pool forks them one after another and starts a manager first; datasets then loads the shard files as its own workers' output (`halo/data/pipeline/fork_tree.py`).
- Before a multi-worker map forks, it returns the memory Arrow's allocator kept from the load, so each fork copies fewer page tables.
- A gigatoken run leaves the caller's tokenizer as it was loaded. The base's check left its four-token truncation on it, so a tokenizer.json saved from it stopped every encode at four tokens when loaded with the tokenizers library (`halo/model_loading/tokenizer_backend.py`).

Gigatoken was already a Halo backend, and already faster than HF on the base; the like-for-like pairs in the notes separate its gain from this change's.

## Result

text-tokens/s over the reference row's whole pinned FineWeb-Edu sample on 16 pinned CPUs, 3 interleaved
repeats per side after one discarded warm-up launch each, base `e4048dd7cbbf`. The base runs the row's config as written,
`tokenizer_backend: hf`; this commit runs with `HALO_TOKENIZER_BACKEND=gigatoken`, which the base does not read:
**3,737,771.5 without the change, 50,202,398.4 with it (13.43x)**. Every repeat
passed the kit's `inputs` and `batch_digests` checks, so the baked token ids match the base bit for bit.

Like for like, each pair in one container: with both sides set to tokenizer_backend: gigatoken, the base runs 10.41M text-tokens/s and this change 33.82M (3.25x, `gigatoken-both-sides.json`; its tokenizer hashes differ by side because the base's gigatoken check leaves a four-token truncation on the tokenizer the kit hashes after the run, which this change puts back); with both sides on the default HF backend, 4.16M and 6.24M (1.50x, `hf-backend.json`), with no third-party library. 

## How to reproduce

```bash
HALO_TOKENIZER_BACKEND=gigatoken python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

Run it in a checkout of the base commit and in this one, on 16 CPUs: about 2 minutes from an empty
scratch root, downloads included, with no GPU work. `HALO_TOKENIZER_BACKEND=gigatoken python
scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-tokenization-cpu16 --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f` measures both sides
together.

## What it builds on

- [gigatoken](https://github.com/marcelroed/gigatoken), the Rust tokenizer Halo already offered as a backend. What this
  submission adds is the list under "What changed and why".

## Limits

The large gain needs HALO_TOKENIZER_BACKEND=gigatoken, from the image's gigatoken extra. On the default HF backend the gain is smaller, since the HF tokenizer's own encode dominates. What remains is mostly fixed cost (building gigatoken's tokenizer and forking the map workers), which a larger corpus amortizes. Only the raw-text path tokenizes in batches; chat rows still tokenize one row per call, though the forked workers and the filter speed them too. GPU training steps are untouched.

Every kit run here was measured in Modal's 16-CPU containers, whose sandbox makes process forks and imports slower than a native host does; most of this change's remaining time is that kind of fixed cost. This result block is an interim CPU-only run; the final runs measure the final commit again.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
