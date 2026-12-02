# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): none, since Meta's models have no row: `run.command` runs the kit's own
  tokenization mode on Glimmer's tokenizer
- Best-use tracks: modal
- Team lead: @chinesepowered
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

Halo's raw-text bake spent most of its tokenize stage on Python around the tokenizer: a per-row filter, a tokenizer unpickled per worker task, a call and a Python list per document, and fixed setup. This submission removes that work without changing a token id.

- Forked map workers read the map callable from inherited memory; the rejected-row filter reads Arrow offsets in process and skips itself when nothing is rejected (`halo/data/pipeline/coordinated_map.py`, `rejected_rows.py`).
- Raw text is tokenized a batch per map call, one HF call or one gigatoken call per document, and the ids fill the map's Arrow columns through one masked copy, with no Python list per row (`halo/data/pipeline/text_rows.py`).
- Gigatoken's per-document call returns numpy ids, so the bake never imports awkward, whose 311 modules the image compiles from source on every run.
- HALO_TOKENIZER_BACKEND switches the backend without a config edit, and one serialization of the tokenizer builds gigatoken's encoder and keys the map cache (`halo/model_loading/tokenizer_backend.py`, `map_cache_key.py`).
- A plain map forks its workers in a doubling tree, not one by one from the parent, and datasets loads their shard files as its own pool's output (`halo/data/pipeline/fork_tree.py`).
- Before a multi-worker map forks, it returns the memory Arrow's allocator kept from the load, so each fork copies fewer page tables.
- A gigatoken run leaves the caller's tokenizer as loaded: the base's check left a four-token truncation on it, which a saved tokenizer.json kept (`tokenizer_backend.py`).
- Muse Glimmer joins Halo's compatibility matrix (`agent-docs/models/muse-glimmer.md`): its family page records a 30-step LoRA SFT on one H200, `MuseGlimmerHeadTransform` declares the logit multiplier and the softcap so the chunked GRPO and distillation losses run it (`halo/models/head_transform.py`), and a patch of the output property upstream's fused Liger loss reads lets that loss run on a batch with no image instead of raising (`halo/model_loading/liger/upstream_outputs.py`). A CPU test takes a LoRA step through Halo's trainer, then saves, merges and reloads the adapter (`tests/cpu/models/test_muse_glimmer.py`).

Gigatoken was already a Halo backend, and already faster than HF on the base; the like-for-like pairs in the notes separate its gain from this change's.

## Result

Text-tokens per second over the kit's pinned FineWeb-Edu sample with Muse-Glimmer-30B's tokenizer, 16 workers on 16
pinned CPUs, 3 interleaved launches per side after one discarded warm-up each, base `e4048dd7cbbf`.
The base runs the config's `tokenizer_backend: hf`; this commit runs with `HALO_TOKENIZER_BACKEND=gigatoken`, which the
base does not read: **4,755,705.9 without the change, 39,471,117.1 with it (8.29x)**. Every launch of both
sides wrote the same content digest, so the baked token ids match the base bit for bit.

Like for like, each pair in one container: with both sides set to tokenizer_backend: gigatoken, the base runs 6.36M text-tokens/s and this change 24.85M (3.90x, `gigatoken-both-sides.json`); with both sides on the default HF backend, 3.33M and 5.92M (1.78x, `hf-backend.json`), with no third-party library. Both pairs come from competition/harness/meta_row.py, which runs the kit's tokenization mode on both trees, interleaved, in one Modal container. Rates are rounded against this change: bases up, ours down. 

## How to reproduce

```bash
bash -c 'set -e; R=$(mktemp -d); hf download meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --include "tokenizer*" --include "*.json" --include "*.jinja" --local-dir $R/model; python scripts/benchmarks/reference/preparation.py fetch $R/sample.parquet; mkdir $R/cache; HF_DATASETS_CACHE=$R/cache REF_OUT=$R/result.json HALO_DATASET_NUM_PROC=16 HALO_TOKENIZER_BACKEND=gigatoken python scripts/benchmarks/reference/preparation.py tokenization scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml --input=$R/sample.parquet --output=$R/out/prepared --model_name_or_path=$R/model'
```

It downloads Glimmer's tokenizer files at the pinned revision and the kit's sample, then prints the kit's
`[preparation] RESULT` line with `tokens_per_second` and `content_sha256`. Run it in a checkout of the base commit and
in this one, on 16 CPUs; it takes about 2 minutes, downloads included. No GPU work.

## What it builds on

- [gigatoken](https://github.com/marcelroed/gigatoken), the Rust tokenizer Halo already offered as a backend. What this
  submission adds is the list under "What changed and why".

## Limits

The large gain needs HALO_TOKENIZER_BACKEND=gigatoken, from the image's gigatoken extra. On the default HF backend the gain is smaller, since the HF tokenizer's own encode dominates. What remains is mostly fixed cost (building gigatoken's tokenizer and forking the map workers), which a larger corpus amortizes. Only the raw-text path tokenizes in batches; chat rows still tokenize one row per call, though the forked workers and the filter speed them too. GPU training steps are untouched.

Every kit run here was measured in Modal's 16-CPU containers, whose sandbox makes process forks and imports slower than a native host does; most of this change's remaining time is that kind of fixed cost. This result block is an interim CPU-only run; the final runs measure the final commit again.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
