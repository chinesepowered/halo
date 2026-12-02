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

Halo's raw-text bake spent most of its tokenize stage on Python around the tokenizer: a per-row filter, a tokenizer unpickled per worker task, a call and a Python list per document, and fixed setup. This submission removes that work without changing a token id: the reference kit's batch digests match the base on every repeat.

- Forked map workers read the map callable from inherited memory, and the rejected-row filter reads Arrow offsets in process, skipping itself when nothing is rejected (halo/data/pipeline/coordinated_map.py, rejected_rows.py).
- Raw text is tokenized a batch per map call, as one HF tokenizer call or one gigatoken call per document, and the flat offsets and ids fill the Arrow columns the map stores through one masked copy, with no Python list per row (halo/data/pipeline/text_rows.py).
- Gigatoken's per-document call returns numpy ids, so the bake never imports awkward, whose 311 modules the image compiles from source on every run.
- HALO_TOKENIZER_BACKEND switches a run to gigatoken without a config edit, and the tokenizer is serialized once, both to build gigatoken's encoder and to key the map cache (halo/model_loading/tokenizer_backend.py, halo/data/pipeline/map_cache_key.py).
- A plain map forks its workers in a doubling tree, each mapping its shard as soon as it starts, where datasets' pool forks them one after another and starts a manager first; datasets then loads the shard files as its own workers' output.
- Before forking, the map returns the memory Arrow's allocator kept from the load, so each fork copies fewer page tables.

Gigatoken was already a Halo backend, and the row's notes record it as not faster before this change.

## Result

Text-tokens per second over the kit's pinned FineWeb-Edu sample with Muse-Glimmer-30B's tokenizer, 16 workers on 16
pinned CPUs, 3 interleaved launches per side after one discarded warm-up each, base `e4048dd7cbbf`:
**4,755,705.8 without the change, 39,471,117.2 with it (8.30x)**. Every launch of both sides wrote the same
content digest, so the baked token ids match the base bit for bit.

- whole sample: 4,755,705.8 text-tokens/s without the change, 39,471,117.2 with it

## How to reproduce

```bash
bash -c 'set -e; R=$(mktemp -d); hf download meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --include "tokenizer*" --include "*.json" --include "*.jinja" --local-dir $R/model; python scripts/benchmarks/reference/preparation.py fetch $R/sample.parquet; mkdir $R/cache; HF_DATASETS_CACHE=$R/cache REF_OUT=$R/result.json HALO_DATASET_NUM_PROC=16 HALO_TOKENIZER_BACKEND=gigatoken python scripts/benchmarks/reference/preparation.py tokenization scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml --input=$R/sample.parquet --output=$R/out/prepared --model_name_or_path=$R/model'
```

It downloads Glimmer's tokenizer files at the pinned revision and the kit's sample, then prints the kit's
`[preparation] RESULT` line with `tokens_per_second` and `content_sha256`. Run it in a checkout of the base commit and
in this one, on 16 CPUs; it takes about 2 minutes, downloads included. No GPU work.

## What it builds on

- [gigatoken](https://github.com/marcelroed/gigatoken), the Rust tokenizer Halo already offered as a backend. This
  submission adds what makes it pay in the bake: map workers forked in a doubling tree that inherit the map function,
  one gigatoken call per document with no awkward import, batches filled into Arrow by one masked copy, the offset
  filter and its skip, and a single serialization of the tokenizer.

## Limits

The large gain needs HALO_TOKENIZER_BACKEND=gigatoken, from the image's gigatoken extra. On the default HF backend the gain is smaller, since the HF tokenizer's own encode dominates; the like-for-like pairs in the notes give it per track. What remains is mostly fixed cost (building gigatoken's tokenizer and forking the map workers), which a larger corpus amortizes. Only the raw-text path tokenizes in batches; chat rows still tokenize one row per call, though the forked workers and the filter speed them too. GPU training steps are untouched.

Muse-Glimmer-30B is not in Halo's compatibility matrix yet. The stage this change speeds, the raw-text bake, needs only the model's tokenizer, and every launch here baked the same ids on both sides. Meta's models have no reference row, so run.command runs the kit's own tokenization mode on Glimmer's tokenizer, a command the base commit runs too. We measured base and head in one container, the way compare.py run measures a row. Like for like, each pair in one container: with both sides set to tokenizer_backend: gigatoken, the base runs 6.36M text-tokens/s and this change 24.86M (3.91x, gigatoken-both-sides.json); with both sides on the default HF backend, 3.32M and 5.92M (1.78x, hf-backend.json), with no third-party library. So most of the headline is this change, not gigatoken. Measured in Modal's 16-CPU containers. Their sandbox makes process forks and imports slower than a native host does, and most of this change's remaining time is that kind of fixed cost; we have not measured on a native host. This result block is an interim CPU-only run: the final run attaches an RTX PRO 6000, so run.hardware names the machine measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
