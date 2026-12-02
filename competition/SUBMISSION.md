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

Halo's raw-text bake spent most of its tokenize stage on Python around the tokenizer: a per-row filter, a tokenizer unpickled per worker task, a call and a Python list per document, and fixed setup. This submission removes that work without changing a token id: the reference kit's batch digests match the base on every repeat. Forked map workers read the map callable from inherited memory, and the rejected-row filter reads Arrow offsets in process, skipping itself when nothing is rejected (halo/data/pipeline/coordinated_map.py, rejected_rows.py). Raw text is tokenized a batch per tokenizer call, and with the gigatoken backend its flat offsets and ids become the Arrow columns the map stores, with no Python list per row (halo/data/pipeline/text_rows.py). HALO_TOKENIZER_BACKEND switches a run to gigatoken without a config edit, and gigatoken's setup and the map cache key shed fixed cost (halo/model_loading/tokenizer_backend.py, halo/data/pipeline/map_cache_key.py). Gigatoken was already a Halo backend, and the row's notes record it as not faster before this change.

## Result

text-tokens/s over the reference row's whole pinned FineWeb-Edu sample on 16 pinned CPUs, 3 interleaved
repeats per side after one discarded warm-up launch each, base `e4048dd7cbbf`: **5,038,616.5 without the
change, 27,843,676.6 with it (5.53x)**. Every repeat passed the kit's `inputs` and `batch_digests`
checks, so the baked token ids match the base bit for bit.

- whole sample: 5,038,616.5 text-tokens/s without the change, 27,843,676.6 with it

## How to reproduce

```bash
HALO_TOKENIZER_BACKEND=gigatoken python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

No GPU work: the row runs on 16 CPUs and the manifest's `run.gpus` is 1, as the kit asks of a tokenization row. It takes
about 2 minutes from an empty scratch root, the sample and tokenizer downloads included. Run it in a
checkout of the base commit and in this one; `python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-tokenization-cpu16
--base e4048dd7cbbfbc71dacf58281fa0f9063675af9f` measures both sides together.

## What it builds on

- [gigatoken](https://github.com/marcelroed/gigatoken), the Rust tokenizer Halo already offered as a backend. This
  submission adds what makes it pay in the bake: forked workers that inherit the map function, batched calls assembled
  into Arrow, the offset filter and its skip, and the trimmed setup.

## Limits

The large gain needs HALO_TOKENIZER_BACKEND=gigatoken, from the image's gigatoken extra. On the default HF backend the same change gives 1.62x on Qwen3's tokenization row, where the HF tokenizer's own encode dominates. What remains is mostly fixed cost (building gigatoken's tokenizer, forking the map workers, importing awkward), which a larger corpus amortizes. Only the raw-text path tokenizes in batches; chat rows still tokenize one row per call, though the forked workers and the filter speed them too. GPU training steps are untouched.

Like for like, each pair in one container: with both sides set to tokenizer_backend: gigatoken, the base runs 10.41M text-tokens/s and this change 33.82M (3.25x, gigatoken-both-sides.json); with both sides on the default HF backend, 4.16M and 6.25M (1.50x, hf-backend.json), with no third-party library. So most of the headline is this change, not gigatoken. Measured in Modal's 16-CPU containers, whose sandbox makes process forks and imports slower than a native host does; the base is Python-bound, so a native host should show a larger gain. This result block is an interim CPU-only run: the final run attaches an RTX PRO 6000, so run.hardware names the machine measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
