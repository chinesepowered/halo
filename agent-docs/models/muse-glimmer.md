# Muse Glimmer (dense `muse_glimmer` composite)

`meta-models/Muse-Glimmer-30B` is a dense vision-language model: a `muse_glimmer` composite holding a vision tower, an adapter with a projection, and a `muse_glimmer_text` tower. The release holds 29.78B parameters: 26.51B in the language model, 1.34B in the untied head and 1.92B in the vision tower, adapter and projection. Only one-GPU LoRA SFT has run on it ([Status](#status)).

The text tower has 52 layers at width 6,656 with 32 query heads over 2 KV heads (`head_dim` 128) and a 202,048-token vocabulary. 39 layers attend a 2,048-token sliding window with RoPE, and every fourth layer, counted back from the last, attends the full row with no position embedding. Each attention normalizes Q and K and multiplies its output by a sigmoid gate (`self_attn.gate_proj`).

Per-axis support: the Muse Glimmer row of the [compatibility matrix](README.md#compatibility-matrix).

## Loading

The release loads whole as `MuseGlimmerForConditionalGeneration` through `AutoModelForImageTextToText` and trains on the generic dense path. `text_only_model: true` is refused, as transformers maps no `*ForCausalLM` class for the family, so every run loads the vision tower too. The forward calls the tower only on a batch carrying `pixel_values`.

Halo has no Ulysses wrapper for `MuseGlimmerTextAttention` and no `PPFamilySpec` for `MuseGlimmerTextModel`, so CP and PP are refused. The text config declares a `base_model_tp_plan`, and `tensor_parallel_size` must divide the 2 KV heads, so TP stops at 2.

`tests/cpu/models/test_muse_glimmer.py` runs the loader on a tiny checkpoint for each of the four refusals: text-only, CP, PP and `tensor_parallel_size: 4`.

## Head transform

The forward multiplies its logits by `output_multiplier` (0.196 on the release), then caps them with `final_logit_softcapping` (20). `MuseGlimmerHeadTransform` (`halo/models/head_transform.py`) declares both, so `use_chunked_grpo_logprobs` and `use_chunked_distillation_loss` accept the family. `tests/cpu/models/test_head_transform.py` compares the chunked sweep's log-probs and gradients with a tiny model's forward.

## Liger

Upstream Liger's `muse_glimmer` applier patches RoPE, both RMSNorm classes and the SwiGLU MLP, and Halo's scoped patch serves the cross-entropy. `fused_linear_cross_entropy: true` swaps in upstream's fused forward, which folds `output_multiplier` onto the hidden states and passes the softcap to the kernel, so a training step never materializes the `[batch, seq, 202048]` logits plane. Halo patches the output property that forward reads, which raised on a batch with no image ([Liger Kernels → Fused loss under a multimodal wrapper](../optimization/liger-kernels.md#fused-loss-under-a-multimodal-wrapper)). On a tiny model the fused forward returns the stock loss and logits bit for bit with the logits kept; the kernel path that skips them has not run ([Status](#status)). Under TP the fused loss is forced off with a warning, as on every family.

## Recipe settings

- The LoRA recipe targets the language model by regex: `.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))`, 364 modules. A name list (`q_proj`, …, `down_proj`) matches 202 more: the vision tower's attention and the language model's attention gates. The family's test file counts both on the default config, which has the release's shapes.
- The recipe keeps `packing: false`. No isolation row covers the family, and a packed run only warns.
- The completion marker (`assistant_message_template`) is `<|start|>assistant to=user<|message|>`, which immediately precedes an answer addressed to the user; the span ends at `<|eot|>`. A reasoning turn renders as `assistant to=self` and a tool call as `assistant to=<tool>`, so the marker matches neither. The test file masks a two-turn conversation through the release's tokenizer and checks that each answer trains through its `<|eot|>`.
- The hub template adds its default system prompt to every conversation that has none, UltraChat's included, and that prompt states the day's date, so the same row renders differently on another day.

## Configs

| Config | Method | Base model |
|---|---|---|
| `examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml` | SFT (LoRA) | `meta-models/Muse-Glimmer-30B` |

## Status

On one H200 (the 1.3.0 Hopper image), the LoRA recipe's settings ran 30 steps over the first 2,000 UltraChat rows and saved the adapter. Attention resolved to FA3.

| Recipe | Attention | Loss, first → last | tok/s | Peak allocated | Reserved |
|---|---|---|---|---|---|
| SFT, LoRA, 30B | FA3 | 0.867 → 0.902 | 1,629 | 62.4 GiB | 62.5 GiB |

The 30 losses average 0.901, and every grad norm was finite. The adapter trains 95,846,400 parameters.

On CPU, a tiny model takes one LoRA step on the recipe's targets through `DistributedSFTTrainer`, saves the adapter and merges it with `merge_peft_adapter`; the merged model reloads and scores as the adapted one did. That test builds its model with `from_pretrained`: Halo's loader places the weights on a GPU, so only its refusals run on CPU.

Untested on a release: FSDP2 across GPUs, full fine-tuning, TP, Blackwell (FA4), packing, image rows, the fused loss's Triton path, the preference and GRPO trainers, merging or serving the adapter, and weight sync into either rollout engine, which nothing refuses.
