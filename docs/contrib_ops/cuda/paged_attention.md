# PagedAttention — CUDA Design Document

Status: **Draft / proposal**
Scope: `com.microsoft::PagedAttention`, CUDA Execution Provider
Related: [gqa.md](gqa.md) (`com.microsoft::GroupQueryAttention`)

### Experimental runtime formats with Inkling relative attention

The CUDA runtime-format path accepts `k=bf16|v=fp16`, `int8_g64`, `fp8_token_head`, `int8` (per-(token, head)
scales), `nvfp4_g16`, and `k8v4` for Inkling's BF16 `H=24, Hkv=8, D=128` relative-attention geometry.
It reuses the native relative prologue for Q/K clipping, relative-query clipping,
V RMS normalization, and position-dependent log scaling. Packed K/V input is supported.
Relative logits and per-token sinks are applied before softmax normalization; the output
gate is applied **after** inverse V rotation. DFlash2 keeps its own native cache format.

K8V4, NVFP4 group16, INT8 group64, FP8 token-head, and INT8 token-head use tiled BF16 tensor-core
prefill and speculative verification, plus grouped split-KV decode, on SM80+ for cache block sizes
divisible by 32. Packed FP4 keys/values with FP8 group16 scales, FP8 values with FP16 row scales,
or INT8 values with FP16 group64/FP32 row scales are decoded into registers/shared
tiles, not a full-size dequantized cache.
The existing dynamic scales and rotations are preserved. Other geometries and formats
retain reference split-KV attention. These runtime presets remain experimental pending
broader quality and performance qualification.
Tensor-core tiles round dequantized values to BF16, so generated tokens need not match
the FP32 reference attention bit-for-bit. Optimized-versus-reference tests require
relative L2 below 1% for full and sliding attention, including unaligned appends.
At 16K or more effective KV tokens, BF16, K8V4, and NVFP4 target four split-KV
CTA waves instead of three, subject to the existing length and 64-split limits.
Sliding windows use their effective window length, not the full context.
Native FP16 and calibrated per-channel INT8 continue to use their existing tuned kernels.
For these dynamic-scale formats, when no `slot_mapping` input is used, one fused prologue kernel does Q/K
clipping, V normalization, optional Hadamard rotation, and K/V encoding plus cache append. One fused
epilogue kernel does error poisoning, padding masking, inverse V rotation, and output gating. Together
they replace about eight small launches per layer. The fused path is bit-exact with the unfused one.
Relative attention on the runtime-format path does not support rotary, non-causal
attention, external Q/K normalization, or softcap.
Speculative tree verification (`tree_parent_ids`, input 23) with real tree rows is `NOT_IMPLEMENTED`
on any runtime-format path; an all-linear (`-2`) `tree_parent_ids` input is treated as
absent, as on the standard path (outside CUDA graph capture, where it cannot be inspected).
Unlike the standard path, the runtime-format paths still require `rel_query` for `output_gate` (input 19), and
`output_gate_packed = 1` is `NOT_IMPLEMENTED` on them.
`attention_metadata[2] == -2` (append only) appends the new tokens and returns zeros on these paths too.
To give an exported model another KV cache format, write a graph-only variant:
`python -m onnxruntime.tools.kv_cache_format_variant --input model.onnx --output model_k8v4.onnx --kv-format k8v4`.
The tool writes the format attributes, cache types, and side planes, and refuses formats the kernels do not implement
or node inputs they cannot run with. It keeps references to the source model's external data files, so the variant is
written to the source model's directory.
`test_paged_attention_rel_fp16kv.py` covers the six presets against native BF16 for both
full and sliding-window attention across prefill, verification, and decode, including
multiple cache blocks and distances beyond the 1024-token relative-bias table.

On an RTX 4090, the NVFP4 tiled path reduced the 8192-token full-attention main GPU
kernel from 695453 to 4057 us for prefill, 1626 to 47 us for eight-token verification,
and 231 to 27 us for single-token decode. At 90112 tokens, K8V4 verification/decode
fell from 367/311 to 298/254 us; calibrated INT8 was 277/321 us.
BF16 verification improved only slightly (459 to 446 us); its larger KV bandwidth
and whole-model memory residency remain important. These are isolated attention
kernel measurements, not end-to-end generation speedups.

#### RTX 4090 optimization measurements

On 2026-12-01, three repetitions of `512 -> 2048 -> 8192 -> 2048` prompts
(actual lengths `512, 2045, 8192, 2045`), with greedy DFlash2 width 7 and 128 generated
tokens per request, gave these **median 8192-token end-to-end** results:

| Target format | Prefill, prompt tokens / TTFT (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| Calibrated per-channel INT8 | 8161.86 | 183.88 |
| K8V4 | 2378.46 | 155.72 |
| INT8 group64 | 2378.46 | 147.05 |

This was a shared, memory-constrained desktop, not a controlled performance qualification.
The unchanged INT8 baseline itself varied substantially between reference and optimized
runtime sweeps. Every repeated prompt produced identical output within its format/runtime,
including recovery after 8K; outputs across reference/optimized kernels were not generally
identical. The earlier reference-kernel MMLU scores were **not** remeasured.

An additional single-operator benchmark excludes model loading and MoE. At 8192 full-attention
tokens, median **prefill / verify-8 / decode-1 latency**, including preprocessing, append,
and ORT dispatch/synchronization, was **4.700 / 0.109 / 0.096 ms** for per-channel INT8,
**5.014 / 0.131 / 0.124 ms** for K8V4, and **5.018 / 0.117 / 0.109 ms** for INT8 group64.
It used synthetic BF16 inputs, fixed positive per-channel INT8 scales, three warmups,
and 20 timed calls per phase. These are operator latencies, not isolated kernel times
or accuracy measurements.

The full-model prefill gap in the table above was mostly an environment artifact. nsys and
idle-GPU reruns showed that on this desktop, the Inkling packages run with only about 0.1 GiB
of VRAM free. A WDDM demotion can then switch a process into a persistent slow mode, with prefill
around 1,500–4,700 tok/s, regardless of format. On 2026-12-02, with the fused prologue and epilogue
and a stable GPU, an interleaved run was done (INT8, K8V4, G64, G64, K8V4, INT8; 12 requests each;
first sweep excluded). Medians of the warm requests were:

| Position (actual tokens) | INT8 prefill / step ms | K8V4 prefill / step ms | INT8 group64 prefill / step ms |
| --- | ---: | ---: | ---: |
| 512 | 4484 / 16.96 | 4453 / 17.40 | 4452 / 17.14 |
| 2045 | 8360 / 17.63 | 8288 / 17.78 | 8311 / 17.57 |
| 8192 | 8245 / 17.84 | 8154 / 17.94 | 8156 / 18.18 |
| 2045, after 8192 | 8358 / 17.59 | 8287 / 17.78 | 8305 / 17.65 |

`step ms` is the DFlash2 decode-step latency. Decode tok/s also depends on draft acceptance,
which differs between formats. Both runtime formats are within about 0–2.6% of calibrated INT8.

### Experimental SealKV CPTC runtime formats (`k4v4_cptc`, `k4v2_cptc`, `k2v2_cptc`)

`PagedAttention` on CUDA supports the three SealKV CPTC presets (`k4v4_cptc`, `k4v2_cptc`, `k2v2_cptc`) for
`FP16` and `BF16` activations, `head_size in {32, 64, 128, 256}`, `block_size >= 16` (`block_size % 16 == 0`),
and `block_table + past_seqlens` addressing (`slot_mapping`, `kv_cache_layout=LATENT`, and `tree_parent_ids`
are rejected).

A CUDA plugin EP built without SealKV CPTC support rejects these formats when it creates the session. The recent-token
window is part of the pair spec (`k=<spec>|v=<spec>|window=<sink>,<ring>,<read>,<k|v|kv>,<copy_spec>`); the CPTC presets
carry the default `128,256,224,kv,bf16` window.

- **Paged 16-token BMS side plane:** Each 16-token sub-block within a physical page `[num_blocks, block_size,
  kv_num_heads, side_extent]` (`side_extent = 4, 8, 8, 12` for `D = 32, 64, 128, 256`) stores per-slot FP16
  residual scales (`a_t`) at bytes `[0..1]`, the shared per-channel INT4 offset-binary mean (`u_j`) strided
  across the 16 rows at `D / 32` bytes per slot, and the FP16 mean scale (`m_h`) in row 0 (or split across rows
  0 and 1 for `D = 32`). Every sub-block is self-contained inside its physical page, preserving compatibility with
  paged block reuse.
- **Physical-block-tagged BF16 Sink/Ring cache (`PagedCptcWindowState`):** Kernel-private device buffers cache the
  leading 128 sink tokens and recent 256-token ring in rotated BF16, keyed by `(physical_block_id, sub_block)` and
  logical `base_pos`. The window uses the CUDA provider allocator and is capped at 16 MiB per node, including packed
  snapshots. Enable the window by supplying
  `cptc_cache_generation`, a CPU int64 scalar (input 24). Keep it stable while continuing a cache and change it
  before using any externally recycled or restored page, even when the addresses and packed bytes match.
  Changing the generation or the bound cache buffers invalidates the window. Snapshots can detect additional
  packed-byte changes but cannot identify which BF16 rows produced equal bytes. Without a generation input,
  attention uses the packed cache only. Use packed-only mode for CUDA graph capture.
- **Write-through sealing:** Full 16-token prefill sub-blocks contained in the step's input are sealed directly from
  the input tensor; boundary and decode tokens stage into the tagged BF16 window and write a valid per-token CPTC
  row until slot 15 completes and seals the full 16-token BMS block when the full window entry is available. Attention
  reads the current chunk before appending or sealing, uses the tagged BF16 window on a hit for previous tokens, and
  falls back to CPTC + BMS decoding otherwise. FP16 activations use FP32 rotated attention intermediates and narrow
  the output only after the seed-0 inverse RHT. Residual scales use the row's RMS with finite FP16 saturation.
  When rollback truncates a sub-block with a nonzero packed mean, all retained rows must still be in the BF16
  window. Retained rows take priority over new sub-blocks that hash to the same window entry; those new
  sub-blocks remain packed-only. If the retained rows are missing, the packed mean can depend on the discarded
  suffix: the invocation leaves packed rows and
  other sequences' live BF16 rows unchanged and emits NaNs via the device validation path. Aligned rollbacks and
  rollbacks into zero-mean per-token sub-blocks do not require a window. An accepted rollback that leaves the sub-block partial re-encodes
  its live rows with zero mean, so later continuations do not depend on retaining the BF16 window.

> **Compatibility decision.** `PagedAttention` is already serialized as `com.microsoft::PagedAttention`
> opset 1. [§4](#4-schema--the-compatible-contract) is the single normative contract for that opset and
> evolves it **additively only**. [§21](#21-deferred-breaking-contract) records the breaking
> cache-layout ideas that were considered and rejected for opset 1; they are deferred to a separately
> versioned schema and must not replace the shipped contract in place.

## Table of Contents

- [1. Purpose and Scope](#1-purpose-and-scope)
- [2. Current State](#2-current-state)
- [3. Design Principles](#3-design-principles)
- [4. Schema — The Compatible Contract](#4-schema--the-compatible-contract)
- [5. Feature: `slot_mapping`](#5-feature-slot_mapping)
- [6. Feature: Attention Sink (`head_sink`)](#6-feature-attention-sink-head_sink)
- [7. Feature: Fused QK-Norm](#7-feature-fused-qk-norm)
- [8. Feature: Quantized Paged KV Cache](#8-feature-quantized-paged-kv-cache)
- [9. Feature: Sliding Window Attention](#9-feature-sliding-window-attention)
- [10. Feature: `attention_bias`](#10-feature-attention_bias)
- [11. Feature: `output_qk`](#11-feature-output_qk)
- [12. Feature: Multi-head Latent Attention (MLA)](#12-feature-multi-head-latent-attention-mla)
- [13. Kernel Dispatch and Backend Plan](#13-kernel-dispatch-and-backend-plan)
- [14. Shared Code with GroupQueryAttention](#14-shared-code-with-groupqueryattention)
- [15. Validation Rules](#15-validation-rules)
- [16. Shape Inference and Tooling](#16-shape-inference-and-tooling)
- [17. Testing Plan](#17-testing-plan)
- [18. Known Defects to Fix First](#18-known-defects-to-fix-first)
- [19. Phasing](#19-phasing)
- [20. Open Questions](#20-open-questions)
- [21. Deferred Breaking Contract](#21-deferred-breaking-contract)

---

## 1. Purpose and Scope

`PagedAttention` is the **server / continuous-batching** attention operator for ONNX Runtime.
`GroupQueryAttention` (GQA) remains the **padded-batch** operator used by edge and single-stream
scenarios. The two ops are deliberately separate:

| | `GroupQueryAttention` | `PagedAttention` |
|---|---|---|
| Query layout | `(batch_size, sequence_length, hidden_size)` — padded | `(token_count, hidden_size)` — packed varlen |
| KV cache | `(batch, kv_num_heads, max_seq, head_size)` BNSH, one contiguous buffer per sequence | `(num_blocks, block_size, kv_num_heads, head_size)` + `block_table` |
| Batching | Static, padded | Continuous / in-flight, ragged |
| Target | Edge, on-device, single stream | Multi-tenant serving, high throughput |

Rank and semantics of `query` differ between the two, and the KV aliasing contract differs
(GQA shares one past/present buffer per sequence; PagedAttention mutates a global block pool in
place). Overloading GQA with a `block_table` input is rejected as a design: ORT kernel matching is
by op type and type constraints, not by optional-input presence, so every EP that registers GQA
would claim a paged node and fail at run time instead of at partition time.

**This document specifies the feature work required to bring `PagedAttention` to parity with GQA
for popular LLMs** (GPT-OSS, Qwen3, Gemma 2/3, DeepSeek, Llama, Mistral, Phi), plus the paging
primitives (`slot_mapping`) that serving frameworks require, plus **Multi-head Latent Attention**
(§12) — which is not a GQA feature at all, but is native to this operator because MLA's entire
value proposition is a smaller paged KV cache.

## 2. Current State

Implemented today in `onnxruntime/contrib_ops/cuda/bert/paged_attention{.cc,.h,_impl.cu,_impl.h,_helper.h}`:

| Capability | State |
|---|---|
| Packed varlen Q/K/V and packed QKV | Done |
| Block KV cache, in-place update (`ReshapeAndCache`) | Done |
| `block_table` gather for reads | Done |
| RoPE (`do_rotary`, `rotary_interleaved`, `cos_cache`/`sin_cache`) | Done |
| `scale`, `softcap` | Done |
| `local_window_size` | Wired to Flash varlen (`local_window_size - 1`) and MEA; not validated end-to-end |
| Backends | FlashAttention varlen → Memory-Efficient Attention (CUTLASS fMHA) fallback |
| dtypes | `float16`, `bfloat16` only |
| EPs | CUDA only |

Not implemented: `slot_mapping` (a `slot_mappings` field exists in `PagedAttentionData` but is
never populated or consumed), `head_sink` / smooth softmax, QK-Norm, quantized cache,
`attention_bias`, `output_qk`, a dedicated paged decode kernel.

Structural limits in the current implementation:

- Sequence metadata is canonicalized with a single-CTA `cub::BlockScan` kernel (`FusedSanitizeSequenceLengthsSmallBatchKernel`, `workspace_bytes = 0`) for `batch_size < 256` and parallel device kernels with grid-wide CUB scans for `batch_size >= 256`, so this path has no fixed batch-size limit. Trusted runtimes that already validate `block_table`, `cumulative_sequence_length`, and `past_seqlens` can set `session.paged_attention.skip_input_sanitizer` (`"1"`) or `ORT_PAGED_ATTENTION_SKIP_SANITIZER=1` to bypass device-side sanitization and invalid-sequence output masking (including the per-layer `tree_parent_ids` classification), using the single-kernel `LaunchGetCumulativeSeqlensKV` path. That kernel runs only for backends that read `cumulative_seqlens_kv`: XQA decode and the split-KV GQA decode / speculative-verify kernel read `past_seqlens` instead and skip it.
- `block_size % 256 == 0` — see [§18](#18-known-defects-to-fix-first); this is almost certainly a bug.
  *(Partly true. It is a genuine FlashAttention tiling constraint, but a head-size-dependent one. See
  the implementation note in §18.1: validation now accepts any power-of-two `block_size >= 16` and
  the constraint has been moved into Flash backend eligibility, with fallback to the
  memory-efficient backend.)*
- MEA fallback materializes a **tight gathered, GQA-expanded** KV buffer of
  `[total_kv_tokens, num_heads, head_size]`; memory scales with context × query heads.
- A device→host sync per step to obtain `max_query_len` (and `total_kv_tokens` for MEA).
  *(Fixed. Dispatch and workspace sizing now use static shapes and upper bounds; see §4.7. The sync
  remains only as a prefill-side fallback that no capturable step reaches.)*

## 3. Design Principles

1. **Additive schema only.** `PagedAttention` is already shipped as contrib opset 1. All new inputs
   are appended at the end as `OpSchema::Optional`, all new attributes have defaults matching current
   behavior, and existing type constraints are only *widened*. No existing model breaks. This is
   binding: [§4.2](#42-compatibility-invariant) states the invariant, and the breaking alternatives
   that cannot satisfy it are deferred to [§21](#21-deferred-breaking-contract).
2. **Semantic parity with GQA, not schema parity.** A feature that exists in both ops must have
   identical math, identical attribute names, identical defaults, and identical scale-tensor
   layouts. Inputs that only make sense for padded batching (`past_key`, `past_value`,
   `total_sequence_length`, padded `position_ids`, `present_*`) are **never** mirrored.
3. **Share the math, not the schema.** New features are implemented once in a shared kernel layer
   parameterized by a KV *accessor* (contiguous BNSH vs. block table), so GQA and PagedAttention
   cannot drift. See [§14](#14-shared-code-with-groupqueryattention).
4. **Fail at partition time, not run time.** No stub kernels that return `NOT_IMPLEMENTED`. An EP
   either registers `PagedAttention` or does not.
5. **Prefer exact epilogues over new fused kernels** where an existing kernel already returns the
  quantities needed (see the `head_sink` LSE rescale in [§6](#6-feature-attention-sink-head_sink)).

## 4. Schema — The Compatible Contract

This section is the **single normative index table** for `com.microsoft::PagedAttention` opset 1.
Every other section in this document refers to these indices.

### 4.1 Decision

Evolve the operator additively. Preserve inputs 0–9, outputs 0–2, and every existing attribute with
its current meaning. Add model coverage and serving features through trailing optional inputs,
optional attributes whose defaults reproduce current behavior, a widened cache type constraint, and
`value_cache` becoming optional only for an explicitly selected latent-cache mode.

Do **not** merge `key_cache` and `value_cache`, replace the existing cache outputs, remove
`kv_num_heads`, rename `local_window_size`, or reinterpret an existing input combination. Those
options are recorded and deferred in [§21](#21-deferred-breaking-contract).

### 4.2 Compatibility Invariant

Every model valid under the shipped opset-1 schema remains valid and behaves identically when all
new inputs and attributes are absent. For such a model:

```text
T_CACHE == T
value_cache is present
key and value are either both present or both absent
kv_cache_layout == "SEPARATE"
v_head_size == 0
all quantization attributes select NONE
all trailing optional inputs are absent
```

The baseline this evolves from is the schema on ONNX Runtime `main`
(`onnxruntime/core/graph/contrib_ops/bert_defs.cc`): inputs 0–9 with `T`-typed caches, outputs 0–2
under a both-or-neither rule, and the seven attributes `num_heads`, `kv_num_heads`, `scale`,
`softcap`, `local_window_size`, `do_rotary`, `rotary_interleaved`.

### 4.3 Inputs

Indices 0–9 are unchanged from the shipped schema. Indices 10–18 are new and optional. The order
matches the landing order in [§19](#19-phasing), so the schema grows monotonically per phase.

| Idx | Name | Type | Shape | Status |
|-----|------|------|-------|--------|
| 0 | `query` | `T` | `(token_count, hidden_size)` or packed `(token_count, (num_heads + 2*kv_num_heads)*head_size)` | existing |
| 1 | `key` | `T` (opt) | `(token_count, kv_num_heads * head_size)` | existing — required in `LATENT` (§12) |
| 2 | `value` | `T` (opt) | `(token_count, kv_num_heads * head_size)` | existing — absent in `LATENT` (§12) |
| 3 | `key_cache` | **`T_CACHE`** | `(num_blocks, block_size, kv_num_heads, head_size)` | **type widened — §8** |
| 4 | `value_cache` | **`T_CACHE`** (opt) | `(num_blocks, block_size, kv_num_heads, head_size)` | **type widened; absent in `LATENT` — §12** |
| 5 | `cumulative_sequence_length` | `S` | `(batch_size + 1,)` | existing |
| 6 | `past_seqlens` | `S` | `(batch_size,)` | existing |
| 7 | `block_table` | `S` | `(batch_size, max_num_blocks_per_seq)` | existing — `-1` = unmapped (§9.2) |
| 8 | `cos_cache` | `T` (opt) | `(max_seq_len, rotary_dim/2)` | existing |
| 9 | `sin_cache` | `T` (opt) | `(max_seq_len, rotary_dim/2)` | existing |
| 10 | `slot_mapping` | `S` (opt) | `(token_count,)` | **new — §5** |
| 11 | `head_sink` | `T` (opt) | `(num_heads,)` | **new — §6** |
| 12 | `q_norm_weight` | `T` (opt) | `(head_size,)` | **new — §7** |
| 13 | `k_norm_weight` | `T` (opt) | `(head_size,)` | **new — §7** |
| 14 | `k_scale` | `T_KV_SCALE` (opt) | `(1,)` or `(kv_num_heads, 1, head_size)` | **new — §8** |
| 15 | `v_scale` | `T_KV_SCALE` (opt) | `(1,)` or `(kv_num_heads, 1, head_size)` | **new — §8**; absent in `LATENT` |
| 16 | `attention_metadata` | `S` (opt, **CPU**) | `(2,)` or `(3,)` | **new — trusted bounds only, §4.7** |
| 17 | `query_positions` | `S` (opt) | `(token_count,)` | **new — §4.8** |
| 18 | `attention_bias` | `T` (opt) | `(batch_size or 1, num_heads or 1, query_length_capacity, context_length_capacity)` | **new — §10** |

For `k_cache_dtype=v_cache_dtype="int4"`, the cache tensors use `uint8` storage and their last
dimension is `(head_size + 1) / 2`, not `head_size`.

`cumulative_sequence_length`, `past_seqlens`, and `block_table` are sanitized on the CUDA compute
stream before any cache address is resolved:

- cumulative query offsets are clamped to `[0, token_count]`, made nondecreasing, and fixed to start
  at zero and end at `token_count`;
- a negative `past_seqlens` value, or one that leaves insufficient capacity for that sequence's
  query tokens, suppresses that sequence's cache writes and produces zero output;
- `block_table == -1` remains the supported unmapped-page sentinel; values `< -1` or
  `>= num_blocks` are converted to that sentinel. Sentinel pages are never dereferenced, and the
  backends that read the paged cache in place mask them. A backend that gathers the cache first sees
  zeros there instead, so a page that some query token can attend to must be mapped (§9.3.3).

When `attention_metadata` supplies replay-wide bounds, or while a CUDA Graph is being captured or
replayed, sanitization is entirely device-side and malformed values follow the behavior above.
Without metadata, a backend that needs exact host lengths for workspace sizing or XQA eligibility
performs the existing device-to-host length readback. On that diagnostic path, malformed
`cumulative_sequence_length` or `past_seqlens` returns `INVALID_ARGUMENT` instead of being silently
sanitized. Block-table safety remains device-side on every path.

`max_context_len` is the largest per-sequence total KV length in the batch, bounded above by
`block_table.shape[1] * block_size`.

`attention_bias` is deliberately last: it is a correctness fallback with potentially large memory
cost that disqualifies every fused backend. The rank and broadcast dimensions match GQA; only the
two sequence extents differ because PagedAttention is packed and ragged (§10).

**Why this table says `head_size` and not `v_head_size`.** `v_head_size` may differ from `head_size`
**only** in `"LATENT"` mode (§12.3), and a `"LATENT"` node has no `value`, no `value_cache`, and no
`v_scale` — V is a *view* of the leading `v_head_size` channels of `key_cache`, so there is nothing
left to give a separate width to. Every V-carrying tensor above therefore exists only in
`"SEPARATE"` mode, where `effective_v_head_size == head_size` by definition. The document spells
`effective_v_head_size` only in the two places where the width genuinely varies: output 0 (§4.4) and
the V view of `key_cache` (§12.3).

### 4.4 Outputs

| Idx | Name | Type | Shape | Status |
|-----|------|------|-------|--------|
| 0 | `output` | `T` | `(token_count, num_heads * effective_v_head_size)` | existing (shape generalized by §12) |
| 1 | `key_cache_out` | `T_CACHE` (opt) | aliases `key_cache` | existing |
| 2 | `value_cache_out` | `T_CACHE` (opt) | aliases `value_cache` | existing |
| 3 | `output_qk` | `QK` (opt) | `(num_heads, token_count, max_context_len)` | **new — §11** |

In `SEPARATE` mode outputs 1 and 2 are both present or both absent, preserving the shipped rule. In
`LATENT` mode output 1 may be present and output 2 must be absent.

Requesting `output_qk` requires a four-entry ONNX output list. Unused optional output positions are
represented by an **empty output name**; indices are never compacted. A `LATENT` node requesting
`output_qk` therefore writes `[output, key_cache_out-or-empty, "", output_qk]`.

`output_qk` uses its own `QK` type constraint rather than `T`, matching GQA, so the QK matrix can be
emitted in `float32` independently of the activation type.

**Aliasing.** The shipped implementation requires the cache outputs to be the *same buffer* as the
corresponding inputs, but enforces it only as a runtime pointer-equality check in
`paged_attention.cc` that returns `INVALID_ARGUMENT`. There is no `.Alias()` in the kernel definition,
so a graph in which the allocation planner does not happen to reuse the input buffer fails at run
time rather than at partition time — a violation of design principle 4 (§3). Registering
`.Alias(3, 1).Alias(4, 2)` on the kernel def is fully compatible and belongs in P0 (§19). A
functional-output contract that stays correct when the planner cannot reuse the buffer is a
different, breaking contract and is deferred (§21).

### 4.5 Attributes

Names, defaults, and value sets follow GQA so a graph rewriter can move an attribute between the two
ops without translation.

| Name | Type | Default | Status |
|---|---|---|---|
| `num_heads` | INT | required | existing |
| `kv_num_heads` | INT | required | existing |
| `scale` | FLOAT | `1/sqrt(head_size)` | existing — mandatory in `LATENT` (§12.6) |
| `softcap` | FLOAT | `0.0` | existing |
| `is_causal` | INT | `1` | `0` removes the right-hand causal bound on all CUDA backends |
| `local_window_size` | INT | `-1` | existing — §9 |
| `do_rotary` | INT | `0` | existing |
| `rotary_interleaved` | INT | `0` | existing |
| `qk_norm_epsilon` | FLOAT | `1e-6` | **new — §7** |
| `k_quant_type` | STRING | `"NONE"` | **new — §8**; `NONE` \| `PER_TENSOR` \| `PER_CHANNEL` |
| `v_quant_type` | STRING | `"NONE"` | **new — §8**; same value set |
| `k_cache_dtype` | STRING | `""` | **new — §8**; `""` = the K cache tensor's own element type |
| `v_cache_dtype` | STRING | `""` | **new — §8**; `""` = the V cache tensor's own element type |
| `v_head_size` | INT | `0` | **new — §12**; `0` = `head_size`. Non-zero and `!= head_size` is legal **only** in `LATENT` |
| `rotary_offset` | INT | `0` | **new — §12.5** |
| `kv_cache_layout` | STRING | `"SEPARATE"` | **new — §12**; `SEPARATE` \| `LATENT` |
| `qk_output` | INT | `0` | **new — §11**; `0` none, `1` pre-softmax, `2` post-softmax |
| `output_gate_packed` | INT | `0` | **new**; `1`: the packed QKV `query` carries the `output_gate` after V (below) |

`output_gate_packed = 1` lets one projection produce Q, K, V and the sigmoid output gate (Muse Glimmer's
`attn * sigmoid(gate_proj(x))`): each packed `query` row is `(num_heads + 2 * kv_num_heads + num_heads) * head_size`
wide and its last `num_heads * head_size` channels are the gate, read in place with the row stride (the `output_gate`
input must then be absent). At decode this saves one GEMV launch per layer and lets the merged GEMV fill the GPU
better. Packed QKV and `SEPARATE` only.

`k_cache_dtype` and `v_cache_dtype` name the *logical* element type of each cache. Every value is
spelled as the ONNX element type it denotes. `""` — the default — means the cache tensor's own
element type is also the logical type; `"float16"`, `"bfloat16"`, `"int8"` and `"float8e4m3fn"` name
that same type explicitly and must agree with the tensor. `"int4"` describes signed values packed
two per byte in a `uint8` cache and is supported by the CUDA INT4 build. A `uint8` cache requires
an explicit `"int4"` attribute; `"float4e2m1"` remains reserved and rejected. Every
value is a signed, zero-symmetric type — there is no zero-point input, so `uint4` / `uint8` are
deliberately not in the vocabulary (§8.3.1).

A *dtype*, not a bit width, is the right unit here. Bit width alone cannot distinguish `int4` from
`float4e2m1` — same width, unrelated decode math — and for every non-packed format it is pure
redundancy against the cache tensor's element type, i.e. a second source of truth that can only ever
agree or disagree. K and V stay independent so future formats may use different precisions for each
(for example, TurboQuant-style mixed-precision caches). The current schema still binds both cache
tensors to `T_CACHE`; a future format whose K and V tensors have different ONNX element types must
additionally split that type constraint into `T_K_CACHE` and `T_V_CACHE`. Byte-backed sub-byte
formats can differ in logical width while both tensors remain `uint8`.

Do **not** add `window_size_left` / `window_size_right` to opset 1. `local_window_size = W` has the
established meaning of admitting `W` positions *including* the current token; its Flash parameters
are `window_size_left = W - 1`, `window_size_right = 0`.

### 4.6 Input-Mode State Machine

Input mode is determined by `kv_cache_layout` and Q/K/V presence. No separate format attribute is
needed.

| `kv_cache_layout` | `query` | `key` | `value` | `value_cache` | Mode |
|---|---|---|---|---|---|
| `SEPARATE` | Q | present | present | required | separate Q/K/V |
| `SEPARATE` | packed QKV | absent | absent | required | packed QKV |
| `LATENT` | absorbed Q | present (latent row) | absent | absent | absorbed MLA |

Every other presence pattern is `INVALID_ARGUMENT`. In particular, `SEPARATE` preserves the shipped
rule exactly: K and V are packed inside `query` iff both `key` and `value` are absent. `LATENT` is
explicitly selected by `kv_cache_layout`, so its key-present/value-absent pattern cannot be confused
with packed QKV.

Shape inference and runtime validation must inspect `kv_cache_layout` **before** applying the shipped
`value absent => packed QKV` branch. In `LATENT`, `query.shape[1] / num_heads` determines
`head_size`; in packed `SEPARATE`, the existing
`query.shape[1] / (num_heads + 2 * kv_num_heads)` formula remains unchanged.

### 4.7 CUDA Graph Contract and `attention_metadata`

Decode is launch-bound, so CUDA graph replay is the main performance lever and the schema must not
obstruct it. Two properties of the ORT implementation determine the whole contract:

1. `cudaStreamSynchronize` on a capturing stream is illegal, so the unconditional per-step D→H sync
   in `paged_attention.cc` (§18.4) makes the operator **uncapturable** today.
2. On replay, `InferenceSession::Run` short-circuits to
   `cached_execution_provider_for_graph_replay_.ReplayGraph(...)` and never builds an
   `ExecutionFrame`. **No kernel's `ComputeInternal` runs again.** Backend selection, grid
   dimensions and workspace extents are all frozen at capture.

Property 2 is the one that constrains the schema. A CPU-resident input is read exactly once, at
capture. `max_kv_len` and `total_kv_tokens` grow with every decode step, so a host input carrying
their *exact* values would leave a captured graph attending over the capture-step's KV length for the
rest of the sequence — silently wrong, and undetectable by the producer. "Recapture when the metadata
changes" is not a mitigation for decode, where it changes every token.

> **Replay-invariance rule.** No host-visible value may determine a loop trip count, a mask boundary,
> or a memory extent that varies per step. Host values may only *select* the kernel and *size* the
> launch, and must stay valid for every step the captured graph will serve. Every per-step quantity
> is read on device from `cumulative_sequence_length`, `past_seqlens` and `block_table`.

Three derivations satisfy the rule, none of which needs a synchronization:

| Quantity | Source | Replay-safe because |
|---|---|---|
| decode vs. prefill dispatch | static shapes: `query.shape[0] == cumulative_sequence_length.shape[0] - 1` | shapes are fixed for a captured graph |
| grid size, gather/workspace extents | static capacity bound `max_kv_len_bound = block_table.shape[1] * block_size` | independent of step |
| split-KV eligibility | `max_kv_len_lower_bound` lower bound, when supplied | proves splitting is worthwhile on every replay |
| per-sequence KV length, causal and window masking, gather trip counts | device `past_seqlens` / `cumulative_sequence_length` | re-read from device memory on every replay |

The shape test is a **performance heuristic only**. `token_count <= batch_size` does not prove that
every sequence contributes exactly one query token — one sequence may contribute two while another
contributes none. The paged decode kernel must therefore derive each token's sequence and position
from `cumulative_sequence_length` on device and stay correct for ragged input. Correctness never
depends on the heuristic being right, only speed.

This removes the D→H sync **unconditionally** and without any new input, which is a stronger result
than making the sync conditional on a host hint. Sizing by the capacity bound instead of the exact
length costs empty split blocks that exit after a single device read — far cheaper than a per-layer,
per-step sync.

`attention_metadata` is consequently demoted to optional **replay-wide bounds**:

```text
attention_metadata : (2,) or (3,) int32, OrtMemTypeCPUInput
  [0] max_query_len_bound   # 0 = unknown. Replay-wide upper bound on tokens from any one sequence.
  [1] max_kv_len_bound      # 0 = unknown. Replay-wide upper bound on total KV length of any sequence.
  [2] max_kv_len_lower_bound  # Optional; 0 = unknown. Replay-wide lower bound on the largest
                              # per-sequence KV length in the batch.
```

- The first two entries are **upper bounds, never exact values**, and must hold for *every* step the node —
  or the captured graph containing it — will serve.
- `0` means "no bound"; the implementation falls back to `token_count` for query length and to
  `block_table.shape[1] * block_size` for KV length.
- The implementation clamps an over-large bound to the corresponding static limit. A non-zero
  bound smaller than an actual per-step value violates the input contract and may omit work and
  produce an incorrect result. The kernel cannot detect that violation without reading the device
  length tensors back to the host.
- A valid bound may only shrink launch dimensions and workspace sizes. It must not enter a mask
  comparison. Device loops use the current device lengths, additionally bounded by the trusted
  launch/workspace extent.
- `max_kv_len_lower_bound` is a provider-neutral, performance-only lower bound on
  `max_i(past_seqlens[i] + query_len[i])`. CUDA currently uses it for split-KV eligibility, but its
  contract does not name or require that backend. Shape `(2,)` remains supported and defaults this
  value to `0` (unknown), disabling split-KV unless an exact device readback is already required.
- The upper bound or block-table capacity cannot be substituted for this lower bound. A producer may
  pad a short live sequence to a large replay capacity, and treating that capacity as live length
  would force split/combine overhead on every early replay.
- Even for an invalid bound, every device read must remain memory-safe: device lengths and static
  tensor capacities guard all accesses. This safety property does not imply a correct result when
  the producer violates the upper-bound contract.
- CUDA accepts `max_kv_len_lower_bound == -2` as an append-only sentinel for causal and non-causal
  nodes alike: the step only normalizes/rotates K and appends K/V to the paged cache, skips
  attention, and zero-fills `output`. Use it only when no consumer reads `output` for that step.
  Like the other bounds, the sentinel is read on the host when the node runs, so under CUDA graphs it
  is fixed when the graph is captured: replays repeat the recorded append-only (or attention) launches
  whatever `attention_metadata` then holds. Switching a step to or from append-only needs its own
  graph (a separate `gpu_graph_id`) or a new capture; changing the input value alone has no effect.
- It must be a **graph input fed from the host**, never the output of an in-graph node. An in-graph
  producer would be placed on the CPU EP and trip the `AreAllNodesInMainGraphAssignedToOneEp` check
  that gates graph capture.

`total_kv_tokens` is **not** part of the input. It was only ever used to size the MEA gather buffer,
which must now be sized by `batch_size * max_kv_len_bound` so that the allocation is replay-invariant.

> **Implementation note (implemented).** `attention_metadata` exists as input 16 with the semantics
> above, and the D→H readback is gone from every configuration a CUDA graph can reach.
>
> Backend selection is now the static shape test of the table above: `token_count <= batch_size`
> selects the paged decode backend (when the cache is quantized or FlashAttention is ineligible),
> with no host knowledge of the actual per-sequence query lengths. That is safe because
> `PagedDecodeSplitKV` is indexed by **global query token** — it resolves each token's sequence and
> position from `cumulative_seqlens_q` on device and applies per-token causal and window masks — so
> a wrong heuristic costs speed, never correctness. The fused QK-Norm / rotary prologue was made
> token-indexed for the same reason, which removed its dependence on `max_query_len` entirely.
>
> Everything the host still needs is an upper bound, and each bound has a static fallback used when
> no metadata is supplied:
>
> | Host quantity | Consumer | Bound used |
> |---|---|---|
> | `max_query_len` | `params.seqlen_q` (Flash), `p.sequence_length` (MEA) — grid extent only | `max_query_len_bound`, else `token_count` |
> | `max_kv_len` | quantized-Flash `max_seqlen_k`, split workspace sizing | `max_kv_len_bound`, else `block_table.shape[1] * block_size` |
> | split-KV eligibility | FlashAttention decode dispatch | `max_kv_len_lower_bound`, else disabled unless exact lengths were read back |
> | `total_kv_tokens` | gather staging buffer extent | `batch_size * max_kv_len_bound` |
>
> Two narrow cases still take the readback, and only when the caller supplied **no** metadata at all:
> a gather backend (MEA, or FlashAttention on a quantized cache), because with no bound the
> capacity-based staging allocation would be a large over-allocation for a short prefill; and
> single-token quantized-cache XQA, whose one-output-row-per-batch-index layout needs *proof* of
> exactly one token per sequence rather than the shape heuristic. Native FP16-cache XQA requires metadata and stays on
> asynchronous Flash when it is absent and Flash is eligible; otherwise it uses the portable paged
> decoder. Neither readback case can occur on a capturable step — a captured step is
> decode-shaped over a paged cache, so no gather runs, and a producer that captures must supply
> `attention_metadata` anyway, since replay-wide bounds are the only replay-safe host input. Both
> cases are prefill-side, and prefill is never captured.
>
> Measured with nsys on a single-node decode graph, this removes one `cudaStreamSynchronize` and two
> D→H `cudaMemcpyAsync` per node per `Run`, leaving zero of either — for the **unquantized** cache as
> well as the quantized ones, which is what makes `enable_cuda_graph=true` work for every KV type.

Producers additionally owe the usual CUDA-graph obligations, which are outside this operator's
contract: fixed device addresses for `key_cache`, `value_cache`, `block_table`, `past_seqlens` and
`cumulative_sequence_length` across replays, and separate captures for prefill and decode.

### 4.8 `query_positions`

When absent, token `j` of sequence `b` has position `past_seqlens[b] + j` — the shipped behavior.
When present, element `j` supplies the linear logical position used for in-op RoPE and for backends
that support arbitrary-position causal and window masking.

This covers linear position overrides and chunked prefill. It does **not** by itself encode tree
ancestry: Medusa and general tree attention additionally require a branch/ancestor mask, which is
deferred (§21). Backends that derive positions solely from packed row alignment are ineligible
whenever the supplied positions differ from the legacy sequence.

Cached K is stored **after** RoPE, so reusing a cached block at a different logical position is
invalid unless the producer guarantees the block was rotated for that position, or the backend
re-rotates on read. `query_positions` does not make an already-rotated prefix relocatable.

`query_positions` is `int32` and 1-D over `token_count`, unlike GQA's `position_ids`, which is
`int64` and 2-D over `(batch_size, sequence_length)`. The divergence is deliberate — the packed
varlen layout has no `(batch, seq)` grid — but it does mean a GQA↔PagedAttention rewriter needs a
`Cast` plus a reshape here.

### 4.9 Type Constraints

| Name | Allowed | Change |
|---|---|---|
| `T` | `float16`, `bfloat16` | unchanged |
| `T_CACHE` | `float16`, `bfloat16`, `int8`, `float8e4m3fn`, `uint8` | **new** (split out of `T`) |
| `T_KV_SCALE` | `float` | **new** |
| `QK` | `float`, `float16`, `bfloat16` | **new** — §11 |
| `S` | `int32` | unchanged |

Splitting `T_CACHE` out of `T` is backward compatible: every previously valid model has
`T_CACHE == T`. The constraint name is `T_KV_SCALE`, matching GQA and the registration already in
`paged_attention.cc`.

`uint8` stores packed signed INT4, not an unsigned logical cache type. Its CUDA registrations require
`onnxruntime_USE_INT4_KV_CACHE=ON`.

## 5. Feature: `slot_mapping`

### 5.1 Problem

Today the write slot for each token is *derived* inside `ReshapeAndCache`:

```
batch_id      = binary_search(cumulative_seqlens_q, token_id)     // which sequence owns this token
token_offset  = token_id - cumulative_seqlens_q[batch_id]
position      = past_seqlens[batch_id] + token_offset
block_id      = block_table[batch_id * max_num_blocks_per_seq + position / block_size]
slot          = block_id * block_size + position % block_size
```

This hard-codes "append `n_b` contiguous tokens at the end of sequence `b`". It cannot express:

- **Prefix caching** — a prefill whose first *k* tokens hit an already-populated shared block must
  *not* rewrite those slots (and must not have its KV recomputed into them).
- **Speculative / tree decoding** — draft tokens are written speculatively and rejected tokens must
  be discarded; positions are not a contiguous run.
- **Chunked prefill with out-of-order scheduling**, where the scheduler owns slot assignment.
- **Cache-aware scheduling / block migration**, where the runtime, not the kernel, decides placement.

It also concentrates a whole class of out-of-bounds bugs in the kernel (see [§18](#18-known-defects-to-fix-first)).

### 5.2 Design

Add optional input 10, `slot_mapping`, `int32`, shape `(token_count,)`.

Each element is a **flat slot index** into the cache viewed as
`[num_blocks * block_size, kv_num_heads, head_size]`:

```
slot_mapping[t] = block_id * block_size + offset_in_block      // 0 <= slot < num_blocks * block_size
slot_mapping[t] = -1                                            // do not write this token's K/V
```

Semantics:

- **When present**, `slot_mapping` is authoritative for the *write* path. `ReshapeAndCache` performs
  no binary search and no derivation; it reads `slot_mapping[token_id]` directly. Tokens with `-1`
  skip the K/V store entirely (their Q still participates in attention). This is the prefix-cache
  and rejected-speculative-token case.
- **When absent**, behavior is exactly today's derivation — full backward compatibility.
- `block_table` remains **required** in both cases: it drives the *read* path (which blocks make up
  each sequence's context). `slot_mapping` only controls writes.
- `past_seqlens` and `cumulative_sequence_length` remain required; they still define the causal mask
  and context length per sequence.

### 5.3 Implementation

`ReshapeAndCache` becomes templated on a slot resolver:

```cpp
struct DerivedSlotResolver { /* current binary-search + block_table derivation */ };
struct ExplicitSlotResolver { const int* slot_mapping;
                              __device__ int operator()(int token_id) const { return slot_mapping[token_id]; } };
```

The explicit resolver removes the per-thread binary search over `cumulative_seqlens_q`, which is a
measurable win for large batches and eliminates the OOB failure mode. The kernel guards
`slot < 0 → return` and (debug builds) `slot < num_blocks * block_size`.

`PagedAttentionData<T>::slot_mappings` already exists as an unused field; it is renamed to
`slot_mapping` and wired.

### 5.4 Validation

- Rank 1, `shape[0] == token_count`.
- Element type `int32`.
- Range checking is performed on device without a host synchronization. `-1` suppresses the write;
  values below `-1` or at/above `num_blocks * block_size` are also treated as suppressed writes.

### 5.5 Why not derive-only

Deriving slots keeps the graph smaller but pushes scheduling policy into the kernel. Every serving
framework that matters (vLLM, TRT-LLM, SGLang) passes an explicit slot mapping precisely because
the scheduler — not the attention kernel — owns block allocation. Keeping the derived path as the
default preserves the simple single-turn case; the explicit path unlocks serving.

## 6. Feature: Attention Sink (`head_sink`)

### 6.1 Math

Identical to GQA. With per-head sink value $s_h$ over $T$ attended positions:

$$
\text{softmax}_i = \frac{e^{x_i - m}}{e^{s_h - m} + \sum_{j} e^{x_j - m}}, \qquad m = \max\!\left(s_h, \max_j x_j\right)
$$

Equivalent to appending one extra logit $s_h$ that contributes to the denominator only. Used by
GPT-OSS. The internal sink-enabled softmax path is selected whenever `head_sink` is present; there
is no standalone attribute for an unlearned zero-valued sink.

### 6.2 Design: exact LSE epilogue (preferred)

FlashAttention varlen already produces `softmax_lse` and the buffer is already allocated in
`paged_attention.cc`. For query token $t$ and head $h$, Flash returns

$$
\ell_{t,h} = \log\!\sum_j e^{x_j}, \qquad o_{t,h} = \frac{\sum_j e^{x_j} v_j}{\sum_j e^{x_j}}
$$

Adding the sink changes only the denominator, so the corrected output is an **exact** elementwise
rescale:

$$
o^{\text{sink}}_{t,h} = o_{t,h} \cdot \frac{e^{\ell_{t,h}}}{e^{\ell_{t,h}} + e^{s_h}}
                      = o_{t,h} \cdot \frac{1}{1 + e^{\,s_h - \ell_{t,h}}}
$$

This is a single `token_count × num_heads × head_size` pass over the output, computed in FP32 and
cast back to `T`. It requires **no change to the Flash kernel**, composes with sliding window,
softcap, GQA grouping, and packed QKV, and is numerically exact (the $1/(1+e^{s-\ell})$ form is
stable for both signs of $s - \ell$).

Implementation: `LaunchApplyHeadSink(output, softmax_lse, head_sink, token_count, num_heads, head_size, stream)`
in `paged_attention_impl.cu`, invoked after `mha_varlen_fwd` when `data.head_sink != nullptr`.

### 6.3 MEA fallback

The CUTLASS fMHA path does not expose an LSE output in the current ORT wrapper. Options, in order of
preference:

1. Enable the fMHA LSE output (`output_accum` / `logsumexp` variant) and reuse the same epilogue.
2. Reject `head_sink` on the MEA path and require Flash (SM80+, FP16/BF16). Since PagedAttention is
   a server op and already requires Flash *or* MEA, and GPT-OSS deployments are SM80+, this is an
   acceptable Phase-1 restriction — but it must be a clear `INVALID_ARGUMENT`, not silent wrong math.

Phase 1 ships option 2 with option 1 as follow-up.

### 6.4 Validation

- Rank 1, `shape[0] == num_heads`, element type `T`.

## 7. Feature: Fused QK-Norm

### 7.1 Math

Identical to GQA §3. Per head, over `head_size` channels, applied to Q and K **before** RoPE:

$$
x_\text{norm}[c] = x[c] \cdot \frac{1}{\sqrt{\frac{1}{H}\sum_{j} x[j]^2 + \epsilon}} \cdot w[c]
$$

`H = head_size`; `w` is `q_norm_weight` for Q and `k_norm_weight` for K, both 1D `(head_size,)` of
type `T`, shared across heads; `epsilon = qk_norm_epsilon` (default `1e-6`). Sum of squares is
reduced in FP32.

Required by **Qwen3, Gemma 2/3, OLMo2, SmolLM3**.

### 7.2 Design

PagedAttention already has a prologue kernel that unpacks packed QKV, applies RoPE, and calls
`ReshapeAndCache`. QK-Norm is fused into that prologue:

```
[packed QKV split] → [QK-Norm on Q and K] → [RoPE on Q and K] → [ReshapeAndCache writes K,V]
```

Critically, **the normalized-and-RoPE'd K is what lands in the block cache**, matching GQA's
`UnpackRoPEAppend` ordering. Cached K is therefore directly consumable by attention on later steps —
QK-Norm is never re-applied to cached K.

### 7.3 Workspace implication

Today `workspace_buffer` is allocated only when `do_rotary_` or `is_packed_qkv`. QK-Norm requires a
writable Q (and K) buffer even when neither holds. The allocation condition becomes:

```cpp
const bool needs_prologue = do_rotary_ || parameters.is_packed_qkv || has_qk_norm;
if (needs_prologue) {
  workspace_buffer_bytes = sizeof(T) * token_count * (hidden_size + kv_hidden_size);
}
```

(When only QK-Norm is active, K must also be staged because its normalized form is what is cached.)

### 7.4 Validation

- `q_norm_weight` and `k_norm_weight` must be provided **together**; one alone is `INVALID_ARGUMENT`.
- Rank 1, `shape[0] == head_size`, element type `T`.
- `qk_norm_epsilon > 0`.

## 8. Feature: Quantized Paged KV Cache

### 8.1 Goal

Store the block cache in INT8, FP8 E4M3, or packed INT4 while `query` remains FP16/BF16, halving (or
better) the dominant memory consumer in a serving deployment and proportionally reducing HBM traffic
on the decode path. Scope for this phase: **`PER_TENSOR` and `PER_CHANNEL`** static scales.
INT4 uses the portable decode and gather paths plus dedicated XQA decode and speculative-decode
kernels. Performance and model-quality evaluation are separate gates; reduced cache storage alone
does not establish either.

### 8.2 Schema

- `key_cache` / `value_cache` use `T_CACHE ∈ {float16, bfloat16, int8, float8e4m3fn, uint8}`.
- `k_scale` / `v_scale` (inputs 14, 15), type `T_KV_SCALE` = **always FP32**, matching GQA.
- Attributes `k_quant_type`, `v_quant_type` ∈ `{"NONE", "PER_TENSOR", "PER_CHANNEL"}`,
  plus independent `k_cache_dtype` and `v_cache_dtype` attributes. Packed INT4 requires `"int4"`.
- Kernel becomes `PagedAttention<T, T_CACHE>`, registered for the same combinations GQA uses:
  `{MLFloat16, BFloat16} × {same as T, int8_t, Float8E4M3FN, uint8_t}`, with the narrow formats build-gated.

### 8.3 Scale layout under the block layout

The block cache is `(num_blocks, block_size, kv_num_heads, head_size)`. A `PER_CHANNEL` scale of
shape `(kv_num_heads, 1, head_size)` — the same shape GQA uses — broadcasts naturally over the
leading `(num_blocks, block_size)` dims. **This is why the GQA scale shape is reused verbatim**: the
quantize/dequantize helpers index only on `(kv_head, channel)` and are layout-agnostic.

| Mode | Scale shape | Indexing |
|---|---|---|
| `PER_TENSOR` | `(1,)` | scalar |
| `PER_CHANNEL` | `(kv_num_heads, 1, head_size)` | `scale[h * head_size + c]` |

`v_scale` uses the same last dimension, `head_size`: it exists only where a `value_cache` exists,
which is `"SEPARATE"` mode, and `effective_v_head_size == head_size` there (§12.3). Under
`"LATENT"` there is one physical cache and `k_scale` alone describes it, so `v_scale` is rejected
(§8.7, §12.9); the V dequant of that cache indexes `k_scale` with the `head_size` stride and reads
only its leading `v_head_size` entries.

Symmetric quantization, same formulas as GQA:

| Type | Range | Quantize |
|---|---|---|
| INT8 | `[-128, 127]` | `q = clamp(round(x / scale), -128, 127)` |
| FP8 E4M3 | `[-448, 448]` | `q = clamp(x / scale, -448, 448)` |
| INT4 | `[-8, 7]`, 2/byte | `clamp(round(x / scale), -8, 7)`; last cache dim `(head_size + 1) / 2` |

INT4 uses round-to-nearest-even and stores `q + 8`, with the even channel in the low nibble.
Zero-filled logical padding is `0x88`, not `0x00`. The caller initializes unwritten slots;
the operator preserves every slot not selected by the write map.

Scale values must be finite FP32 values. Signed scales are supported: negative values use the
same division and multiplication formulas. A zero scale writes a zero logical code and dequantizes
to zero; all-zero and mixed-zero tables are supported. Subnormal scales are supported by the
portable CUDA path, which divides directly rather than forming a potentially infinite reciprocal.
NaN and infinity are outside the input contract; their numerical outputs are unspecified. Scale
values live on the device and are not validated by a synchronizing host readback. Producers must
validate them before use. FP32 intermediate products, attention logits, and the final activation
must still fit their respective types; finite scales alone do not guarantee finite arithmetic.

#### 8.3.1 Zero point: always 0, and why the vocabulary is signed-only

There is **no zero-point input and no zero-point attribute**. Dequantization is exactly
`x = q * scale`, with an implied zero point of `0`. Consequently every value `k_cache_dtype` /
`v_cache_dtype` may name is a *signed, zero-symmetric* type: `int8`, `float8e4m3fn`, `int4`,
`float4e2m1`, plus the unquantized floats. `uint4` and `uint8` are deliberately **absent**: an
unsigned logical type under symmetric quantization implies an offset of `2^(bits-1)` (128 for uint8,
8 for uint4) that nothing in the contract carries, so admitting the name would let two
implementations disagree about whether the stored code is biased. Unsigned logical types must arrive
together with the optional zero-point inputs sketched in §21.3, not before.

> **Storage bias is not a zero point.** INT4 is *stored* in an unsigned nibble biased by `+8`
> (`store = q + 8`, `load = nibble - 8`), which is how ORT's MLAS KV path already packs its `S4`
> modes (`kInt4Bias` in `mlas/lib/qkv_quant_common.h`). That bias is a storage encoding removed
> before the value is used; the *logical* value stays signed in `[-8, 7]` and the dequantization is
> still `q_signed * scale`. Naming that format `uint4` would be wrong.

**The kernels depend on this, not merely comply with it.** The §8.5 Phase 3 decode kernel folds
`k_scale` into Q at load time and `v_scale` into the reduce epilogue. Those foldings are exact only
because the zero point is 0:

$$\sum_c q_c \cdot (k_c \cdot s_k) = \sum_c (q_c \cdot s_k) \cdot k_c$$

With a non-zero zero point $z$ the score becomes
$\sum_c q_c (k_c - z) s_k = s_k \sum_c q_c k_c - z\,s_k \sum_c q_c$, so a per-(token, head)
correction term appears in the QK product and a second one in the PV product. That is a structural
change to the kernel, not an extra subtraction — which is the concrete reason zero points are a
versioned-successor topic rather than a late addition.

### 8.4 Write path

`ReshapeAndCache` gains the quantization step. After QK-Norm and RoPE, K/V are quantized as they are
scattered to their slots. This is a natural fit: the kernel is already elementwise over
`(token, kv_head, channel)`, which is exactly the `PER_CHANNEL` scale index.

Packed INT4 selects `ReshapeAndCacheHeads` instead: one block per `(token, kv_head)` for each
tensor, so a whole head is resident when its channel pairs are packed into nibbles. The original
elementwise path remains for native, INT8, and FP8 caches. Both paths reuse the explicit/derived
slot resolvers and skip negative or out-of-range write slots.

When the fused QK-Norm / RoPE prologue runs (§7) with derived slots (no `slot_mapping`) and a native or INT8
cache, the prologue stores K and V itself: its K-head blocks quantize the normalized, rotated values they already
hold, and extra V-head blocks copy V, with the same slot rules and rounding as `ReshapeAndCache`, which is then
skipped (one launch per layer instead of two). `ORT_PAGED_FUSED_KV_STORE=0` restores the separate kernel.

For BFloat16 heads of 128 channels with RoPE over the whole head (rotate-half) or none, the prologue runs a vectorized
kernel: a group of threads handles one (token, head) with 16- or 8-byte accesses, and a block covers several heads
instead of one block per (token, head). It computes every channel as the per-head kernel does, and its RMS norm follows
the same reduction tree with warp shuffles, so its outputs and cache contents are bitwise identical. On H200 it runs a
32K-token Muse Glimmer prefill layer (32 Q + 2 K + 2 V heads) in 0.39 ms instead of 1.84 ms. Steps with the Q fold or
tree positions (decode and speculative verification) use 4 channels per thread, which keeps their latency at the
per-head kernel's or better. `ORT_PAGED_QK_PROLOGUE_VEC=0` keeps the per-head kernel.

### 8.5 Read path

Phase 2 (correctness first): **dequantize-on-gather**. The MEA fallback already materializes a
gathered `[total_kv_tokens, num_heads, head_size]` KV buffer via `GatherAndExpandPagedKVCache`; that
kernel is extended to dequantize while gathering, and the Flash varlen path is routed through the
same gather when the cache is quantized. Cost: one extra pass over the live context per step, and
the gather buffer is FP16/BF16-sized. Correct, low-risk, and reuses existing code.

Phase 3 (performance): a **paged decode kernel with in-kernel dequantization**, following the GQA
XQA approach — for `PER_TENSOR`, fold `k_scale` into the QK score scale and `v_scale` into the output
accumulator; for `PER_CHANNEL`, fold the K scale into Q before attention and apply the V scale to the
output afterward. Both are `O(num_heads * head_size)` passes and avoid touching the full cache. This
is the path that makes a quantized cache actually pay off; the gather-based Phase 2 mostly buys
memory capacity, not bandwidth.

Packed INT4 unpacks a nibble at a time through the same `ReadPagedCache` accessor on both the
split-KV decode and the gather paths, so the scale foldings above are unchanged. Gather still
materializes an FP16/BF16 staging buffer, so INT4 does not reduce that prefill allocation.

### 8.6 Build gating

Mirror GQA: `onnxruntime_USE_FP8_KV_CACHE` and `onnxruntime_USE_INT4_KV_CACHE` both default to
`ON`. CUDA builds include the INT4 kernels by default; set
`--cmake_extra_defines onnxruntime_USE_INT4_KV_CACHE=OFF` to omit them. Existing CMake build
directories retain their cached option value, so pass `onnxruntime_USE_INT4_KV_CACHE=ON` explicitly
when reusing a directory configured with the feature disabled. INT8 kernels are always built.

### 8.7 Validation

- `k_quant_type != "NONE"` requires `k_scale`; likewise for V. Conversely, a `k_scale` with
  `k_quant_type == "NONE"` is `INVALID_ARGUMENT`.
- `T_CACHE != T` requires a non-`NONE` quant type; `T_CACHE == T` requires both to be `NONE` and both
  scales to be absent.
- `k_cache_dtype` and `v_cache_dtype` may be `""` for non-packed caches, quantized or not:
  the cache tensor's element type is the logical element type. Naming that type explicitly
  (`"float16"`, `"bfloat16"`, `"int8"`, `"float8e4m3fn"`) is accepted but must agree with the tensor.
  `"int4"` requires a `uint8` cache with packed last dimension; `"float4e2m1"` remains unsupported.
  Unsigned logical types (`uint4`, `uint8`) are rejected outright: quantization
  here has no zero point (§8.3.1).
- In `"LATENT"` mode only K storage exists: `k_quant_type` and `k_scale` describe the latent row,
  `v_quant_type` and `v_cache_dtype` must be unset, and `v_scale` must be
  absent because V is a view of K.
- `LATENT` rejects packed INT4 in this implementation.
- FP8 is available when ORT is built with `onnxruntime_USE_FP8_KV_CACHE`; no additional runtime
  architecture gate is required for the conversion path used by this operator.
- `PER_CHANNEL` scale shape must be exactly `(kv_num_heads, 1, head_size)` for both K and V. There
  is no `v_head_size`-shaped scale: `v_scale` only exists alongside a `value_cache`, i.e. in
  `"SEPARATE"` mode, where `effective_v_head_size == head_size`.

> **Implementation note (P3, implemented).** Delivered: `int8` and `float8e4m3fn` caches with
> `PER_TENSOR` / `PER_CHANNEL` granularity, independently selectable for K and V, via
> `PagedAttention<T, T_CACHE>` registered for `{MLFloat16, BFloat16} × {int8_t, Float8E4M3FN}` in
> addition to the unquantized pairs. Deviations from the text above:
>
> - **Both §8.5 read paths are implemented.** Multi-token steps normally use
>   `GatherAndExpandPagedKVCache` to dequantize while gathering, and the Flash varlen path uses the
>   gathered grouped layout. A metadata-bounded speculative step of 2–8 query tokens (2–16 for the
>   BF16-query / INT8-cache H128 group-16 specialization and the GQA kernel below) uses paged XQA
>   directly: H256 supports causal and non-causal attention at `group_size = 6` with matching native
>   FP16/BF16 query and cache types, FP16 query/output with an INT8/FP8 cache, or FP16 query/output
>   with a `PER_CHANNEL` INT4 cache, plus BF16 query/output with an INT8 cache at
>   `group_size ∈ {6, 16}`; causal H128 supports FP16/BF16 query/output with an INT8 cache and
>   BF16 query/output with a `PER_CHANNEL` INT4 cache at `group_size = 6`, plus BF16 query/output
>   with an INT8 cache at `group_size = 16`.
>   Quantized `PER_CHANNEL` K scales reach XQA when scale folding is enabled. INT4 with `PER_TENSOR`
>   scales, unsupported BF16-query INT4 head sizes, and disabled per-channel folding use portable paged decode for
>   metadata-bounded speculative steps. Non-causal H128 multi-token steps use a portable or gathered
>   backend. Single-token decode reads and
>   dequantizes the cache in place through XQA when eligible or `PagedDecodeSplitKV` otherwise.
> - **Split-KV tensor-core GQA kernel** (`paged_gqa_decode.cu`, debug name `GQA_TC_DECODE`): BF16
>   query/output, an INT8 or packed `PER_CHANNEL` INT4 cache, head size 128, a 16-row query group per
>   KV head (group 8 or 16), `PER_CHANNEL` K (folded into Q) and V scales, block sizes that are
>   multiples of 32, no softcap or sinks. It replaces XQA inside the XQA decode path for
>   single-token decode and causal speculative verification of up to 16 query tokens, and also serves
>   steps that have no XQA kernel (INT4 at group 16, INT8 blocks that are not a multiple of 128,
>   group-8 verification). Grid (splits, KV heads, query tokens): each 4-warp CTA scores keys with
>   BF16 `mma.sync` (Q and K dimensions permuted so K fragments load straight from global memory) and
>   sums values with FP16 `mma.sync` (converted into shared memory, read with `ldmatrix.trans`). Both
>   formats hold every INT8 / INT4 code exactly, and Q is only multiplied by a power of two, so no
>   query value is flushed or saturated, whatever the K scale: that factor takes the exponent of a
>   scalar scale below one from the FP32 sums of Q times the codes, which would otherwise overflow
>   for large Q although the scaled scores are finite. The split count depends only on static shapes,
>   so CUDA graphs replay it while the context grows, and a combine kernel applies the V scale and the
>   output gate with the rounding of `PagedVScaleOutputGateKernel`. `ORT_PAGED_GQA_DECODE=0` keeps
>   XQA. On H200 (Muse Glimmer 1.5, INT8 cache, 52 layers) single-stream decode goes from 150.5 to
>   160.8 tok/s against XQA, and from 137.7 to 149.7 tok/s after a 32K-token prompt.
>   On SM 9.0, multi-token steps of global INT8 layers at group 16 take a `wgmma` split kernel
>   (`paged_gqa_verify_sm90.cu`) once the block table holds `ORT_PAGED_GQA_WGMMA_MIN_KV` tokens
>   (default 6144, `-1` turns it off): its blocks share each converted key and value tile between four
>   query tokens, with the same operand formats. The debug line shows the kernel as `GqaMma=wgmma`,
>   `mma.sync`, or `mma.sync-only` for a build without it.
> - **Buffer alignment:** the GQA kernel and XQA access Q and the quantized cache 16 bytes at a time.
>   With an I/O-bound cache that does not start at a multiple of 16 bytes, or such a `query` that no
>   earlier stage copies (separate Q/K/V, no QK-norm or rotary, `PER_TENSOR` K scale), the step takes
>   `PagedDecodeSplitKV`, which reads single elements where the address requires it.
> - **Tree speculative verification (`tree_parent_ids`) provider limits:** `tree_parent_ids` is
>   supported on CUDA only (both `PagedXqaSpecDec` for eligible geometries when XQA is enabled and
>   `PagedDecodeSplitKV` portable paged decode otherwise) up to 32 tokens per tree sequence; it is
>   rejected on the relative-bias path (`rel_query != nullptr`), with sliding-window XQA
>   (`local_window_size > 0` falls back to portable paged decode), and whenever `max_query_len > 32`.
>   For each non-empty sequence, local index 0 equal to `-2` selects standard linear masking (all
>   entries in that sequence must be `-2`); otherwise every local index `t` must satisfy
>   `-1 <= tree_parent_ids[t] < t` (strict topological order). A tree row attends to its ancestors and
>   takes the rotary position `past + depth`, but its K/V is stored at its row's slot `past + t`; the
>   caller lays an accepted path out as a chain afterwards. A sliding window ends at that logical
>   position: it keeps the row and its nearest `local_window_size - 1` ancestors, then cached tokens.
>   The split-KV GQA decode kernel also serves tree steps of 2–16 tokens per sequence (BF16 query,
>   INT8 or packed INT4 `PER_CHANNEL` cache, causal, with `attention_metadata`), sliding-window layers
>   included: each CTA loads the request's parents once and walks the ancestors with warp shuffles.
>   Which backends a step takes is decided from shapes alone, so a CUDA graph captured on a linear step
>   serves tree steps too: with `attention_metadata`, a query bound of 1 selects the backends of a
>   step without `tree_parent_ids` (a lone token attends as a linear decode token), and a query bound
>   of 2–32 keeps the tree-capable backends whatever the values (they serve `-2` rows too). For other
>   steps (no metadata, or a larger query bound such as a prefill through a tree-capable graph), an
>   eager run in which every sequence is `-2` is treated as if `tree_parent_ids` were omitted, so the
>   regular backends (including FlashAttention) stay eligible and the 32-token tree limit does not
>   apply. The values are validated in every case, also for a single token, whose parent can only be
>   `-1` or `-2`: an eager run reads them back and returns an error before writing the KV cache for a
>   malformed tree. CUDA graph replay skips the host check because each speculative step replays
>   the captured graph with a new draft tree, so the kernels classify each sequence on device instead
>   (one extra launch before the prologue and one after attention per layer): a malformed sequence gets
>   NaN in its output rows and its K/V is not written to the cache. A session that sets
>   `session.paged_attention.skip_input_sanitizer` vouches for `tree_parent_ids` too and skips both
>   checks for query bounds of 1–32; the tree kernels bound every ancestor walk, so a malformed tree
>   stays memory-safe.
>   Non-tree speculative width limits remain separate: 2–8 for XQA speculative decode and 2–16 for
>   portable speculative decode.
> - Because a quantized cache never reaches Flash's *paged* kernel, the `block_size` tiling
>   constraint of §18.1 does not apply to it; Flash eligibility skips that check when the cache is
>   quantized. Any power-of-two `block_size >= 16` works with a quantized cache on either backend.
> - **INT4 extension:** `uint8` packed caches are read in place by the portable decode/gather paths
>   and, with `PER_CHANNEL` K/V scales and `group_size = 6`, by dedicated XQA decode and
>   speculative-decode kernels for FP16 H256 and BF16 H128 query/output. `PER_TENSOR` scales
>   and unsupported dtype/head combinations use the portable paths. No per-token scales are
>   consumed by these XQA specializations.
> - **No architecture gate for portable FP8 decode.** `Float8E4M3FN`'s converting constructor uses
>   `__nv_cvt_float_to_fp8`, which is available on every architecture ORT builds for from CUDA 11.8
>   onward. FP8 remains gated at *build* time by `onnxruntime_USE_FP8_KV_CACHE`.
> - Parity tests compare the updated cache at one quantization step of slack. Rotary and RMSNorm are
>   computed ~1 fp16 ULP differently on the host, which is enough to move a value across a rounding
>   boundary and flip the stored code by one LSB.

> **Paged decode kernels.** Quantized decode uses XQA directly on the paged cache when the query has
> one token per sequence, `head_size ∈ {64, 128, 256}`, `group_size ∈ {4, 6, 8, 16, 32}`, no softcap,
> a block size divisible by 128, and an INT8/FP8 cache with `PER_TENSOR` or `PER_CHANNEL` K scales.
> Separate speculative XQA specializations cover matching native FP16/BF16 query and cache
> types, FP16 query/output with an INT8/FP8 cache, FP16 query/output with a `PER_CHANNEL` INT4
> cache when scale folding is enabled (all at `head_size = 256, group_size = 6`), and BF16
> query/output with an INT8 cache at `head_size = 256, group_size ∈ {6, 16}` when
> `attention_metadata` bounds the longest query to 2–8 tokens. Additional causal H128 specializations
> cover FP16/BF16 query/output with an INT8 cache and BF16 query/output with a `PER_CHANNEL` INT4
> cache at `group_size = 6`, and BF16 query/output with an INT8 cache at `group_size = 16` (32 query /
> 2 KV heads, e.g. Muse Glimmer). BF16 H128 INT4 also has a single-token decode specialization. These kernels
> write packed token-major output and support ragged batches. A
> native FP16-cache specialization additionally covers `head_size = 256, group_size = 6`, the
> Qwen3.8 full-attention geometry, when `attention_metadata` proves one-token-per-sequence decode
> without a host readback. The CUDA image selected at runtime must contain compatible XQA device code
> generated for SM80 or newer; INT8 and native FP16/BF16 XQA require an SM80-or-newer GPU and FP8 XQA
> requires SM89 or SM90+. Quantized-cache XQA is enabled by default. Native FP16/BF16-cache XQA is
> disabled by default because it has not shown a consistent advantage over FlashAttention; set
> `ORT_ENABLE_XQA_NATIVE_KV=1` to opt in. Setting `ORT_ENABLE_XQA=0` disables all XQA. When Flash is eligible, the operator restores paged Flash
> Attention for a native FP16/BF16 cache when a ragged step is not one-token-per-sequence, the selected
> image has no compatible XQA kernel, or its dynamic shared-memory requirement exceeds the device
> limit. Other quantized configurations use `PagedDecodeSplitKV` and `PagedDecodeReduce` from
> `paged_attention_impl.cu`. Their grid-Y dimension is the aggregate query-token count, so paged
> decode is eligible only when that count fits the device's grid-Y limit (65,535). Larger batches
> use a gather-based backend when available, including metadata-bounded INT4 speculative steps.
>
> - **Portable scale folding uses FP32 intermediates and is granularity-agnostic.** K folds into Q at load time
>   (`q_sh[c] = float(q[c]) * GetCacheScale(k_scale, kv_head * head_size + c, k_per_channel)`), so
>   `PER_TENSOR` is just the `per_channel == false` branch of the same expression rather than a
>   separate "fold into the softmax scale" path. V folds into the epilogue: `v_scale_c` does not
>   depend on the KV position, so it factors out of the accumulation entirely and never enters the
>   softmax denominator.
> - The kernel reads pages in place at their stored width, so a decode step touches the KV cache once
>   at `int8`/`fp8` bandwidth instead of gathering and dequantizing the whole live context.
> - **`PER_CHANNEL` K scales are folded into Q for XQA, normalized by a power of two.** XQA takes a
>   single scalar K scale, so the channel scale is folded into the query. Storing that product in
>   fp16 would saturate on a large scale, and a zero cache code would then turn the infinity into a
>   `NaN`. `PagedScaleNormalizerKernel` reduces the table to the power of two just above
>   `max|k_scale|`; the fold divides by it and XQA multiplies it back into `qkScale` once per CTA,
>   outside the K/V loop. A power of two is used rather than `max|k_scale|` itself so that both the
>   division and the reapplication are exact, and every normalized scale lands in `(0, 1]` so the
>   fold cannot overflow for any finite table. The reduction is a single block on the compute
>   stream, so the path stays CUDA-graph capturable and re-reads the table on every replay.
> - **Limit of the fold, and how to opt out.** fp16 spans about 40 binades, and an overflow-free
>   normalizer must be at least `max|k_scale|`, so channels more than **24 binades** below the
>   largest flush to zero in the folded query. Calibrated tables sit far inside that budget — across
>   the 128 per-(head, side) tables of a Qwen3.8-27B INT4 export the widest spans 4.9 binades — and
>   MMLU-Pro over 800 questions puts the INT4 per-channel cache within noise of an INT8 cache. A
>   table that does span more than the fold can hold should set `ORT_ENABLE_XQA_PER_CHANNEL_KV=0`,
>   which routes `PER_CHANNEL` K decode and metadata-bounded speculative decode to the portable FP32
>   kernel at the cost of XQA's tensor-core acceleration. `PER_TENSOR` K is unaffected either way.
> - `softcap` matches FlashAttention bit-for-bit: `softcap * tanh(qk_raw * scale / softcap)`, which is
>   what `flash_api.cc` produces from `params.softcap = softmax_scale / softcap` and
>   `params.scale_softmax = softcap`.
> - The attention sink enters as one extra `exp(sink - m_final)` term in the final denominator, which
>   is algebraically identical to §6.2's `factor = 1 / (1 + exp(sink - lse))` epilogue but does not
>   need FlashAttention's log-sum-exp output. §6.3's MEA restriction therefore applies only to MEA.
> - Sliding window uses the token's own causal position `q_pos = kv_len - 1`, admitting
>   `t ∈ [kv_len - local_window_size, kv_len)`, matching Flash's `window_size_left = local_window_size - 1`.
> - **Backend gating.** The kernel is selected by the static shape test of §4.7
>   (`token_count <= batch_size`) when the cache is quantized, FlashAttention is unavailable, or
>   the opted-in, metadata-proven native FP16 H256/group-6 XQA specialization is eligible. Other unquantized
>   FlashAttention-eligible shapes keep using FlashAttention. `sdpa_kernel = 512`
>   (`AttentionBackend::DECODER_ATTENTION`) forces the portable paged-decode path, which is how that
>   unquantized fallback is tested.
>   The shape test is a heuristic: one CTA owns one **global query token**, resolves its sequence and
>   in-sequence position from `cumulative_seqlens_q` on device, and masks against
>   `past_seqlens[b] + q_index + 1`, so the kernel is correct for arbitrary ragged input (including
>   full prefill) and a wrong heuristic only costs speed. That is what removes the D→H sync.
> - **Multi-token XQA gating.** The speculative H256 XQA specializations (`group_size = 6`, plus
>   `group_size ∈ {6, 16}` for BF16-query/INT8-cache), as well as the causal
>   FP16/BF16-query INT8-cache and BF16-query INT4-cache H128/group-6 specializations and the BF16-query INT8-cache
>   H128/group-16 specialization, are gated on the `attention_metadata` query
>   bound being in `[2, 8]`, *not* on `token_count <= batch_size`: a zero-heavy ragged step can
>   satisfy the aggregate test while still carrying a multi-token
>   sequence, and a step with more tokens than sequences is equally valid. Nothing about the gate is
>   specific to speculative verification -- any short multi-token query shape (a prefill chunk tail,
>   for instance) takes the same path. The packed mask supplies bottom-right causality for causal
>   attention and a rectangular span for non-causal H256 attention. Query bounds of 1 keep the
>   single-token kernel and bounds above 8 fall back to the
>   ragged backends. Local windows and attention sinks are supported on this path: rows are
>   flattened `(query token, query head)` pairs, so the window is derived from each row's own query
>   position and the sink from its own head.
> - Split-KV: `ComputePagedDecodeSplits` splits the KV range across up to 32 CTAs only when
>   `token_count * num_heads` would leave the device under-occupied. `max_kv_len` may be an upper
>   bound. FlashAttention keeps the replay-wide split count and workspaces fixed while partitioning
>   each varlen sequence from its live device length, so loose upper bounds do not concentrate useful
>   tiles in the first split. It splits one-token-per-sequence decode steps and single-sequence steps
>   of up to 64 query tokens (one split-kernel row block, e.g. a speculative drafter block). The split
>   heuristic counts two split-kernel CTAs per SM, as upstream FlashAttention does (a 32-head drafter
>   block takes 8 splits, not 4). With a
>   local window, the split heuristic and lower-bound check use at most `local_window_size +
>   max_query_len` keys, and the kernel partitions only the tiles from the window's left edge on.
>   For a single sequence the combine kernel writes only its live query rows (`cumulative_seqlens_q[1]`).
>   It computes each row's validity once and keeps up to 8 splits' partial outputs in flight.
>   Empty splits publish `(max = -FLT_MAX, denom = 0)` and the reduce kernel
>   skips them, so their accumulator slice is never read.
> - The `FlashAttention` / `EfficientAttention` prologue (packed-QKV unpack, fused QK-Norm + rotary,
>   `ReshapeAndCache`) was factored into a shared `PrepareQueryAndCache`, which the decode backend
>   reuses. It lives outside the `USE_FLASH_ATTENTION` / `USE_MEMORY_EFFICIENT_ATTENTION` guards
>   because the decode backend needs neither.
> - **Still deferred from P5:** the fused MLA decode backend (§12.7).

### 8.8 Packed INT4 tests

Operator tests are in `onnxruntime/test/python/transformers/test_paged_attention_int4.py`, covering
FP16/BF16, packed/derived writes, skipped slots, exact nibble encoding, zero padding,
prefill/decode/speculative attention, a 65,536-token batch exceeding the portable grid-Y limit,
INT4 norm/RoPE cache-write ordering, and negative contracts.
XQA decode, speculative decode, and CUDA-graph replay tests assert native dispatch telemetry as
well as numerical parity, so a portable fallback cannot silently pass as XQA coverage. INT8 and
FP8 regression cases and extreme scale saturation are also covered. GPU operator tests skip when
INT4 CUDA kernels are not built; XQA-specific tests additionally require an SM80-or-newer GPU and
a compatible XQA image with sufficient shared memory. CPU-only helper tests verify telemetry
capture and rejection of silent fallback independently of CUDA availability.

BF16 H128/GQA6 coverage matches the two rc14 engines (`num_heads=48`, `kv_num_heads=8`). It checks
INT8 and packed INT4 cache parity and exact cache writes for 1-8 query tokens, ragged and inactive
requests, 512-token local windows, attention sinks, 8K/32K/128K contexts, and CUDA-graph replay.
Dispatch assertions require `SdpaKernel=XQA`; explicit tests retain the opt-out, unsupported scale,
query-bound-above-eight, and non-causal H128 fallbacks. INT4 XQA requires static `PER_CHANNEL`
scales for both K and V; INT8 supports `PER_TENSOR` and `PER_CHANNEL` scales. Per-token scale-cache
schemes do not select these static-scale XQA specializations.

Enabling this kernel support does not quantize an existing model package. A quantized target must
be exported with the corresponding cache type, attributes, and calibrated static scales; its
floating-point activations and DFlash2 drafter cache can remain BF16. The RC target has H128/GQA6,
while non-causal H128 drafter requests retain their existing fallback. Quantized-cache application
quality and speculative acceptance must be validated separately from operator parity; lossy KV
quantization does not guarantee identical tokens to a BF16-cache baseline.

### 8.9 Window-aware INT8 prefill

For causal FlashAttention prefill with FP16/BF16 queries, an INT8 cache, a positive local window,
and CPU metadata bounding more than eight query tokens, the gather kernel skips prefix tiles
outside the window. This supports the available head geometries and scale granularities and
at most 65,535 sequences. It is selected automatically when eligible. Dispatch telemetry identifies
it as `SdpaKernel=FLASH_ATTENTION_PAGED_INT8`.

The first gathered position is the earliest key visible to any query in the sequence, rounded
down to a multiple of 256 tokens, which covers every regular FlashAttention kernel's `kBlockN` (a
compile-time assertion ties the two) and the 128-row key tiles of the cuDNN prefill (§8.13), so
skipped scratch rows cannot be read as masked but uninitialized V values. The gather still writes to the original dense
offsets and retains the original sequence lengths. FlashAttention indexing, masking, reduction
order, cache writes, and the local-window attribute are unchanged. This is a gather-work
optimization, not a fused quantized page loader: dense staging allocation is unchanged, and
global attention and unsupported configurations retain their existing paths. XQA decode and
one-to-eight-token speculative verification dispatch are unchanged.

Tests require exact outputs and cache bytes against the full-prefix reference path, in addition to observed
dispatch. Coverage includes FP16/BF16, ragged and inactive sequences, packed QKV, 16/32-token
pages, attention sinks, missing pages, long contexts, extreme per-channel scales, graph replay,
and the global/non-causal/unsupported-shape fallbacks.

### 8.10 Vectorized INT8 prefill gather

For FP16/BF16 Flash prefill with INT8 caches, head size divisible by eight, a query-length bound
above eight, and at most 65,535 sequences, the gather processes eight adjacent channels per
thread. Both K and V cache pointers must be 8-byte aligned; either unaligned pointer selects
the scalar fallback. Both per-tensor and per-channel scales are supported. Aligned 64-bit INT8 loads and 128-bit
FP16/BF16 stores amortize page indexing; grid.y selects the sequence without a per-element
batch search. Launch sizes use a per-sequence KV bound rather than multiplying each row by the
aggregate batch length. The original H128/eight-KV-head specialization is retained; other geometries
use a runtime-sized vector path. Both local and global layers use vectorization automatically when eligible,
independently of the window-skipping eligibility in section 8.9.

Dense offsets, dequantization arithmetic, missing-page zeros, cache writes, attention masking,
and FlashAttention dispatch and reductions are unchanged. Unsupported configurations and
one-to-eight-token decode/verification retain their prior paths. Numerical-reference and exact
cache-byte tests cover FP16/BF16, global/local windows, ragged and inactive sequences,
packed QKV, small pages, skipped writes, missing pages, sinks, and extreme per-channel scales.
The quantized suite also exercises graph replay and existing fallback boundaries.

RC14 H200 prefill-only profiles at 128K reduce target gather time from about 3.01 s to 0.71 s.
Unprofiled five-request medians improve by about 2.1-2.2 s, with exact 512-token A/B outputs
and speculative counters. This remains a staging optimization, not fused quantized attention:
global layers still gather each growing prefix, dense workspace remains prefix-sized, and
dense Flash kernels differ from the native-cache paged kernels. It reduces but does not
eliminate the BF16 TTFT gap. Lossy-cache application quality requires separate qualification.

### 8.11 Architecture-qualified INT8 prefill tiling

Causal FP16/BF16 Flash prefill with INT8 caches, H128, eight KV heads, GQA6,
static `PER_CHANNEL` K/V scales, a query-length bound above eight, zero softcap, and at most
65,535 sequences uses a 64-query-row regular Flash tile instead of 128 rows on SM90 and SM121.
SM90 retains the H200-tuned path; SM121 retains the RTX Spark tuning introduced from `ef4575a`
onward. Other architectures use their existing tuned FlashAttention selection. The tile64 key tile
is 64 tokens. This requires
the vector gather from section 8.10 and is selected automatically when eligible. Decode, native caches,
and unsupported configurations retain their existing dispatch. Both global and causal local
layers use the 64-query tile on these selected architectures; local masking and the 64-token
gather-skip alignment are unchanged. The FP16 and BF16 entry points live in their respective dtype TUs.

This is not a universal exact-order claim: sm86/sm89 local-window defaults use a 32-token key tile,
so forcing a 64-token tile there would change the online-softmax order. Those architectures are
not opted into tile64. H200 operator/full-model parity and Spark tuning are separate evidence;
execution on H200 does not establish SM121 numerical or performance qualification.
A single-split split-KV-family experiment changed tokens and was rejected. The retained regular-Flash
variant requires numerical/operator coverage and full-model token and speculative-counter checks;
it does not change KV quantization or masks.

### 8.12 Session options and GenAI configuration

The following CUDA session entries override their corresponding environment variables. Values are
resolved once when each kernel is constructed; changing them requires a new session. Boolean session entries
accept only the strings `"0"` and `"1"`. Compatibility tolerances accept finite numbers in `[1, 65536]`.
Invalid values fail session initialization rather than silently selecting a different path.

| Session entry | Environment fallback | Default |
|---|---|---|
| `ep.cuda.qmoe_int3_grouped_prefill` | `ORT_ENABLE_QMOE_INT3_GROUPED_PREFILL` | `"0"` |
| `ep.cuda.qmoe_int3_tc_compatibility` | `ORT_ENABLE_QMOE_INT3_TC_COMPATIBILITY` | `"0"` |
| `ep.cuda.qmoe_int3_tc_compatibility_ulps` (experimental) | `ORT_QMOE_INT3_TC_COMPATIBILITY_ULPS` | `"64"` |
| `ep.cuda.qmoe_int3_tc_compatibility_fc2_ulps` (experimental) | `ORT_QMOE_INT3_TC_COMPATIBILITY_FC2_ULPS` | resolved primary tolerance |
| `ep.cuda.qmoe_int3_tc_compatibility_verify` (experimental) | `ORT_QMOE_INT3_TC_COMPATIBILITY_VERIFY` | `"0"` |
| `ep.cuda.qmoe_disable_int3_tensorcore_prefill` | `ORT_DISABLE_INT3_TENSORCORE_PREFILL` | `"0"` |
| `ep.cuda.paged_attention_enable_xqa` | `ORT_ENABLE_XQA` | `"1"` |
| `ep.cuda.paged_attention_enable_xqa_native_kv` | `ORT_ENABLE_XQA_NATIVE_KV` | `"0"` |
| `ep.cuda.paged_attention_int8_prefill` (§8.14) | `ORT_PAGED_ATTENTION_INT8_PREFILL` | `"0"` |

For GenAI, merge these entries directly into `model.decoder.session_options` in `genai_config.json`,
and into `model.dflash2.session_options` for an explicitly configured draft session, not into
`provider_options`. No GenAI-specific parser change is required. Window-aware gather,
vectorized gather, and architecture-qualified prefill tiling are automatic and have no public session or
environment switches. The QMoE INT3 grouped/compatibility path remains opt-in.
Both compatibility tolerances have defaults, and verification is diagnostic and normally stays
disabled. This fragment enables the eligible QMoE INT3 grouped/compatibility path:

```json
{
  "model": {
    "decoder": {
      "session_options": {
        "ep.cuda.qmoe_int3_grouped_prefill": "1",
        "ep.cuda.qmoe_int3_tc_compatibility": "1",
        "ep.cuda.qmoe_int3_tc_compatibility_ulps": "1.5",
        "ep.cuda.qmoe_int3_tc_compatibility_fc2_ulps": "4",
        "ep.cuda.qmoe_int3_tc_compatibility_verify": "0",
        "ep.cuda.qmoe_disable_int3_tensorcore_prefill": "1",
        "ep.cuda.paged_attention_enable_xqa": "1",
        "ep.cuda.paged_attention_enable_xqa_native_kv": "0"
      }
    }
  }
}
```

These entries require an ORT build containing the controls. They do not bypass dtype/shape/provider
eligibility or enable quantization in an existing model. Grouped QMoE compatibility remains opt-in
and requires separate application-quality and performance validation.
The `ep.cuda.paged_attention_*` entries apply only to PagedAttention, not GroupQueryAttention.
Native-cache XQA requires the main XQA switch to be enabled; setting either switch explicitly
overrides its environment fallback even if another model in the same process uses a different value.
For backward compatibility, the two XQA environment fallbacks still accept nonzero integers as
enabled, matching GroupQueryAttention; their explicit session entries remain strict `"0"`/`"1"`.

The three compatibility numeric/verification overrides are internal experimental QMoE diagnostics,
not permanent public session-key declarations. Per-model overrides remain available to retain the
existing calibrated H200 and Spark package presets without process-wide environment mutation.
Compatibility repair is best-effort: its error bound depends on the GPU accumulation behavior and
does not guarantee canonical bit parity on every architecture. Verification must report `missed=0`
for the tested workload; it is diagnostic and normally disabled. The bound adds an absolute-value
MMA, and repair also has workspace-clear and fixed-grid launch costs even when nothing is repaired.
SM80/SM86/SM89/SM90/SM120/SM121 require separate device-level qualification; results on one do not
establish the bound on another. The opt-in compact grouped-workspace policy does not widen legacy
offload dispatch: default callers retain the previous FC2 float-workspace eligibility boundary.

### 8.13 cuDNN SDPA prefill

On SM 9.x, a causal prefill step of one sequence with at least 1024 query tokens over a quantized
cache runs cuDNN SDPA over the dense staging buffers of §8.9 instead of FlashAttention (FP16/BF16,
no softcap, attention sink or `tree_parent_ids`; cuDNN 9.6 or later, not 9.10.x). On H200 it is
2.0-2.6x faster than FlashAttention in isolation, and it cut the attention of a 32K-token Muse
Glimmer prefill (8K-token chunks, 13 global and 39 sliding-window layers) from 604 to 318 ms.
Dispatch telemetry reports `SdpaKernel=CUDNN_FLASH_ATTENTION`. `ORT_PAGED_CUDNN_PREFILL=0`,
`ORT_ENABLE_CUDNN_FLASH_ATTENTION=0` or an explicit `sdpa_kernel` selection keeps FlashAttention.

Building a cuDNN graph takes about 30 ms per shape (about 0.4 s for the first of each kernel
variant), so a graph is built for capacities and reused: one key capacity (1M keys; it does not
affect the speed) and a few query capacities. A thread-local cache keeps one graph per (query
capacity, key capacity, window); a shape cuDNN cannot plan is remembered and runs FlashAttention,
and a step captured into a CUDA graph takes the route only with a cached graph. The causal mask
aligns to the bottom-right of the actual lengths, which reach the graph in one of two ways:

- **Padding masks** (sliding-window layers, captured steps, cuDNN before 9.26, or
  `ORT_PAGED_CUDNN_PREFILL=2`): a device pair `{s_q, s_kv}` carries the lengths.
  `local_window_size` maps to the band's left bound (each query keeps its last `local_window_size`
  keys, FlashAttention's `window_size_left = local_window_size - 1`).
- **Actual shapes** (full-attention layers of eager steps): the padding mask costs full attention
  6-9%, so its graph has none and takes the actual shapes at execution (cuDNN override shapes). The
  output is bitwise identical to that of a graph built for the actual shape. The host needs the exact
  lengths for this, and the bounds in `attention_metadata` must never enter a mask (§4.7), so the op
  copies the sequence lengths to the host ahead of the QK prologue and waits for them only after
  launching the prologue and the staging gather, which keep the GPU busy meanwhile. cuDNN before 9.21
  cannot execute such a graph, and with a sliding window it gives wrong results.

Full attention computes the padded query rows as well, so its query capacity is the next multiple
of 1024 (of 1/8 of the next power of two past 8192). Sliding-window layers barely depend on it and
round up to a power of two, or to a multiple of 8192 past that.

The capacities set a memory contract. The prologue writes Q straight into a
`[q_capacity, num_heads, head_size]` buffer. Attention goes to the op's output when the step fills
the capacity and the output is 16-byte aligned (cuDNN returns wrong values otherwise), else to a
padded output buffer that is copied back. FlashAttention would fault on a Q or an output that is not
16-byte aligned, so the op stages those for it, too. The staging rows from `s_kv` up
to the next multiple of 256 are zeroed: cuDNN reads whole 128-row key tiles, and a NaN in a masked
row would still reach the output through a zero probability. The window-aware gather starts at a
multiple of 256 keys for the same reason.

Unmapped pages follow the gather-path invariant of §9.3.3. Pages below the window of every query
token may be `-1`: the band masks their rows. A page inside a window, which for full attention is any
page below the sequence length, must be mapped. Its gathered rows would be zeros, and a zero key has
logit 0 rather than being masked, so it takes probability away from the other keys. FlashAttention
over the same staging buffers behaves identically, so choosing cuDNN does not change the result.

`test_paged_attention_int4.py::test_bf16_cudnn_prefill` checks the dispatch and compares both
backends with the FP32 reference for full and windowed attention, both ways to pass the lengths, a
first chunk without cached context, key counts that are not multiples of the key tile, and
`attention_metadata` bounds that agree with each other but exceed the actual length.
`test_bf16_cudnn_prefill_unmapped_pages` unmaps every page below the window, and one inside it, and
`test_bf16_cudnn_prefill_unaligned_buffers` binds Q and the output at unaligned addresses. These
tests first observe whether the GPU, the cuDNN version and its graph planning support this route, and
expect FlashAttention if not; `ORT_TEST_REQUIRE_CUDNN_SDPA=1` makes that a failure on SM 9.x.
`test_bf16_prefill_without_cudnn` checks the fallback on every GPU.

### 8.14 INT8 tensor core prefill

The INT8 tensor cores of an RTX 5090 multiply at four times the rate of the BF16 ones. With
`ep.cuda.paged_attention_int8_prefill` = `1`, `paged_gqa_prefill.cu` runs causal prompts of one sequence
on them, straight from the paged cache: at least 65 tokens, BF16 queries, an INT8 cache with
per-channel scales, 16 query heads of 128 channels per KV head, block size a multiple of 128, no tree,
softcap or attention sink (sliding window and sigmoid `output_gate` are supported), SM 12.0 or 12.1,
with a kernel image compiled for SM 8.0 or newer. The decoder-attention backend must be enabled
(`ORT_DISABLE_DECODER_ATTENTION` and `sdpa_kernel` can disable it). Dispatch telemetry reports
`GqaMma=int8-prefill`.

- A block serves four consecutive tokens and one KV head, a warp the 16 query heads of a token. All
  warps read the same keys and values, which arrive in shared memory while the 128 keys before them
  are computed.
- Queries are rounded to INT8 with a scale per row. Keys and values are the codes of the cache: the
  scale of K is folded into Q, and that of V is applied to the result.
- The probabilities of 128 keys are rounded to 8 bits relative to their maximum, and a row is
  normalized by the sum of the rounded ones. The maximum, the sums and the result are kept in FP32
  between units. A unit is skipped only when its weight is zero for every row of the warp.

Original RTX 5090 measurements: 4096 tokens of one global layer over 64K keys took 10.2 ms
(210 T multiply-adds per second). Prompts of Muse Glimmer 1.5 30B with the option off and on:

| Package | 32K tokens | 100K tokens |
|---|---:|---:|
| NVFP4 | 2.69 -> 2.34 s | 12.2 -> 9.1 s |
| INT4 | 3.91 -> 3.57 s | 16.0 -> 12.9 s |

KL divergence from the BF16 model on 316K tokens: 0.0495 -> 0.0497 for replies after such a prompt,
0.0767 -> 0.0768 when the replies themselves are fed as a prompt. The option is off by default because
the result is not that of the BF16 kernels. `PagedAttention.Cuda_GqaInt8Prefill` compares it with an
FP32 reference. `PagedAttention.Cuda_GqaInt8PrefillDispatch` checks option precedence and fallback
guards; `PagedAttention.Cuda_GqaInt8PrefillInvalidOption` checks option validation.

## 9. Feature: Sliding Window Attention

### 9.1 State

`local_window_size` is already an attribute and is already passed to Flash varlen as
`local_window_size - 1` (Flash's `window_size_left` excludes the current token; ORT's convention
includes it) and to the MEA params. Required by **Mistral, Gemma 2/3, Phi-3, GPT-OSS** (which
alternates full and sliding layers).

### 9.2 Work items

1. **Convention verification.** Assert that PagedAttention's window semantics match GQA's exactly —
   "the window includes the new token and only extends to the left". Add a direct GQA↔PagedAttention
   parity test at several window sizes, including `window >= context` (must equal full attention) and
   `window == 1`.
2. **Block-table pruning.** With a window of $W$ and context length $L_b$ for sequence $b$, all KV
   blocks whose highest position is below $L_b - W$ are unreachable. The read path should start at

   ```
   first_block = max(0, (L_b - W) / block_size)
   ```

   and only walk `block_table[b][first_block ...]`. For a 128K context with a 4K window this reduces
   both the gather volume and the number of block-table indirections by ~30×. This is the single
   largest win available for long-context sliding-window models and is *only* expressible in the
   paged layout.
3. **Freeing pruned blocks is a runtime concern**, not a kernel concern; the kernel must tolerate a
   `block_table` whose leading entries are stale or `-1`. Define `-1` in `block_table` as "block not
   mapped, treat as masked out", consistent with `slot_mapping`'s `-1`.
4. **Composition with `head_sink`.** GPT-OSS uses sinks *and* sliding windows in the same layer. The
   LSE epilogue in [§6](#6-feature-attention-sink-head_sink) composes trivially
   because Flash's LSE already reflects the window mask.
5. **Composition with `softcap`.** Both are already handled inside Flash varlen; add a combined test.

### 9.3 Bounded-capacity (rolling) sliding-window cache

§9.2 is about not *reading* out-of-window KV. This sub-section is about not *storing* it: when
`local_window_size = W > 0`, a sequence of context length $L$ only ever needs $O(W)$ cached tokens,
not $O(L)$. For a 128K context with a 4K window that is a ~32× reduction in KV memory, which is what
decides how many sequences fit on the device.

**Yes — it is expressed through `slot_mapping`, but not through `slot_mapping` alone.** The
capability splits exactly along the write/read line of [§5](#5-feature-slot_mapping):

| Concern | Mechanism | Owner |
|---|---|---|
| Reuse a physical block for a later token | `slot_mapping` (§5) — the *write* path | Runtime / scheduler |
| Stop reading an evicted block | `block_table[b][i] = -1` — the *read* path | Runtime / scheduler |
| Not attending out-of-window positions | `local_window_size` mask inside the backend | Kernel |
| Not *fetching* out-of-window blocks | window-clamped block walk (§9.2 item 2) | Kernel |

The derived slot resolver cannot do this: it computes
`slot = block_table[b][position / block_size] * block_size + position % block_size`, so a block is
implicitly owned by one absolute position range forever and the allocation grows with $L$. An
explicit `slot_mapping` lets the same physical block be rewritten by a token $W$ positions later,
which is the whole trick.

#### 9.3.1 Invariant: the block table stays indexed by absolute position

`block_table[b][i]` must keep meaning "the block holding positions
`[i * block_size, (i+1) * block_size)` of sequence `b`". Do **not** compact or shift the row so that
entry 0 becomes the window start. Every backend derives its mask from absolute positions —
FlashAttention from `seqlen_k` (`n_block_min` is computed from `actual_seqlen_k`), the paged decode
kernel from `kv_len - 1`, the latent kernel from `past_seqlens[b] + s` — and RoPE has already been
applied at the absolute position when the row was written. Rotating the row would silently decouple
position from mask and from RoPE phase.

So an evicting runtime presents a **sparse row**: entries below the window are `-1`, entries inside
it point into a small recycled pool. `-1` is defined as *"block not mapped — treat every position in
it as masked out"*, consistent with `slot_mapping`'s `-1`, and is already honoured by the slot
resolver, the gather kernel, the paged decode kernel and the latent kernel.

#### 9.3.2 Allocation policies

Let $N = \lceil W / \text{block\_size} \rceil + 1$. The `+1` absorbs the partially filled boundary
block, so the oldest still-in-window position is never evicted early.

1. **Ring buffer** (TRT-LLM's *cyclic* KV cache, vLLM's sliding-window allocator). The runtime holds
   $N$ blocks `ring[0 .. N-1]` per sequence and fills, for absolute position $p$ with
   $i = \lfloor p / \text{block\_size} \rfloor$:

   ```
   slot_mapping[t]    = ring[i % N] * block_size + (p % block_size)
   block_table[b][i]  = ring[i % N]                       // i inside the live range
   block_table[b][j]  = -1                                // j below the live range
   ```

   Steady-state KV memory per sequence is exactly `N * block_size` tokens, independent of $L$.
2. **Free-list eviction.** After a step, return every block whose highest position falls below the
   window start to the global allocator and write `-1` into its entry. Same asymptotic memory, more
   allocator traffic, but it interleaves with prefix caching and with layers that are *not* sliding
   (GPT-OSS alternates), which a per-sequence ring does not.

**Eviction condition.** The earliest query position a sequence will use in the current step is
$p_{\min} = \texttt{past\_seqlens}[b]$, and its window admits positions $\ge p_{\min} - W + 1$. So
after the step, blocks with

$$i < \left\lfloor \frac{\max(0,\ \texttt{past\_seqlens}[b] - W + 1)}{\text{block\_size}} \right\rfloor$$

are unreachable forever (query positions only move forward), and may be recycled. Eviction is
therefore a *post-step* runtime action; the kernel never frees anything.

#### 9.3.3 Backend obligations

| Backend | Behaviour on an out-of-window `-1` entry |
|---|---|
| Paged decode | `kv_begin = max(kv_begin, kv_len - W)` already skips the range; `block_id < 0` additionally forces `-FLT_MAX`. Safe. |
| Latent / MLA | `kv_begin = max(0, kv_end - W)`. Safe. |
| FlashAttention varlen (paged) | `n_block_min = max(0, (m_block * kBlockM + seqlen_k - seqlen_q - window_size_left) / kBlockN)` — out-of-window pages are never dereferenced. Requires `block_size % kBlockN == 0`, which is already a Flash *eligibility* condition (§13). Safe. |
| Gather path (MEA, FlashAttention or cuDNN over a quantized cache) | The gather **zero-fills** unmapped rows. A zero key yields logit $0$, not $-\infty$, so correctness relies on the backend's own window mask covering exactly the same positions. It does, because both derive from the same $W$ — but this makes the invariant below load-bearing. |

> **Invariant (load-bearing).** A `-1` entry must never overlap a position the mask admits. The
> runtime may only unmap blocks strictly below the window start. Violating it is silently wrong on
> the gather path (zeros contribute weight) rather than loudly wrong. Add a debug-build assertion in
> the gather kernel: `block_id >= 0 || pos < kv_len - W`.

#### 9.3.4 Follow-on kernel work this exposes

1. **Window-clamped gather.** `GatherAndExpandPagedKVCache` still materializes $L$ tokens of
   workspace even when only $W$ are readable. Starting the gather at
   `first_block = max(0, (L_b - W) / block_size)` shrinks both the workspace and the gather traffic
   to $O(W)$ — this is §9.2 item 2 applied to the gather path, and it is the difference between the
   quantized/MEA backends being $O(L)$ and $O(W)$ per step.
2. **Split-KV layout.** `ComputePagedDecodeSplits` lays splits out over the full `kv_len` and each
   CTA then clamps to `kv_len - W`, so with $W \ll L$ most CTAs launch only to exit immediately. The
   split range should be computed over the clamped interval `[max(0, kv_len - W), kv_len)`.
3. **No schema change is required.** The block-table *row* stays $O(L / \text{block\_size})$, but at
   4 bytes per `block_size` tokens versus `2 * kv_num_heads * head_size * sizeof(T)` bytes per token
   of KV, the row is ~0.01% of what it indexes — not worth a breaking change. Shrinking the row too
   would need a per-sequence window origin (a rotated block table plus a `kv_start_positions` input);
   that is listed with the other deferred contract changes in [§21](#21-deferred-breaking-contract).

#### 9.3.5 Validation

- Ring-buffer run (only $N$ blocks allocated per sequence, `slot_mapping` recycling them, leading
  `block_table` entries `-1`) must be **bit-identical** to a full-cache run with the same window, for
  every decode step past $L > W$.
- `W >= L` with recycling enabled must still equal full attention (nothing is ever evicted).
- Mixed batch: some sequences past the window, some not, in the same step.
- Composition: ring buffer × quantized cache (the gather path is the risky one) × `head_sink`.

## 10. Feature: `attention_bias`

### 10.1 GQA-compatible shape

GQA defines `attention_bias` as
`(batch_size or 1, num_heads or 1, sequence_length, total_sequence_length)`. PagedAttention keeps
the same rank, dimension roles, and independent batch/head broadcasting. Its packed ragged batch has
no single query or context length, so the two sequence dimensions use batch maxima:

```text
attention_bias : (batch_size or 1, num_heads or 1, query_length_capacity, context_length_capacity)
```

The last two dimensions are replay-wide capacities satisfying
`query_length_capacity >= max_b q_len_b` and
`context_length_capacity >= max_b (past_seqlens[b] + q_len_b)` for every step the node or captured
graph will serve. They may equal the exact maxima in an uncaptured run. The tensor may broadcast
across all sequences, all heads, or both, exactly as GQA does.

### 10.2 Design

Input 18, `attention_bias`, type `T`. For packed token `t` belonging to sequence `b`, let
`j = t - cumulative_sequence_length[b]` be its sequence-local query offset. Query head `h` and
logical KV position `k` use:

```text
attention_bias[b_or_0, h_or_0, j, k]
```

The first two indices select `0` when that dimension broadcasts. Entries with `j >= q_len_b` or
`k >= past_seqlens[b] + q_len_b` are padding and are ignored. This is the direct packed equivalent
of GQA's indexing contract; flattening batch and query into `(num_heads, token_count, ...)` is
rejected because it loses GQA's batch-broadcast dimension and prevents schema-level parity.

The bias capacities are host-visible shapes and therefore frozen during CUDA graph replay. Device
code must bounds-check `j` and `k` against them before reading the bias. An under-sized capacity is
a producer contract violation that may omit attention work, but it must not cause an out-of-bounds
read. This mirrors the trusted-bound rule for `attention_metadata` (§4.7).

- Rejected on the Flash varlen, paged-decode, and current MEA paths. Initially supported only on the
  unfused fallback, matching GQA. MEA may become eligible after its wrapper supports the rank-4
  batch/head broadcasting and ragged sequence-local row strides.
- Bias is applied after `scale` and before `softcap`, matching GQA.
- Emit an explicit `INVALID_ARGUMENT` when `attention_bias` is combined with a backend that cannot
  serve it, naming the backend and the reason.

### 10.3 No dedicated ALiBi input

Do not add `alibi_slopes` in this schema revision. GQA has no corresponding input, and the general
`attention_bias` contract already expresses ALiBi when an exporter is willing to materialize it.
A dedicated fused representation remains an additive future extension if a concrete model or
performance requirement justifies adding it to both attention operators.

## 11. Feature: `output_qk`

### 11.1 Design

- Attribute `qk_output`: `0` = no output (default), `1` = pre-softmax scores, `2` = post-softmax
  probabilities. Same encoding as GQA's `QKOutputType`.
- Output 3, `output_qk`, type `QK`, shape `(num_heads, token_count, max_context_len)`. `QK` is a
  separate type constraint (`float`, `float16`, `bfloat16`) so the score matrix can be emitted in
  `float32` regardless of the activation type, exactly as in GQA.
- Use cases: interpretability, speculative-decode scoring, kernel debugging and parity triage.

### 11.2 Constraints

- Supported on the **unfused / MEA** paths only. Fused Flash kernels never materialize the score
  matrix; requesting `output_qk` forces a fallback backend and is documented as such.
- Memory is `O(num_heads × token_count × max_context_len)` and can dwarf the KV cache itself.
  The op must reject configurations where the output tensor would exceed a configurable byte
  threshold rather than attempting the allocation.
- `qk_output != 0` with fewer than 4 outputs, or 4 outputs with `qk_output == 0`, is
  `INVALID_ARGUMENT`. Shape inference must only touch output 3 when `ctx.getNumOutputs() > 3`.

## 12. Feature: Multi-head Latent Attention (MLA)

### 12.1 What MLA is

DeepSeek-V2 / V3 / R1 replace the per-head K/V cache with a single low-rank **latent** vector per
token:

- `compressed_kv` of width `kv_lora_rank` (512 in V3), shared by all heads;
- `k_pe` of width `qk_rope_head_dim` (64), shared by all heads (MQA-style), carrying RoPE.

The cached footprint is `512 + 64 = 576` elements per token, against
`2 × num_heads × head_size = 2 × 128 × 128 = 32768` for a comparable MHA model — a ~57× reduction.
That reduction is the entire point of MLA, and it is a **paged-serving** feature: the win lands in
decode, where the KV cache dominates both capacity and bandwidth. MLA therefore belongs in
`PagedAttention` rather than in GQA.

MLA has two mathematically equivalent evaluation forms:

| Form | What attention sees as K/V | `head_size` | `v_head_size` | `kv_num_heads` | Used for |
|---|---|---|---|---|---|
| **Non-absorbed** | per-head `k = [k_nope(128); k_pe(64)]`, `v(128)`, produced by applying `W_UK` / `W_UV` to the latent | 192 | 128 | `num_heads` | Prefill with no cached prefix |
| **Absorbed** | the latent itself: `k = [compressed_kv(512); k_pe(64)]`, `v = compressed_kv(512)` | 576 | 512 | 1 | Decode, chunked prefill, prefix caching |

Absorption folds `W_UK` into Q (`q_nope' = q_nope @ W_UKᵀ`, 128 → 512) and `W_UV` into the output
projection. Both are ordinary **MatMuls in the graph**; the attention op never sees a projection
weight. This keeps the operator an attention operator.

### 12.2 Design: MLA is absorbed-form MQA with `v_head_size < head_size`

Absorbed MLA is **already** the operator `PagedAttention` is, except for three properties:

1. `v_head_size != head_size` (512 vs. 576).
2. V is not a separate tensor — it is the **leading `v_head_size` channels of K**. There is one
   cache, not two.
3. RoPE applies to a **suffix** of the head dimension (channels 512–575), not a prefix.

Everything else — packed varlen Q, `block_table`, `slot_mapping`, in-place cache update, causal
masking over ragged sequences, quantized cache — is unchanged. MLA is therefore added as a **mode of
`PagedAttention`**, expressed through three MLA-specific attributes, and not as a new operator. This is
the same conclusion FlashMLA, vLLM's MLA backend, and SGLang reached: absorbed MLA decode is MQA with
a wide head and a shared K/V buffer.

### 12.3 Schema additions

MLA is selected **explicitly** by `kv_cache_layout="LATENT"`, never inferred from input presence.

| Addition | Meaning |
|---|---|
| Attribute `kv_cache_layout` (STRING, default `"SEPARATE"`) | `"LATENT"` selects absorbed MLA: one physical cache, V aliasing K. |
| Attribute `v_head_size` (INT, default `0`) | Head width of V and of each output head. `0` means "same as `head_size`". A value differing from `head_size` is legal **only** in `"LATENT"` mode. |
| Attribute `rotary_offset` (INT, default `0`) | First channel within `head_size` covered by RoPE (§12.5). |
| Input 4 `value_cache` becomes `Optional` | Absent in `"LATENT"`, where V is the leading `v_head_size` channels of `key_cache`. Still required in `"SEPARATE"`. |
| Input 2 `value` absent while `key` is present becomes legal | Only under `"LATENT"` (§4.6). In `SEPARATE`, the shipped rule stands: `key` **and** `value` absent means packed QKV. |
| Output 0 shape generalized to `(token_count, num_heads * effective_v_head_size)` | Identical to today whenever `v_head_size == 0`. |

All six are backward compatible: existing models set none of the attributes, supply `value_cache`,
and get byte-identical behavior.

**Why `v_head_size != head_size` is confined to `LATENT`.** Asymmetric K/V widths in `SEPARATE` mode
would be a second, independent feature: it needs a `value_cache` whose last dimension differs from
`key_cache`, which the shipped implementation contradicts (it builds `value_cache_out_shape[3]` from
`head_size` unconditionally and validates the two cache shapes as identical), and no available
backend supports it — ORT's Flash and CUTLASS fMHA both require `v_head_size == head_size`. Allowing
it in the schema without backend coverage would only create a validation surface with nothing behind
it. `effective_v_head_size` is therefore defined as:

```text
effective_v_head_size = (kv_cache_layout == "LATENT" && v_head_size != 0) ? v_head_size : head_size
```

and `v_head_size != 0 && v_head_size != head_size` in `SEPARATE` mode is `INVALID_ARGUMENT`.

A consequence worth stating explicitly, because it is why the rest of this document writes
`head_size` rather than `v_head_size` almost everywhere: the only tensors whose last dimension can
ever be `effective_v_head_size` are **output 0** and the **V view of `key_cache`**. `value`,
`value_cache`, and `v_scale` are all absent in `"LATENT"` (§4.6, §12.9), and in `"SEPARATE"` their
width is `head_size` by the rule above. Asymmetric K/V widths for a real `value_cache` arrive only
with the `"KV_CONCAT"` layout deferred in §21.

### 12.4 Concrete node contract (DeepSeek-V3, absorbed)

| Tensor / attribute | Value |
|---|---|
| `query` | `(token_count, 128 * 576)` — per head `[q_nope @ W_UKᵀ (512); q_rope (64)]` |
| `key` | `(token_count, 1 * 576)` — `[compressed_kv (512); k_pe (64)]` after `kv_a_layernorm` |
| `value` | absent |
| `key_cache` | `(num_blocks, block_size, 1, 576)` |
| `value_cache` | absent (aliases `key_cache`) |
| `block_table`, `slot_mapping`, `cumulative_sequence_length`, `past_seqlens` | as for any paged node |
| `output` | `(token_count, 128 * 512)`, consumed by the `W_UV`-absorbed output projection |
| `num_heads` / `kv_num_heads` | `128` / `1` |
| `head_size` (derived) | `576` |
| `kv_cache_layout` | `"LATENT"` |
| `v_head_size` | `512` |
| `rotary_offset` | `512` |
| `scale` | **must be set explicitly** (§12.6) |

### 12.5 Offset (partial) RoPE

`rotary_dim` is derived from `cos_cache` as today (`2 × cos_cache.shape[1]`). `rotary_offset` selects
where it starts: RoPE covers channels `[rotary_offset, rotary_offset + rotary_dim)` of each head and
channels outside that range are copied through unchanged. Default `0` reproduces current behavior
exactly. For absorbed MLA, `rotary_offset = kv_lora_rank = 512` and `rotary_dim = 64`.

RoPE must be applied to K **before** the latent is written to the cache, so that the cache holds the
already-rotated `k_pe`. This matches the DeepSeek reference implementation and means RoPE is never
re-applied on cache reads. Exporters may equivalently apply RoPE in the graph and set `do_rotary=0`;
both spellings must produce identical results and both are covered by tests (§17).

### 12.6 The softmax-scale trap

DeepSeek's softmax scale is derived from the **pre-absorption** head width:
`scale = mscale² / sqrt(qk_nope_head_dim + qk_rope_head_dim)` = based on `192`, with an additional
YaRN `mscale` factor. It is *not* `1/sqrt(576)`.

The operator's default (`scale == 0 → 1/sqrt(head_size)`) would therefore silently compute
`1/sqrt(576)` and produce plausible-but-wrong logits — the worst possible failure mode. Rule:
**when `v_head_size` is set and differs from `head_size`, an explicit `scale` attribute is
required**; omitting it is `INVALID_ARGUMENT`. The op refuses to guess.

### 12.7 Kernel backend

MLA is the one feature in this document that **cannot** be served by the existing backends:

- ORT's vendored FlashAttention caps `head_size` at 256 and requires `v_head_size == head_size`, so
  it cannot run 576/512.
- The CUTLASS fMHA (MEA) wrapper in ORT is constrained the same way.

An MLA-capable backend is required. Candidates in order of preference:

1. **FlashMLA** (DeepSeek, SM90) — purpose-built paged MLA decode with 576/512 and a shared K/V
   buffer; it consumes precisely the cache layout proposed in §12.4.
2. **FlashInfer MLA** (SM80+) — wider architecture coverage, also paged.
3. **TensorRT-LLM MLA / XQA-MLA** kernels.
4. **cuDNN SDPA**, where it exposes asymmetric head dimensions over a paged cache.
5. **Unfused reference** — needed regardless, as the correctness oracle and for architectures with no
   fused kernel.

Recommended sequencing: land the unfused reference first (correct on any architecture, unblocks the
test matrix), then integrate exactly one fused backend chosen by target hardware. Adding a second
fused backend before the reference exists makes parity failures undebuggable.

### 12.8 Non-absorbed prefill

A prefill with **no cached prefix** does not read the paged cache at all: K and V come entirely from
the current chunk. Running it in absorbed form is correct but inflates QK FLOPs ~4× (512-wide instead
of 128-wide `q_nope`), so the recommended graph shape there is ordinary varlen attention
(`head_size = 192`, `v_head_size = 128`, `kv_num_heads = num_heads`) over the decompressed tensors,
plus a cache write of the **latent** form.

Because the attended tensors and the cached tensor differ in that case, the write must be decoupled
from attention. Two supported spellings, neither of which needs a new operator:

1. **Graph-level `ScatterND`** — view the cache as `(num_blocks * block_size, 1, 576)` and scatter
   the latent rows using `slot_mapping` as indices. Pure standard ONNX.
2. **`PagedAttention` with `slot_mapping` entirely `-1`** (writes suppressed, §5) alongside the
   scatter of option 1.

Chunked prefill and prefix caching *do* read cached history and must therefore use the absorbed form,
exactly as decode does. The operator itself does not distinguish the three cases — the graph does.

### 12.9 Interaction with the other features

| Feature | With MLA | Rationale |
|---|---|---|
| `slot_mapping` (§5) | **Supported** | Orthogonal — write path only, and the latent is written exactly like any K/V row. |
| Quantized cache (§8) | **Supported** | An FP8 latent cache is standard in DeepSeek deployments. `PER_CHANNEL` scale shape becomes `(1, 1, head_size)` since `kv_num_heads == 1`. Because V *is* K, the same bytes are written once with `k_scale` and read back as both, so `k_scale` alone describes the cache and `v_scale` / `v_quant_type` must be unset — a second scale for the same bytes could only disagree. A `PER_CHANNEL` V dequant therefore indexes the scale with the `head_size` stride, reading only its leading `v_head_size` entries. |
| RoPE | **Supported** via `rotary_offset` (§12.5) | |
| `softcap` | Allowed, unused by DeepSeek | |
| Sliding window (§9) | Allowed but untested | No MLA model uses it; semantics are well defined (window is over positions, not channels). |
| `head_sink` (§6) | **Rejected** | No MLA model uses sinks. The LSE epilogue is valid math here, but shipping an untested combination invites silent errors. Revisit if a model needs it. |
| QK-Norm (§7) | **Rejected** | DeepSeek's `q_a_layernorm` / `kv_a_layernorm` act on the *latent* projections in the graph, before absorption. A `head_size`-wide RMSNorm in absorbed space is a different operation; accepting it would let an exporter produce silently wrong math. |
| `attention_bias` / `output_qk` (§10, §11) | Supported on the unfused path | `output_qk` shape is unchanged: `(num_heads, token_count, max_context_len)`. |

### 12.10 Validation

- `v_head_size != 0 && v_head_size != head_size` requires `kv_cache_layout == "LATENT"`; otherwise
  `INVALID_ARGUMENT`. In `"SEPARATE"` mode `effective_v_head_size == head_size` always.
- `kv_cache_layout == "LATENT"` requires `key` present and `value` and `value_cache` absent (§4.6).
- `v_head_size ∈ [1, head_size]` when set; `0` means "equal to `head_size`".
- `v_head_size != head_size` requires an explicit `scale` attribute (§12.6).
- Initially require `kv_num_heads == 1`; widen only alongside a backend and tests for grouped latent
  heads. `kv_num_heads` is `1` for DeepSeek, and any divisor of `num_heads` is accepted once a
  backend exists.
- `rotary_offset >= 0`, `rotary_offset % 8 == 0`, `rotary_offset + rotary_dim <= head_size`.
- In `"LATENT"` mode `head_size` may exceed 256, but the selected backend must accept it; otherwise
  return `INVALID_ARGUMENT` naming the backend and the supported head widths.
- `head_sink` or QK-Norm weights combined with `"LATENT"` ⇒ `INVALID_ARGUMENT` (§12.9).
- `v_scale` and a non-`"NONE"` `v_quant_type` combined with `"LATENT"` ⇒ `INVALID_ARGUMENT`: there is
  one physical cache and `k_scale` already describes it (§12.9).
- Dispatch only to an MLA-capable backend or the unfused reference; never silently ignore an input.

## 13. Kernel Dispatch and Backend Plan

Target dispatch order once all phases land, first eligible wins:

| Priority | Backend | Eligible when |
|---|---|---|
| 0 | **MLA backend** (new, §12.7) | `kv_cache_layout == "LATENT"` — FlashMLA / FlashInfer MLA / TRT-LLM MLA where available, unfused MLA reference otherwise |
| 1 | **Paged decode kernel** (new, Phase 4) | Decode-shaped batch per the static shape test in §4.7 (`token_count <= batch_size`); non-quantized or `PER_TENSOR`/`PER_CHANNEL` INT8/FP8; sliding window and `head_sink` supported |
| 1.5 | **cuDNN paged SDPA** (new) | Decode-shaped (`max_query_len_bound == 1` **and** `token_count == batch_size`); FP16/BF16; non-quantized cache; `is_causal`; no softcap / sliding window / smooth softmax (QK-Norm rides the shared prologue — §7); `sm >= 90` and cuDNN `>= 9.5`; `is_supported_paged` shape gate accepts `(num_heads, kv_num_heads, head_size, block_size)`. Selected ahead of FlashAttention/MEA when eligible and XQA is not the winner. Reports `SdpaKernel=CUDNN_FLASH_ATTENTION`. Kill switch: `ORT_ENABLE_CUDNN_FLASH_ATTENTION=0` and the `sdpa_kernel` bit both disable it (they share the state with the CUDA EP's other cuDNN attention paths). Also gated by a per-Run buildability probe: `try_build_paged_graph` is called before each `Compute` with the same `PagedGraphParams` key `run_paged` uses, backed by a `thread_local` graph cache keyed on `(batch_size, num_heads, kv_num_heads, head_size, num_blocks, block_size, max_num_blocks_per_seq, scale, dtype, cudnnHandle_t)`. Steady state is one hash lookup; the first Run per unique shape on each thread pays the cuDNN planner build cost. A planner rejection (or a CUDA graph capture cache miss) suppresses cuDNN paged for that Run only — the cascade falls back to FlashAttention / MEA — and the same key is re-probed on the next Run without being memoized as a negative result. During CUDA graph capture the probe short-circuits to `false` before touching cuDNN, so run at least one warm-up `Compute` before capture to seed the cache. **Short-context regression**: the planner requires `max_seq_len_kv == max_num_blocks_per_seq * block_size`, so `run_paged` aligns the metadata bound up to a page multiple when the caller over-allocates the page table (e.g. `past+1` reported but reserving an extra page). |
| 1.75 | **cuDNN SDPA prefill** (new, §8.13) | One sequence's causal prefill of at least 1024 query tokens over a quantized cache (dequant-gather staging); FP16/BF16; SM 9.x and cuDNN `>= 9.6`; no softcap / smooth softmax / `tree_parent_ids`. Selected over FlashAttention when eligible; reports `SdpaKernel=CUDNN_FLASH_ATTENTION`. `ORT_PAGED_CUDNN_PREFILL=0` keeps FlashAttention; `2` keeps the padding mask on full-attention layers. |
| 2 | **FlashAttention varlen** | FP16/BF16, SM80+, non-quantized cache (or quantized via dequant-gather); supports sliding window, softcap, packed QKV, `head_sink` via LSE epilogue |
| 3 | **Memory-Efficient Attention (CUTLASS fMHA)** | Fallback for supported combinations and pre-SM80 |
| 4 | **Unfused** | Last resort — arbitrary `head_size`, `attention_bias`, `output_qk` |

Implementation status: priority 0 is currently served by `PagedLatentAttentionKernel`, the unfused
MLA reference in `paged_attention_impl.cu`. It is selected unconditionally when
`kv_cache_layout == "LATENT"` — the other three backends cannot express `v_head_size != head_size`
over a single aliased cache, so there is no eligibility test to run. One CTA owns one
(query token, query head) pair and streams the KV range in tiles with an online-softmax state,
which makes prefill, chunked prefill and decode take the same path. A fused MLA backend (P5) will
slot in ahead of it under the same priority.

Backend selection must depend only on values that are constant for a captured CUDA graph (§4.7):
shapes, attributes, and type constraints. It must never depend on a device-resident sequence length.

Feature × backend matrix (target state):

| Feature | Paged decode | Flash varlen | MEA | Unfused |
|---|---|---|---|---|
| Sliding window | Yes | Yes | Yes | Yes |
| `softcap` | Planned | Yes | Yes | Yes |
| `head_sink` | Yes (native) | Yes (LSE epilogue) | After fMHA LSE | Yes |
| QK-Norm | Yes (prologue) | Yes (prologue) | Yes (prologue) | Yes |
| Quantized cache | Yes (in-kernel) | Via dequant-gather | Via dequant-gather | Via dequant-gather |
| `query_positions` (§4.8) | Backend work required | Fallback unless legacy-equivalent | Backend work required | Yes |
| `attention_bias` | No | No | No initially | Yes |
| `output_qk` | No | No | Yes | Yes |
| `slot_mapping` | Yes (write path — backend independent) | Yes | Yes | Yes |
| `LATENT` MLA | No | No | No | Yes — plus the dedicated MLA backend (§12.7) |

Feature acceptance and backend eligibility are separate concerns. Schema validation (§15) decides
whether the *request* is well formed; dispatch then selects a backend that implements the requested
combination. An unsupported combination must produce an `INVALID_ARGUMENT` naming both the feature
and the backend limitation — never a silently ignored input or attribute.

QK-Norm, RoPE, offset RoPE, packed-QKV unpacking, quantized writes, and `slot_mapping` all live in
the **prologue** and are therefore backend independent. Only the attention math itself varies by
backend.

The selected backend must be reported through `AttentionKernelDebugInfo` (`SdpaKernel=...`) exactly
as GQA does, so that `ORT_ENABLE_ATTENTION_KERNEL_DEBUG_INFO=1` works uniformly across both ops.

> **Implementation note (P5, implemented).** Priority 1 is in place and reports
> `SdpaKernel=DECODER_ATTENTION`. Actual eligibility is broader than the table: any `head_size` whose
> working set fits `sharedMemPerBlock` (roughly `2 * head_size + 256` floats plus 512 B, so every
> head size the op supports on current hardware), any `block_size`, any GQA ratio, `softcap`, and
> arbitrary ragged query lengths are all supported. It is preferred over FlashAttention when the
> cache is quantized, FlashAttention is ineligible, or the native FP16 H256/group-6 XQA
> specialization is metadata-proven eligible. Priority 0 (MLA) is still unimplemented.
>
> The usual gate is the static shape test of §4.7 (`token_count <= batch_size`), so no
> device-resident length reaches the host and the D→H sync is gone. The single-token XQA fast path
> inside this backend keeps a stricter gate — it needs `token_count == batch_size` *and*
> `max_query_len == 1` because its output layout is one row per batch index rather than per query
> token. Quantized-cache XQA may obtain the latter from `attention_metadata` or, failing that, from
> the readback. A separate token-major speculative XQA path uses replay-safe metadata bounds
> instead of an aggregate token-count heuristic: it admits `max_query_len` 2–8 when an H256
> specialization is eligible (`group_size = 6` for matching native FP16/BF16 query and cache types
> or FP16 query with an INT8/FP8 cache or a `PER_CHANNEL` INT4 cache; `group_size ∈ {6, 16}` for
> BF16 query with an INT8 cache), or when the H128/group-6
> causal FP16/BF16-query INT8-cache or BF16-query INT4-cache specialization is eligible, including batches with inactive zero-query
> requests. Native-cache XQA requires
> metadata and otherwise remains on Flash when eligible or uses the portable paged decoder. The
> single-token native specialization remains FP16-only. `ORT_DISABLE_DECODER_ATTENTION=1` disables
> both paged XQA and the portable paged-decode backend.
>
> XQA uses fixed 128-token pages. When PagedAttention's `block_size` is 128, its native
> `block_table` is already in XQA page units and is passed directly to the kernel: no page-table
> scratch buffer is allocated and `ExpandBlockTableToPages` is not launched. This preserves every
> entry, including `-1`, unchanged. Larger supported block sizes remain on the expanded path; for
> example, each 256-token block maps to two consecutive XQA pages in a per-invocation scratch table.
> Debug output reports the selected path as `XqaPageTable=native` or `XqaPageTable=expanded`.

## 14. Shared Code with GroupQueryAttention

Feature drift between the two ops is the principal long-term risk of keeping them separate. The
mitigation is structural, not procedural.

1. **Common parameter base.** `PagedAttentionParameters` and `GroupQueryAttentionParameters` already
   derive from `AttentionParameters` in `contrib_ops/cpu/bert/attention_parameters.h`. Move the
  fields that are genuinely shared — `local_window_size`, `softcap`,
  `qk_norm_epsilon`, `k_quant_type`, `v_quant_type`,
  `rotary_interleaved` —
   into the base so a feature has one definition. `v_head_size` and `rotary_offset` (§12) start in
   `PagedAttentionParameters`; promote them if and when a second op needs asymmetric head widths.

2. **Shared validation helpers.** `paged_attention_helper.h` already calls
   `group_query_attention_helper::CheckRotaryCaches`. Extend the same pattern for
   `CheckQKNormWeights`, `CheckHeadSink`, and `CheckKVQuantScales`, so both ops enforce identical
   shapes and identical error text.

3. **KV accessor abstraction (the important one).** Introduce a device-side accessor concept:

   ```cpp
   struct ContiguousKVAccessor { /* BNSH, (b, h, s, d) -> offset */ };
   struct PagedKVAccessor      { /* block_table + block_size, (b, h, s, d) -> offset */ };
   ```

   Prologue kernels (QK-Norm → RoPE → quantize → store) and any future fused attention kernel are
   templated on the accessor. A new feature is then written once and both ops receive it. This is the
   only mechanism that makes "separate ops, shared math" hold over time.

4. **Shared epilogues.** `LaunchApplyHeadSink`, per-channel dequant scaling, and softcap helpers live
   in a common `attention_epilogues.cuh` used by both.

## 15. Validation Rules

Consolidated, to be implemented in `paged_attention_helper::CheckInputs`. Every violation returns
`INVALID_ARGUMENT` with a message naming the offending tensor and the expected value.

**Existing (retain):**
- `num_heads % kv_num_heads == 0`; `num_heads <= max_threads_per_block`.
- `query` rank 2; `head_size % 8 == 0`.
- `key`/`value` both present or both absent; `key`/`value` rank 2 with dim 0 == `token_count`.
- Packed QKV: `hidden_size % (num_heads + 2 * kv_num_heads) == 0`.
- `key_cache`/`value_cache` rank 4, identical shapes, dim 2 == `kv_num_heads`, dim 3 == `head_size`.
- `cumulative_sequence_length` rank 1 with `dim0 >= 2`; `past_seqlens` rank 1 with `dim0 == batch_size`.
- `block_table` rank 2 with `dim0 == batch_size`.
- `cos_cache`/`sin_cache` both present or both absent; required when `do_rotary == 1`.
- `key_cache_out` must alias `key_cache`; same for value.

**Corrected:**
- `block_size` must be a power of two in `{16, 32, 64, 128, 256}` (**replaces** `block_size % 256 == 0`; see §18).
  *Implemented as: any power of two `>= 16`. Values that FlashAttention cannot address for the given
  `head_size` select the memory-efficient backend rather than failing — see the note in §18.1.*

**New:**
- `slot_mapping`: rank 1, `dim0 == token_count`, `int32`.
- `head_sink`: rank 1, `dim0 == num_heads`, type `T`.
- `q_norm_weight` / `k_norm_weight`: both-or-neither; rank 1, `dim0 == head_size`, type `T`.
- `k_scale` / `v_scale`: FP32; `(1,)` for `PER_TENSOR`, `(kv_num_heads, 1, head_size)` for
  `PER_CHANNEL` (both K and V — `v_scale` only exists alongside a `value_cache`, so its last
  dimension is always `head_size`); present iff the corresponding quant type is not `NONE`.
- `T_CACHE != T` iff a quant type is not `NONE`.
- Non-packed cache-dtype attributes must be `""` or name the cache tensor's own element type.
  Packed `uint8` caches require explicit `"int4"` and `onnxruntime_USE_INT4_KV_CACHE`.
  Other sub-byte formats remain unsupported. FP8 availability is controlled by
  `onnxruntime_USE_FP8_KV_CACHE`, without an additional runtime architecture gate.
- `attention_metadata`: rank 1, `dim0 ∈ {2, 3}`, `int32`, CPU-resident; entries `>= 0`; the first
  two entries are trusted upper bounds and the optional third is a trusted lower bound for every
  step served by the node or captured graph (§4.7). Bounds may only select implementations or size
  launch dimensions and workspace; they must never enter a mask comparison.
- `query_positions`: rank 1, `dim0 == token_count`, `int32`, entries `>= 0`.
- `attention_bias`: rank 4; `dim0 ∈ {1, batch_size}`, `dim1 ∈ {1, num_heads}`,
  `dim2 == query_length_capacity`, and `dim3 == context_length_capacity`; both capacities must cover
  every actual length served by the node or captured graph. Indexing uses the sequence-local query
  offset and logical KV position, matching GQA (§10.2). Device code bounds-checks both indices;
  fused backends reject the input and the initial implementation uses the unfused fallback.
- `qk_output != 0` iff the node has 4 outputs; `output_qk` rejected on Flash.
- `kv_cache_layout` must be one of its documented values, and the input presence pattern must match
  a row in [§4.6](#46-input-mode-state-machine).
- MLA (§12.10): `kv_cache_layout == "LATENT"` requires `key` present, `value` and `value_cache`
  absent, an explicit `scale`, and no `head_sink` or QK-Norm weights.
  `v_head_size ∈ [1, head_size]`; `v_head_size != head_size` outside `"LATENT"` is
  `INVALID_ARGUMENT`. `rotary_offset % 8 == 0` and `rotary_offset + rotary_dim <= head_size`.
- Backend-incompatible feature combinations must be reported at `Compute` entry with the reason,
  never silently ignored.

**Trust boundary.** `attention_metadata` is host-supplied and cannot be checked against the device
tensors without reintroducing the synchronization it exists to remove. It is therefore a *trusted
bound*: an under-sized value violates the contract and may omit valid attention work. Independently,
the kernel must keep every device read within the static tensor capacities even when the bound is
invalid. No other host-supplied value is permitted to bound a launch or workspace extent.

## 16. Shape Inference and Tooling

- `PagedAttentionTypeAndShapeInference` in `onnxruntime/core/graph/contrib_ops/bert_defs.cc`:
  - Output 0 dim 1 becomes `num_heads * effective_v_head_size`. **Only compute the product when
    `effective_v_head_size != head_size`** (i.e. in `"LATENT"` mode). In every `SEPARATE`-mode model
    keep the shipped `propagateShapeFromInputToOutput(ctx, 0, 0)`, which needs no numeric dimension;
    deriving `head_size = query.shape[1] / num_heads` unconditionally would make a model with a
    symbolic hidden dimension — which infers fine today — start failing. Both the unpacked and
    packed-QKV branches must apply the generalization when it does apply, otherwise every MLA graph
    gets a wrong — and silently propagated — output width.
  - Read `kv_cache_layout` before branching on Q/K/V presence. `LATENT` uses the unpacked-query
    formula even though `value` is absent; only `SEPARATE` with both K and V absent uses the packed
    formula. Unknown symbolic dimensions must stay symbolic.
  - Outputs 1/2 must propagate **type from inputs 3/4** (not from input 0) once `T_CACHE` can differ
    from `T`. The current code propagates elem type from input 0 to outputs 1/2 first and then from
    3/4 — the first propagation becomes wrong under quantization and must be removed. Element-type
    propagation must run *before* shape propagation for the same output, or ONNX reports
    `Mismatch between inferred and declared type`.
  - `value_cache` (input 4) is now optional: guard `getInputShape(ctx, 4)` and the output-2
    propagation on `ctx.hasInput(4)` before any write.
  - The shipped `getNumOutputs() > 1 ⇒ getNumOutputs() == 3` rule must be relaxed to admit a
    four-entry output list with empty names at unused optional cache positions (§4.4), while keeping
    the both-or-neither rule for `SEPARATE` mode.
  - Output 3 (`output_qk`) is written only when `ctx.getNumOutputs() > 3`, guarded before any write,
    consistent with the contrib-op shape-inference memory-safety rules.
- Kernel definition: register `.Alias(3, 1).Alias(4, 2)` and `.InputMemoryType(OrtMemTypeCPUInput, 16)`
  (§4.4, §4.7).
- `onnxruntime/python/tools/symbolic_shape_infer.py` — `_infer_PagedAttention` must handle the new
  optional inputs and the fourth output.
- Regenerate `docs/ContribOperators.md` and `docs/OperatorKernels.md`.
- Update `onnxruntime/python/tools/transformers/fusion_options.py` and any fusion that emits
  `PagedAttention` so new attributes get explicit values.

## 17. Testing Plan

### 17.1 GQA ↔ PagedAttention cross-parity harness

The highest-value test. For a given configuration, construct a block table that maps each sequence's
blocks contiguously and in order, build the equivalent padded GQA inputs, and assert
`PagedAttention` output == `GroupQueryAttention` output within tolerance. This makes GQA the
reference oracle for every shared feature and catches drift automatically. Run it across:

- `head_sink` on/off × sliding window on/off × `softcap` on/off
- QK-Norm on/off × RoPE on/off × interleaved on/off
- packed QKV vs. unpacked
- quantized cache: `NONE`/`PER_TENSOR`/`PER_CHANNEL` × INT8/FP8

### 17.2 Paging-specific tests (no GQA equivalent)

- `slot_mapping`: explicit mapping equals derived mapping when the mapping is the derived one.
- `slot_mapping` with `-1` entries: skipped tokens leave the cache byte-identical, and attention
  output matches a run where those positions were pre-populated (prefix-cache simulation).
- Non-contiguous / shuffled / shared block tables — including two sequences sharing prefix blocks.
- `block_table` entries of `-1` (unmapped) are masked out.
- Ragged batches including sequences with **zero** new tokens.
- `token_count == 0` early-out.
- `batch_size` at and above the former 256-sequence BlockScan limit.
- Sliding-window block pruning: pruned run bit-matches the unpruned run.
- Rolling sliding-window cache (§9.3): a run holding only `ceil(W / block_size) + 1` blocks per
  sequence, recycled through `slot_mapping` with the evicted `block_table` entries set to `-1`,
  bit-matches the full-cache run at every decode step.

### 17.3 MLA tests

GQA cannot be the oracle here — it has no MLA mode — so MLA needs its own reference chain:

- **Absorbed ↔ non-absorbed equivalence.** For a random `W_UK` / `W_UV`, assert that absorbed-form
  `PagedAttention` (576/512, `kv_num_heads=1`) matches a non-absorbed reference (192/128,
  `kv_num_heads=num_heads`) built from the decompressed latent. This is the single test that proves
  the whole design and must run before any fused MLA kernel is integrated.
- **HuggingFace parity.** Compare one DeepSeek-V2-Lite decoder layer against the reference PyTorch
  implementation, including `mscale`/YaRN scaling, over prefill and several decode steps.
- **`rotary_offset`.** In-op offset RoPE (`do_rotary=1`, `rotary_offset=512`) must bit-match the
  graph-applied spelling (`do_rotary=0`, RoPE fused into the producer).
- **Scale guard.** Omitting `scale` while `v_head_size != head_size` must fail with a clear error —
  a regression here produces plausible-looking but wrong logits (§12.6).
- **V-aliases-K.** With `value_cache` absent, verify that the leading `v_head_size` channels of
  `key_cache` supply V. Any present `value_cache` — including the same tensor as `key_cache` — must
  be rejected in `LATENT` mode.
- **MLA × paging.** Shuffled block tables, `slot_mapping` with `-1`, and an FP8 latent cache, each
  combined with MLA.
- **Rejected combinations.** MLA + `head_sink` and MLA + QK-Norm must fail with the documented
  message, not silently compute something.

### 17.4 Reference implementations

Extend `onnxruntime/test/python/transformers/test_paged_attention_cuda.py` with a PyTorch reference
covering attention sinks, QK-Norm (RMSNorm-before-RoPE), per-channel dequantization,
windowing, and MLA absorption — reusing the GQA test helpers rather than duplicating them.

### 17.5 Negative tests

One test per validation rule in [§15](#15-validation-rules), asserting the error *message*, not just
failure — so that backend-incompatible combinations cannot regress into silent wrong results.

### 17.6 Compatibility and CUDA graph regression

These two guard the contract itself rather than a feature.

- **Opset-1 compatibility.** Serialize a model using *only* the shipped contract — inputs 0–9,
  outputs 0–2, the seven original attributes — and run it against the extended kernel **without
  rewriting the graph**. Assert byte-identical output against a run on the pre-extension build. This
  must be re-run in every phase (§19), not just the phase that adds an input.
- **CUDA graph decode replay.** Capture a decode graph, then replay it for `N` steps while the KV
  length grows, and assert the result matches an uncaptured run step for step. This is the test that
  would have caught the frozen-`max_kv_len` failure mode in §4.7: a naive implementation passes step
  1 and diverges from step 2 onward, so the test must check **every** step, not just the last.
- **Metadata-bound invariance.** The same decode sequence must produce identical results with
  `attention_metadata` absent, with the tightest replay-wide valid bounds, and with deliberately
  loose (over-large) bounds.
  Any difference means a host value affected device-side logical attention bounds rather than only
  launch or workspace capacity (§4.7).
- **Under-sized bound safety.** A deliberately too-small `max_kv_len_bound` violates the contract,
  so its numerical result is unspecified, but it must not read out of bounds; run it under
  `compute-sanitizer`.

## 18. Known Defects to Fix First

These block the feature work and should land ahead of it.

1. **`block_size % 256 == 0` is wrong.** `paged_attention_helper.h::CheckKVCache` requires the block
   size *in tokens* to be a multiple of 256. Conventional paged block sizes are 16/32/64/128 tokens;
   256-token blocks defeat the fine-grained allocation that paging exists to provide, and a 16-token
   block table (the vLLM default) is rejected outright. The in-code `TODO(aciddelgado): block size
   multiple of 8` suggests the intent was an alignment constraint on the *innermost* dimension.
   Replace with `block_size ∈ {16, 32, 64, 128, 256}` and, if a byte-alignment constraint is truly
   needed, express it on `block_size * head_size * sizeof(T_CACHE)`.

   > **Implementation note (correction).** The constraint is *not* purely a validation bug. The
   > vendored FlashAttention split-KV kernel builds each `gK`/`gV` tile as a single contiguous
   > `kBlockN × head_size` region addressed by one `(block_table_idx, block_table_offset)` pair, so a
   > tile must never straddle a page. That requires `block_size % kBlockN == 0`, where
   > `kBlockN = head_size <= 64 ? 256 : (head_size <= 128 ? 128 : 64)`
   > (`flash_fwd_launch_template.h::run_mha_fwd_splitkv_dispatch`). Relaxing the *validation* alone
   > would produce silent garbage on the Flash path.
   >
   > What was implemented instead: `CheckKVCache` accepts any power-of-two `block_size >= 16` (a
   > superset of `{16, 32, 64, 128, 256}` that also keeps the existing `block_size = 512` test case
   > valid), and `paged_attention.cc` treats `block_size % kBlockN == 0` as part of Flash backend
   > *eligibility*. When a model uses a smaller page than Flash can address, the op transparently
   > falls back to the memory-efficient backend, which gathers pages into a dense buffer first and
   > therefore accepts any block size. The op only errors when neither backend is eligible.
   > Lifting this properly requires teaching the Flash paged loader to split a tile across pages.
   >
   > **Non-causal attention.** `is_causal=0` works with all CUDA backends: FlashAttention,
   > memory-efficient attention, paged decode (including XQA), and latent attention. In particular,
   > a native cache with `head_size=128` and 16-, 32-, or 64-token pages uses MEA for prefill/multi-token
   > drafting and paged decode for decode-shaped batches, without requiring Flash-compatible pages.
   > Each query can attend through the sequence's full live KV length (`past_seqlens + query_length`).
   > A positive `local_window_size` still bounds the left side at `query_position - window_size + 1`;
   > the right side remains unbounded. H256 speculative XQA uses a lower-triangular mask for causal
   > attention and a rectangular mask for non-causal attention. The H128 specialization is currently
   > causal-only; non-causal H128 multi-token steps use FlashAttention, memory-efficient attention,
   > or the portable paged decoder. XQA's single-token kernel needs no different mask. Other backend
   > eligibility constraints, including XQA's page alignment and MEA's lack of attention-sink support,
   > are unchanged.
2. **Out-of-bounds binary search.** The binary search over `cumulative_seqlens_q` in
   `ReshapeAndCache` and `GatherAndExpandPagedKVCache` can yield `batch_id == batch_size` when
   `token_id >= cumulative_seqlens_q[batch_size]`, producing OOB reads of `past_seqlens` and
   `block_table`. Guard with an early `return` when
   `token_id >= cumulative_seqlens_q[batch_size]`. (`slot_mapping` removes the search entirely on the
   write path, but the gather path still needs the fix.)
3. **`batch_size <= 256`.** **Fixed.** Sequence metadata canonicalization uses a single-CTA fused
   `cub::BlockScan` kernel (`FusedSanitizeSequenceLengthsSmallBatchKernel`) for `batch_size < 256`
   and grid-wide CUB scans for `batch_size >= 256`, so continuous batching is no longer capped at
   256 concurrent sequences while small-batch decode avoids multi-kernel launch overhead. Trusted
   runtimes can also set `session.paged_attention.skip_input_sanitizer` (`"1"`) or
   `ORT_PAGED_ATTENTION_SKIP_SANITIZER=1` to skip device-side sanitization altogether.
4. **Per-step D→H synchronization — and it blocks CUDA graph capture.** ~~`max_query_len` (and
   `total_kv_tokens` for MEA) are obtained via `cudaStreamSynchronize` every step, once per layer.
   This is not only a throughput bug for the op's primary use case: `cudaStreamSynchronize` on a
   capturing stream is **illegal**, so the operator cannot be captured into a CUDA graph at all —
   precisely the optimization decode needs most.~~ **Fixed.** Dispatch now derives from static
   shapes, extents from the static capacity bound `block_table.shape[1] * block_size` or the
   optional `attention_metadata` bounds, and every per-step quantity from device memory, as
   specified in [§4.7](#47-cuda-graph-contract-and-attention_metadata). The sync survives only as a
   prefill-side fallback for a dense gather or for XQA when no metadata is supplied, neither of
   which a capturable step can reach.

## 19. Phasing

| Phase | Contents | Schema delta |
|---|---|---|
| **P0 — Foundation** | §18 defect fixes; `.Alias(3,1).Alias(4,2)` on the kernel def (§4.4); sliding-window semantic verification and GQA parity harness (§17.1) | none |
| **P1 — Paging primitives** | `slot_mapping` (§5); sliding-window block pruning (§9.2); rolling sliding-window cache (§9.3) | input 10 |
| **P2 — Model coverage** | `head_sink` via LSE epilogue (§6); fused QK-Norm (§7) | inputs 11–13, attr `qk_norm_epsilon` |
| **P3 — Memory** | Quantized cache INT8/FP8, `PER_TENSOR` + `PER_CHANNEL`, dequant-on-gather read path (§8) | `T_CACHE`, `T_KV_SCALE`, inputs 14–15, 4 attrs |
| **P4 — MLA (correctness)** | `kv_cache_layout="LATENT"`, `v_head_size`, `rotary_offset`, V-aliases-K, optional `value_cache`, unfused MLA reference kernel, absorbed↔non-absorbed equivalence tests (§12) | attrs `kv_cache_layout`, `v_head_size`, `rotary_offset`; input 4 optional |
| **P5 — Performance** | Paged decode kernel with in-kernel dequant; fused MLA backend (FlashMLA / FlashInfer MLA, §12.7); `softcap` on decode; **remove the D→H sync and make the op CUDA-graph-capturable (§4.7)**; optional `attention_metadata` replay-wide bounds | input 16 |
| **P6 — Completeness** | `query_positions` (§4.8); `attention_bias` (§10); `output_qk` (§11) | inputs 17–18, output 3, attr `qk_output` |
| **Later** | MLA quantized latent cache tuning; non-CUDA EPs | — |

Status: P0–P4 are implemented, except the `.Alias` registration. P5 is partially
implemented — the paged decode kernel with in-kernel dequantization (including `softcap`, sliding
window and `head_sink`) has landed (§8.5, §13), as has the sync removal and CUDA graph capture
(§4.7); the fused MLA backend has not.

Every phase must re-run the old-model tests with all new inputs absent, in addition to the
feature-specific tests. The compatibility regression test should serialize a model using only the
shipped opset-1 contract and run it against the extended kernel **without rewriting the graph**
(§4.2).

P0–P2 cover GPT-OSS, Qwen3, Gemma 2/3, Llama, Mistral and Phi. P3 and P5 are what make the op
competitive for throughput-oriented serving. P4–P5 add DeepSeek-V2/V3/R1.

P4 is deliberately split from P5: the schema work and the unfused reference are small, low-risk, and
unblock the test matrix, whereas integrating a fused MLA kernel is a large dependency decision
(§12.7, §20). Shipping the reference first means the fused kernel arrives with an oracle already in
place.

Note that MLA is folded into `PagedAttention` rather than given its own operator precisely because
the *only* differences are two attributes and a K/V aliasing rule (§12.2) — the layout, batching
model, and cache management are identical. That is the opposite of the GQA-vs-PagedAttention case in
§1, where the query rank and the cache contract genuinely differ.

## 20. Open Questions

1. ~~**Host-scalar inputs for `max_query_len` / `total_kv_tokens` (§18.4).** Adding them as optional
   inputs removes a per-step sync but leaks scheduler state into the graph. Is that acceptable?~~
   **Resolved in [§4.7](#47-cuda-graph-contract-and-attention_metadata):** no host input is needed to
   remove the sync, and an *exact* one would be actively unsafe — under CUDA graph replay no kernel
   `Compute` runs, so a host value is frozen at capture while `max_kv_len` grows every step. Dispatch
   comes from static shapes, extents from the static capacity bound, and every per-step quantity from
    device memory. `attention_metadata` survives only as optional replay-wide bounds: valid bounds
    preserve correctness, while an under-sized bound is a producer contract violation.
2. **`block_table == -1` semantics (§9.2).** Confirm "unmapped, masked out" rather than "invalid,
   error" — the former is required for sliding-window block eviction.
3. **Non-CUDA EPs.** Is `PagedAttention` a server-GPU-only op (CUDA, ROCm, TensorRT), or is a CPU
   reference implementation required? A CPU reference has real value as a test oracle even if it is
   never used in production. Stub kernels returning `NOT_IMPLEMENTED` are not an acceptable middle
   ground (§3.4).
4. **ORT-GenAI commitment.** Does the continuous-batching path in `onnxruntime-genai` commit to
   emitting `PagedAttention` (as opposed to a `block_table`-extended GQA)? This determines the
   priority of everything above.
5. **Ownership of the parity matrix (§13).** Who keeps the feature × backend table current, and is
   the KV-accessor refactor (§14.3) in scope for P2 or a follow-up?
6. **Which fused MLA backend (§12.7)?** FlashMLA is the closest fit but is SM90-only and adds a
   third-party dependency; FlashInfer MLA covers SM80+; TRT-LLM has its own. The choice determines
   the hardware matrix ORT can serve DeepSeek on and should be made before P5 starts.
7. **Does MLA need a non-absorbed *paged* path (§12.8)?** The proposal handles prefill-with-prefix by
   absorbing. If a workload shows the absorbed prefill FLOP inflation to be material, an in-op
   decompression path would require passing `W_UK` / `W_UV` into the operator — which this design
   deliberately avoids. Needs a measurement before it is reconsidered.
8. **MLA + quantized latent cache (§12.9).** FP8 on a 576-wide latent shared by 128 query heads has
   a different error profile from FP8 on a per-head cache. Accuracy validation is required before
   the combination is recommended, even though the schema supports it on day one.

## 21. Deferred Breaking Contract

Status: **deferred, not adopted.** [§4](#4-schema--the-compatible-contract) is the only normative
contract. This section records the breaking cache-format ideas that were evaluated, states why each
was rejected for opset 1, and preserves the analysis so it does not have to be redone if a merged or
sub-byte cache ever becomes a concrete requirement.

### 21.1 Why they are deferred

The original argument was that three of these changes cannot be expressed additively at any later
date, so they must land before the operator acquires an external emitter or never:

| Change | Why it cannot be additive |
|---|---|
| Merge `key_cache` + `value_cache` → `kv_cache` | Changes input arity and the aliasing contract |
| `kv_cache_out` becomes required | Changes output arity |
| Positions no longer implicit in `past_seqlens[b] + j` | Changes the meaning of an existing graph |

The first two hold. The third does not: [§4.8](#48-query_positions) shows that an optional
`query_positions` input expresses explicit positions additively, because absence keeps the legacy
derivation. That removes the only *model-coverage* item from the "now or never" list, and what
remains is physical cache-format cleanup with no feature behind it.

Weighed against that, the operator is already serialized as `com.microsoft::PagedAttention` opset 1,
and P0–P3 plus half of P5 are implemented and tested against that contract. Breaking it buys
expressibility for formats no ORT model uses today, at the cost of invalidating every already
serialized graph and every test. The decision is therefore:

> Treat the separate-cache representation as **permanent** for `com.microsoft::PagedAttention`
> opset 1. If a merged cache becomes a real requirement, introduce a separately versioned
> schema or a new operator name with a migration tool — do not change the meaning of inputs, outputs
> or attributes in place.

The complete deferred list:

- one merged `kv_cache` input containing K and V (§21.2);
- one required functional `kv_cache_out` instead of two optional aliasing outputs;
- removal of `kv_num_heads` in favor of `kv_cache.shape[2]`;
- quantization granularity inferred from scale shape, and zero points (§21.3);
- sub-byte logical types other than INT4 stored in `uint8` tensors; INT4 is implemented without
  reinterpreting existing tensor types (§21.4);
- inline scales or zero points packed into cache rows (§21.3, note);
- a physical `HND` cache layout (§21.6);
- renaming `local_window_size` to `window_size_left` / `window_size_right`, and the
  lookahead window (`window_size_right > 0`) that tree speculative decoding needs;
- a tree-attention ancestry mask, which `query_positions` deliberately does **not** provide (§4.8).

Everything else that was in the v2 proposal — `attention_metadata`, `query_positions`,
`kv_cache_layout`, `v_head_size`, `rotary_offset`, explicit quantization attributes — is expressible
additively and has been folded into §4.

---

### 21.2 Single `kv_cache` with a layout attribute

```
kv_cache : (num_blocks, block_size, kv_num_heads, kv_pack_dim)
```

| `kv_cache_layout` | `kv_num_heads` | `kv_pack_dim` | K slice | V slice |
|---|---|---|---|---|
| `"KV_CONCAT"` | `H` | `head_size + v_head_size` | `[0, head_size)` | `[head_size, +v_head_size)` |
| `"LATENT"` (MLA) | `1` | `kv_lora_rank + qk_rope_head_dim` (576) | `[0, kv_pack_dim)` | **`[0, v_head_size)`** |

`"KV_CONCAT"` covers MHA, GQA, and the asymmetric-head-size case (`v_head_size != head_size`) in one
rule. `"LATENT"` is the MLA case where the V view *overlaps* the K view rather than following it.

This is the layout vLLM's FlashAttention, FlashInfer and Triton backends converged on
(`(num_blocks, num_kv_heads, block_size, 2 * head_size)` in their head-major ordering), and
TensorRT-LLM parameterizes the same axis as `kv_factor ∈ {1, 2}`
(`kv_cache_manager_v2.py`, `CacheType::kSELFKONLY`). A hard-coded `2` axis — the shape this document
previously implied — cannot express either MLA or asymmetric K/V and is rejected.

**Derived, not attributes.** `k_head_size` is always `query.shape[-1] / num_heads`, including for
MLA where `query` is the 576-wide nope‖rope concatenation. `v_head_size` is derivable as
`kv_pack_dim - k_head_size` under `"KV_CONCAT"` but **must** be given under `"LATENT"` (it is
`kv_lora_rank`; 512 cannot be recovered from `kv_pack_dim = 576` and `k_head_size = 576`).

**No explicit `k_offset` / `v_offset`.** They add nothing a named layout does not already determine,
and they cannot express the part that actually matters: the *write* path differs between the two
layouts. Under `"KV_CONCAT"` both `key` and `value` are supplied and scattered into disjoint regions
of the row. Under `"LATENT"` there is no separate V to write — `value` is **absent** and the V region
aliases bytes already written by the K store. With raw offsets an implementation would have to infer
"the ranges overlap, therefore skip the V write," which is implicit, easy to get wrong, and gives
shape inference no way to reject `value` being present. Named layouts also require no range/overlap
validation, and can grow new members later (e.g. an alignment-padded or scale-interleaved variant)
without having locked the operator into a byte-layout contract.

This makes §12.2's "V aliases K" a layout selection rather than a schema fork. §4 achieves the same
effect additively with `kv_cache_layout="LATENT"` over the *separate* caches, at the cost of not
covering the asymmetric-K/V and packed-quant cases — which is why those are restricted to `LATENT`
in §12.3.

**Performance is not the motivation.** There is no meaningful kernel-level gain from merging the two
pools for non-MLA models — vLLM splits the merged tensor back into two strided views before every
kernel call. The merge buys *expressibility* (MLA, asymmetric K/V, packed quant formats) and one
fewer aliased graph edge. The KV-transfer and allocator-packing benefits that motivate it in vLLM
and TensorRT-LLM do not apply to ORT, which does not do disaggregated prefill and does not own the
block pool. That thin margin is what makes the merge deferrable.

### 21.3 Quantization: granularity from scale shape

`k_quant_type` / `v_quant_type` would be removed; granularity read off the scale tensor instead:

| `k_scale` shape | Granularity |
|---|---|
| absent | not quantized |
| `()` or `(1,)` | per-tensor |
| `(kv_num_heads, head_size)` | per-channel |
| `(num_blocks, block_size, kv_num_heads)` | per-token |
| `(num_blocks, kv_num_heads)` | per-block |

One source of truth instead of two that can disagree, and it extends to per-token/per-block without
new enum values. This also drops the vestigial middle `1` in v1's `(kv_num_heads, 1, head_size)`.
K and V may use different granularities independently.

`k_zero_point` / `v_zero_point` are new and optional, same shape as the corresponding scale, for
asymmetric integer quantization. Absent ⇒ symmetric (the current behavior). These are the inputs an
**unsigned** logical cache type would need: §8.3.1 keeps `k_cache_dtype` / `v_cache_dtype` restricted
to signed, zero-symmetric types precisely because they do not exist yet, and §8.3.1 also shows that
adding them is not free — a non-zero zero point breaks the decode kernel's scale folding and
introduces correction terms in both the QK and PV products.

> Note: vLLM's DeepSeek V3.2/V4 formats store scales **inline in the cache row** rather than in a
> separate tensor (`fp8_ds_mla` = 512 NoPE + 16 scale + 128 RoPE = 656 B; DeepSeek-V4 = 448 + 128 +
> 8 = 584 B), so one page read fetches data and scale together. The shape-derived rule above covers
> the separate-tensor case only. If an inline format is ever needed it should be added as a
> `kv_cache_layout` member, not by overloading the scale inputs.

### 21.4 `k_cache_dtype` / `v_cache_dtype` for sub-byte caches

**The attributes and the `"int4"` value are implemented in §4.5 and §8.** Portable paged decode and
gather read packed INT4 caches. The H256/group-6 single-token and speculative XQA specializations
also read them for FP16 queries when K and V use `PER_CHANNEL` scales and scale folding is enabled;
other INT4 configurations use the portable paths. Other sub-byte values remain deferred.
A `k_cache_bit_width` / `v_cache_bit_width` pair would be redundant against the cache tensor's
element type for native formats and could not distinguish INT4 from FP4.

For `int8` and `float8e4m3fn` each cache tensor's own element type is the logical type and its
corresponding cache-dtype attribute stays `""`. Sub-byte needs more:

- ORT's CUDA EP has no usable 4-bit tensor element type, so storage must be `uint8`.
- `kv_pack_dim` then counts **storage bytes**, and the logical head width is unrecoverable.
- Bit width alone is insufficient: `int4` and `float4e2m1` are both 4 bits with entirely different
  decode math. Keeping K and V independent supports formats where they use different precisions.

| `k_cache_dtype` / `v_cache_dtype` | Storage elem type | Packed logical width |
|---|---|---|
| `""` | corresponding cache tensor type | unchanged |
| `"float16"`, `"bfloat16"`, `"int8"`, `"float8e4m3fn"` | the same type, named explicitly | unchanged |
| `"int4"`, `"float4e2m1"` | `uint8` | logical width / 2 |
| `"int2"` | `uint8` | logical width / 4 |

Only the `"int4"` sub-byte row is implemented, and only for `SEPARATE` caches. The merged and
latent packed layouts discussed below remain proposals.

where `E = head_size + v_head_size` under `"KV_CONCAT"`, or `kv_pack_dim`'s logical width under
`"LATENT"`. Packing order must be specified or implementations will diverge: **logical element `2i`
occupies the low-order bits of byte `i`**, element `2i+1` the high-order bits. The storage type is
`uint8` for all of these, but the *logical* values stay signed: a 4-bit code is written as `q + 8`
and read back as `nibble - 8`, matching MLAS's `S4` packing, so the dequantization remains
`q_signed * scale` with no zero point (§8.3.1). `"uint4"` / `"uint2"` are not members and cannot be
until `k_zero_point` / `v_zero_point` (§21.3) exist.

### 21.5 Tightened / clarified

- **`kv_cache_out` is required.** As an optional output it is a dead-code-elimination hazard: the
  cache mutation is a side effect, so a graph in which the output is unconsumed is legal but the node
  is not removable. Making it required removes the ambiguity. §4 keeps the optional outputs and
  instead recommends registering the alias on the kernel def (§4.4).
- **`window_size_left` / `window_size_right`** replace `local_window_size`, matching FlashAttention's
  own parameter names and removing the current off-by-one ambiguity (`local_window_size - 1` is what
  actually reaches the kernel). `window_size_right = 0` expresses causal; `> 0` expresses the
  bidirectional-lookahead window that speculative decoding needs. §4.5 keeps `local_window_size`
  with its established "W positions including the current token" semantic; the lookahead window is
  deferred with the rename.
- **`block_table == -1`** means unmapped and fully masked, not an error (§9.2, §20.3).
  *Adopted in §4.3, not breaking.*

### 21.6 `kv_layout`

`"NHD"` (default) is `(num_blocks, block_size, kv_num_heads, kv_pack_dim)`; `"HND"` is
`(num_blocks, kv_num_heads, block_size, kv_pack_dim)`.

NHD is the default and the only value implemented, because ORT's Flash backend requires it:
`flash_api.h` documents the paged `kcache`/`vcache` as
`num_blocks x page_block_size x num_heads_k x head_size`, and `paged_attention_impl.cu` hands the
cache straight to `flash::mha_varlen_fwd`. NHD also keeps the per-channel scale index trivial (the
innermost dimension is the channel).

HND has real but modest advantages on the read path — a head's page tile is one contiguous run,
which helps alignment/vectorization when `head_size * sizeof(T)` is not a multiple of 16, and suits
1-D TMA bulk copies. It is worse on the write path, where NHD gives one contiguous store per token.
Some kernels require one or the other (vLLM's AITER assembly path needs independently contiguous K
and V; trtllm-gen backends report `get_required_kv_cache_layout() == "HND"`), which is why the
attribute exists at all. **For MLA the two are identical**, since `kv_num_heads == 1`.

### 21.7 Migration sketch, if a versioned successor is ever needed

| opset 1 (§4) | Successor |
|---|---|
| `key_cache`, `value_cache` (inputs 3, 4) | single `kv_cache` (input 3) with `kv_pack_dim = 2 * head_size` |
| `key_cache_out`, `value_cache_out` | single required `kv_cache_out` |
| `kv_num_heads` attr | drop — read `kv_cache.shape[2]` |
| `local_window_size = w` | `window_size_left = w`, `window_size_right = 0` |
| `k_quant_type` / `v_quant_type` | drop — infer from `k_scale` / `v_scale` shape |
| `k_scale` shape `(kv_num_heads, 1, head_size)` | `(kv_num_heads, head_size)` |

Implementation impact is concentrated in `ReshapeAndCache` (one packed row per token instead of two
scattered writes), the cache-read stride arithmetic in the P5 decode kernel (innermost stride becomes
`kv_pack_dim`, and the V base gains `k_head_size`), and the two K/V pointer derivations handed to
Flash and MEA, which become strided views over one tensor.

Every row above is mechanical and scriptable, which is the other reason none of it is urgent: a
migration tool over serialized graphs is cheap compared with breaking a shipped contract in place.

### 21.8 Disposition

| Change | Compatible extension? | Disposition |
|---|---|---|
| §21.2 merged `kv_cache` | **No** | Deferred to a versioned successor |
| §21.5 required `kv_cache_out` | **No** | Deferred; §4.4 registers the alias instead |
| §21.3 scale-shape granularity, zero points | Yes | Deferred — explicit attributes in §4.5 are preferred while only two granularities exist |
| §21.4 `k_cache_dtype` / `v_cache_dtype` | Yes | **Implemented**, including packed INT4; other sub-byte values remain deferred |
| §21.6 `kv_layout` | Yes | Deferred until a backend requires `HND` |
| §21.5 `window_size_*` rename | Yes, with deprecated aliases | Deferred with the lookahead window |
| `attention_metadata` | Yes | **Adopted, redesigned** — §4.7 |
| `query_positions` | Yes | **Adopted** — §4.8 |
| `kv_cache_layout`, `v_head_size`, `rotary_offset` | Yes | **Adopted** — §4.5, §12 |
