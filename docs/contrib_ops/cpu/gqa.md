# GroupQueryAttention CPU Implementation Notes

This document describes the current CPU implementation of the `com.microsoft.GroupQueryAttention` operator in ONNX Runtime, with emphasis on quantized KV-cache execution.

## Scope

The CPU GroupQueryAttention kernel is implemented in:

- `onnxruntime/contrib_ops/cpu/bert/group_query_attention.cc`
- `onnxruntime/contrib_ops/cpu/bert/gqa_attention_base.h`
- `onnxruntime/contrib_ops/cpu/bert/group_query_attention_helper.h`

Quantized KV-cache GEMM helpers are implemented in MLAS:

- `onnxruntime/core/mlas/inc/mlas_qkv_quant.h`
- `onnxruntime/core/mlas/lib/qkv_quant.cpp`
- `onnxruntime/core/mlas/lib/qkv_quant_kernel_avx2.cpp`
- `onnxruntime/core/mlas/lib/qkv_quant_kernel_avx512vnni.cpp`
- `onnxruntime/core/mlas/lib/qkv_quant_kernel_neon.cpp`
- `onnxruntime/core/mlas/lib/flashattn_qkv.cpp` (quantized-KV flash attention tiled kernel)

The non-quantized (FP32 and FP16 cache) flash attention kernel is implemented in:

- `onnxruntime/contrib_ops/cpu/bert/grouped_flash_attention.h` / `.cc` (`RunGroupedFlashAttention`)

On ARM64 with FP16 arithmetic it reads FP16 caches in decode with MLAS kernels that accumulate in FP32:

- `onnxruntime/core/mlas/inc/mlas.h` (`MlasHalfAttnQK`, `MlasHalfAttnPV`, `MlasHalfAttnAccelerationSupported`)
- `onnxruntime/core/mlas/lib/halfattn.cpp` (dispatch and portable loops)
- `onnxruntime/core/mlas/lib/halfattn_kernel_neon_fp16.cpp` (FCVTL widen + FP32 FMLA)
- `onnxruntime/core/mlas/lib/halfattn_kernel_neon_fhm.cpp` (FEAT_FHM FMLAL for `Q*K'`)

The operator schema itself is defined in:

- `onnxruntime/core/graph/contrib_ops/contrib_defs.cc`

Relevant tests and benchmarks are in:

- `onnxruntime/test/contrib_ops/group_query_attention_op_test.cc`
- `onnxruntime/test/python/transformers/test_gqa_cpu_quantized.py`
- `onnxruntime/test/python/transformers/test_gqa.py`
- `onnxruntime/test/mlas/unittest/test_qkv_quant.cpp`
- `onnxruntime/test/mlas/unittest/test_halfattn.cpp`
- `onnxruntime/test/mlas/bench/bench_qkv_quant.cpp`

This document focuses on runtime behavior on the CPU Execution Provider, not on the full operator schema.

## High-Level Execution Flow

At a high level, the CPU kernel executes GroupQueryAttention in these stages:

1. Validate attributes, input ranks, cache shapes, sequence lengths, and optional scale tensors.
2. Prepare query, key, and value views, including packed QKV input handling when applicable.
3. Apply rotary embeddings when requested.
4. Build or extend the present K/V cache.
5. Compute QK attention scores.
6. Apply attention bias, local-window masking, causal masking, softcap, and softmax.
7. Compute softmax-times-V and write the output tensor.
8. Return present K/V cache tensors.

The non-quantized and quantized paths share the surrounding validation, masking, softmax, and output flow. Their main difference is how the K/V cache is stored and read during QK and SV GEMMs.

Both the non-quantized and quantized paths have two execution strategies:

- **Naive (full materialization)**: Computes the full `[S, T]` attention score matrix, applies masking and softmax, then computes the SV product. Simple but memory-intensive for long sequences.
- **Flash Attention (tiled, online softmax)**: Processes K/V in L2-cache-sized blocks using the online softmax algorithm (Milakov & Gimelshein, 2018). Avoids materializing the full attention matrix, reducing peak memory from O(S×T) to O(S×Bc) per head. Multi-threaded via the MLAS thread pool.

The quantized path uses `MlasFlashAttentionQuantizedKV` (`flashattn_qkv.cpp`); the non-quantized FP32 and FP16 path uses `RunGroupedFlashAttention` (`grouped_flash_attention.cc`). Both use online softmax and split the KV cache across threads in decode; the non-quantized kernel also shares each cache tile between all query heads of a KV head.

The flash path is selected by default when conditions are met (see below). Set `ORT_GQA_DISABLE_FLASH_ATTENTION=1` to force the naive path (applies to both the quantized and non-quantized paths).

## Supported Cache Modes

### Non-quantized cache

When `k_quant_type` and `v_quant_type` are `NONE`, `kv_cache_bit_width` must be `0`. The past and present K/V tensors use the same floating-point element type as the kernel specialization.

### Quantized cache

When quantization is enabled, `k_quant_type` and `v_quant_type` must match and may be:

- `PER_TENSOR`
- `PER_CHANNEL`

The CPU quantized path supports:

- `kv_cache_bit_width = 8` for signed INT8 cache values
- `kv_cache_bit_width = 4` for signed INT4 cache values packed into `uint8`

The scale inputs are always `float` tensors:

- `PER_TENSOR`: `k_scale` and `v_scale` each contain exactly one element
- `PER_CHANNEL`: each scale tensor contains `kv_num_heads * head_size` elements

For per-channel scales, each KV head uses a contiguous `head_size` scale slice. For per-tensor scales, all heads share the single scale value.

## Quantized Cache Layout

The past and present KV cache tensors use BNSH layout:

- `batch_size`
- `kv_num_heads`
- `cache_sequence_length`
- `head_size`

For INT4, two signed 4-bit values are stored in each byte. The packed head dimension is `ceil(head_size / 2)` bytes. For INT8, the packed head dimension is `head_size` bytes.

During quantized execution, new key/value vectors are quantized on write into the present cache. Existing past-cache data and newly written present-cache data are then consumed by MLAS quantized GEMM helpers.

## Windowed (Sliding-Window) KV Cache

`sliding_window_cache=1` makes the past/present buffers window-sized instead of full-length, and
makes the operator responsible for eviction. This section is the normative description of the
layout the operator produces; the CUDA kernel implements the same contract, restricted to `C == W`
(see [Capacity constraints per execution provider](#capacity-constraints-per-execution-provider)).
`onnxruntime/contrib_ops/cpu/bert/group_query_attention.cc` is the CPU implementation.

### Notation

| Symbol | Meaning |
|---|---|
| `C` | Cache capacity: dimension 2 of `past_key` / `past_value`, and of `present_key` / `present_value`. |
| `W` | `local_window_size`. Must be `> 0`, and `C >= W`. |
| `T` | Absolute number of tokens processed so far by *this batch entry*, including this step: `seqlens_k[b] + 1`. |
| `S` | `sequence_length` of this step (1 for decode, more for prefill or speculative verification). |
| `L` | Number of KV positions resident in the cache after the step. |
| `G` | Eviction block size, `C - W + 1`. |

The layout is per batch entry. `T` is taken from `seqlens_k[b]`, not from the scalar
`total_sequence_length` input, which is only the batch maximum: for a ragged batch each entry gets
its own `L` and its own absolute row mapping.

`C` is chosen by the caller and is not derived from the model's maximum sequence length. Sharing the
past and present buffer does not change its meaning: `present_key` keeps the sequence dimension of
`past_key` rather than growing with `T`, so the same definition applies whether or not the two
tensors alias.

### Capacity constraints per execution provider

The formulas below are written for the general case `C >= W`, but an execution provider may accept
only part of that range. A configuration with `C < W` (equivalently, `W > C`) is invalid and the
CPU validator rejects it with `INVALID_ARGUMENT`.

| EP | Accepted capacity | `G` | Resulting `L(T)` |
|---|---|---|---|
| CPU | `C >= W` | `C - W + 1` | sawtooths between `W` and `C` |
| CUDA | `C == W` only | `1` | `min(T, C)` |

The CUDA kernel evicts the minimum number of rows on every step, which reproduces the contract
exactly when `G == 1` and only then, so it rejects `C > W` with an `INVALID_ARGUMENT` error rather
than returning a layout that disagrees with this document. This matches how the ONNX Runtime GenAI
model builder sizes windowed caches: no slack for CUDA, a small slack (16 entries) for CPU.

### Resident range

After a step, rows `[0, L)` of `present_key` and `present_value` hold the `L` most recent positions
in increasing position order, so row `i` holds absolute position `T - L + i`. Rows `[L, C)` are
unspecified and may hold stale data.

Retained positions are always physically contiguous starting at row 0. An implementation may use a
ring internally, but it must materialize this layout before returning, because there is no output
that reports a ring offset or head pointer.

`L` is a function of `T` alone:

```text
G = C - W + 1
L(T) = T                            if T <= C
L(T) = T - G * ceil((T - C) / G)    otherwise
```

so `min(T, W) <= L(T) <= min(T, C)`.

Two consequences matter for callers:

- The whole attention window is always resident, which is what makes cache-relative indexing exact:
  causal and local masks depend only on query/key distance, so translating coordinates leaves them
  unchanged. RoPE is applied from absolute positions before the translation.
- The cache is **not** kept full at `min(T, C)`. Eviction reclaims `G` positions at once instead of
  one position per step, so `L` sawtooths between `W` and `C` once the buffer has filled. Consumers
  that assume `L == min(T, C)` will misread the buffer whenever `C > W`.

Decoding one token at a time with `C = 6` and `W = 4` (so `G = 3`) walks the buffer like this. Each
character is one cache row, holding the absolute (0-based) position stored there; `A` is position
10, `B` is position 11, and `-` is a row that is unspecified at this point:

```text
 T   buffer   L(T)
 1   0-----    1
 2   01----    2
 3   012---    3
 4   0123--    4
 5   01234-    5
 6   012345    6    full
 7   3456--    4    evicts positions 0-2 as one block
 8   34567-    5
 9   345678    6    full
10   6789--    4    evicts positions 3-5 as one block
11   6789A-    5
12   6789AB    6    full
```

Reading the invariants off the picture: `L` never drops below `W = 4`, so the four positions a query
may attend to are always present; the rows written are always `[0, L)` with no wraparound; and row
`i` holds absolute position `T - L + i`, which at `T = 10` puts position `10 - 4 + 0 = 6` in row 0.
Compaction runs on 2 of these 12 steps rather than on every step, which is the `G`-step amortization
the slack above the window buys. Note also that a consumer assuming `L == min(T, C)` would expect
`123456` at `T = 7` and read every row at the wrong offset.

### Multi-token steps and speculative decoding

`L` depends only on `T`, never on how the tokens were split into steps. Processing tokens as one
step of `S` tokens therefore leaves exactly the layout that the same tokens would produce one at a
time. That chunk invariance is what lets a speculative-decoding verification step of `S` draft
tokens share a cache with ordinary single-token decoding.

Any `S >= 1` is accepted, including `S > C`. When a step would evict positions that its own earliest
query still has to read, the CPU kernel runs the step against a staging cache of `L(T - S) + S`
entries and writes back only the surviving tail, so correctness never depends on the step fitting
inside `C`.

For example, with `C = 6`, `W = 4`, a current length of `P = 8`, and a chunk of `S = 20` tokens,
the staging cache holds `L(P) + S = 5 + 20 = 25` entries while the chunk runs. The final length is
`T = 28`, so `L(28) = 4`; only the four rows for positions 24 through 27 are written back to the
real cache. This is the same result as processing those 20 tokens one at a time.

Without `query_seqlens`, `batch_size` must be 1 when `S > 1` and past context is present.
Supplying `query_seqlens` enables batched chunks with different valid lengths.

On CPU, sizing `C >= W + S - 1` keeps a whole `S`-token step inside the slack above the window: it
removes the staging copy in the common case and widens the range of rollbacks that are exact
(below). This is a CPU-only tuning knob — CUDA requires `C == W`, so every multi-token step there is
staged.

### Rejecting speculative tokens

To drop the last `k` tokens after rejecting draft tokens, re-run with the smaller
`total_sequence_length` and `seqlens_k` and leave the buffer untouched. No cache surgery is
required, because the surviving rows are a prefix of what is already there.

This is exact when

```text
L(T - k) == L(T) - k
```

which callers can evaluate directly from `T`, `C` and `W`. When it holds, rows `[0, L(T) - k)`
already hold precisely the positions the shorter layout expects, at the row indices it expects.

When it does not hold, the rollback crossed an eviction boundary: the shorter layout needs positions
that have already been discarded, and the window has to be re-materialized (there is no way to
recover evicted keys). Continuing to run in that state silently reads misaligned keys, so callers
must check rather than assume. Using the trace above with `T = 12` and `L = 6`, rejecting `k = 2`
gives `L(10) = 4 == 6 - 2` and is exact, while rejecting `k = 3` gives `L(9) = 6 != 6 - 3` and is
not: positions 3 to 5 are gone.

### CPU implementation notes

Resident entries live at `[0, end)` and new entries are appended at `end`, where `end` is `L`
evaluated at the pre-step length. A step therefore only moves memory when the append would run past
`C`; at that point the surviving entries are compacted to the front in one `memmove` per
`(batch, kv_head)` slice, reclaiming `G` rows at once. Compaction runs once every `G` decode steps
instead of on every step, which is what the slack above the window buys. At `C == W`, `G == 1` and
every step compacts.

`end` is a pure function of the absolute past length, so the kernel carries no state across `Run()`
calls; the cache buffer remains the only state between steps.

`attention_bias` is unaffected by the windowed cache. Its last dimension stays
`total_sequence_length` and is indexed by absolute key position: it is not reduced to `C` and not to
`W`. The kernel converts the per-batch absolute origin of the resident range into a column offset
into the bias (`seqlens_k[b] - cache_seqlens_k[b]`) and reads only the resident columns. Batch
entries at different absolute lengths therefore get different bias offsets.

Constraints specific to `sliding_window_cache=1` on CPU:

- `local_window_size > 0` and `C >= W`.
- `past_key` and `past_value` must be present, and the `present_key` / `present_value` outputs are
  required.
- A shared KV layout (`key` / `value` folded into `query`) is rejected.
- `qk_output` is not implemented.
- For quantized caches, `head_size` must be a multiple of 16 for 8-bit and of 32 for 4-bit, because
  the compaction and staging copies move whole rows with vectorized loads.

## Right-Padded Prefill Chunks

Fixed-shape execution runs every prefill chunk with one `sequence_length = S`, so the last chunk is
padded: only its first `Q` rows are real tokens and the padding rows follow. The optional
`query_seqlens` input (input 16, a `(batch_size,)` int32 tensor) gives `Q` for every batch entry. The
CPU kernel supports it with a full-length or a windowed (`sliding_window_cache=1`) cache, with and
without a quantized cache, and on both the naive and the flash paths. The operator contract is in the
schema and in the [CUDA notes](../cuda/gqa.md#right-padded-prefill-chunks); this section covers what
is specific to the CPU kernel.

### Length inputs

For batch entry `b`, let `T = seqlens_k[b] + 1` be the number of tokens in the cache after the step,
`Q = query_seqlens[b]`, and `P = T - Q` the number of tokens cached before the chunk. The scalar
`total_sequence_length` is only an upper bound of the absolute `T`. The cache capacity is a valid
value only while every `T` is at most that capacity; a windowed cache may serve much longer
sequences. The scalar is not used to tell a first chunk from a later one and it does not determine `P`.

| Chunk (prompt of 300, `S=128`, capacity 512) | `P` | `Q` | `seqlens_k` | `query_seqlens` | `total_sequence_length` |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 128 | 127 | 128 | 512 |
| 1 | 128 | 128 | 255 | 128 | 512 |
| 2 (last, padded) | 256 | 44 | 299 | 44 | 512 |
| decode (`S = 1`) | 300 | 1 | 300 | omitted | 512 |

`attention_bias`, when present, has shape `(batch_size or 1, num_heads or 1, S, total_sequence_length)`
and the kernel reads its first `T` columns. `position_ids` has `S` entries per batch entry and every
entry is honoured, also for the first chunk (`P = 0`), whereas a first prompt without `query_seqlens`
reads only `position_ids[0]`. The entries of the padding rows are ignored but must be valid indices
into the rotary caches.

Without `query_seqlens` nothing changes: `Q = min(S, T)`, the past length is
`seqlens_k + 1 - sequence_length`, and `total_sequence_length` keeps telling a first prompt from a
later chunk.

### Validation

The CPU kernel reads `query_seqlens` on the host and rejects every violation with
`INVALID_ARGUMENT` instead of clamping it (the CUDA kernel clamps, because its values live on the
device). Besides the shape, the kernel requires:

- `causal=1`, `past_key` / `past_value` present, and the `present_key` / `present_value` outputs;
- new key/value with `kv_sequence_length == sequence_length`;
- `T >= 1`, `0 <= Q <= min(S, T)` and `T <= total_sequence_length` for every batch entry;
- for a cache that is not windowed, the `P` cached tokens in `past_key` / `past_value` (`P` is at most
  their sequence dimension, so a cache that grows between steps may bind shorter past buffers than
  present buffers) and room for the whole padded chunk: `P + S <= C`, where `C` is the sequence
  dimension of `present_key`.

Batched multi-token chunks may have different `Q`. An entry with `Q == 0` is idle: its cache is
already populated, its `seqlens_k` stays unchanged, and all its output rows must be ignored.
Single-token steps also honor the input, with `Q` equal to 0 or 1.

### Effect on the cache and attention

The kernel passes the per-entry past length `P` to the attention code in place of
`seqlens_k + 1 - sequence_length`:

- Only the `Q` valid new rows are copied (or quantized) into the KV cache, at rows `[P, T)`. Padding
  rows never overwrite resident rows and never run past the end of the cache, which matters when the
  cache is already close to its capacity. Cache rows at or beyond `T` are unspecified.
- The causal and local-window masks and the flash block ranges use `P` as the offset of the first
  query row. Attention computes only the `Q` valid query rows; output rows `[Q, S)` are unspecified.
- Transpose and RoPE process only valid rows. The default RoPE position of query row `s` is `P + s`.
- `output_qk`, when requested, keeps the shape `(batch_size, num_heads, S, total_sequence_length)`.
  For batch entry `b` the columns `[T, total_sequence_length)` are zero.
- Windowed planning (`PlanWindowedKvCache`) evaluates `end_before = L(P)` and `end_after = L(P + Q)`,
  so a padded chunk evicts exactly what the same `Q` tokens would evict unpadded, the staging cache
  (when the step needs one) holds `L(P) + Q` rows, and the resulting layout is identical to the
  unpadded run.

The physical tensor shape and head, batch, output and bias strides still use `S`, not `Q`.
The flash paths share a causal offset only when both the total and past lengths match across
entries. This matters when an idle entry and an active entry have the same resident KV count.
These optimizations are inside GQA; they do not skip upstream Q/K/V projection nodes.

For example, prompts of lengths `[513, 1025]`, `S = 512`, `W = 512` and `C = 1023` use:

| Chunk | `Q` | Absolute `T` | Resident lengths `L` |
|---|---|---|---|
| 1 | `[512, 512]` | `[512, 512]` | `[512, 512]` |
| 2 | `[1, 512]` | `[513, 1024]` | `[513, 512]` |
| 3 | `[0, 1]` | `[513, 1025]` | `[513, 513]` |

Eviction must not discard the 511 preceding tokens needed by the first valid query of a chunk;
staging preserves them until attention finishes. The third chunk has equal resident totals but
different past lengths `[513, 512]`, and the first entry must not append or process any query rows.

## Naive Path: QK GEMM + Softmax + SV GEMM

The naive (full materialization) path executes attention as three separate stages:

### QK GEMM

The QK stage computes:

```text
attention_scores = scale * query * K_cache^T
```

For quantized K cache, the CPU path calls `MlasQKGemm` with:

- FP32 query input `A`
- packed quantized K cache `B`
- a scalar or per-channel K scale buffer
- FP32 attention score output

The default MLAS contract is exact with respect to the FP32 query operand: only the K cache is dequantized on the fly. The query row is not quantized by default.

### Softmax and Masking

After QK GEMM, the CPU path applies the same attention-score processing used by the non-quantized path, including supported combinations of:

- attention bias
- causal masking
- local-window masking
- softcap
- smooth softmax / head sink
- optional QK output capture

The quantized cache mode does not change these score-processing semantics.

### SV GEMM

The SV stage computes:

```text
output = attention_probs * V_cache
```

For quantized V cache, the CPU path calls `MlasSVGemm` with:

- FP32 attention probabilities `A`
- packed quantized V cache `B`
- a scalar or per-channel V scale buffer
- FP32 output tile

As with QK GEMM, the default MLAS contract preserves the FP32 left-hand operand and dequantizes only the cached V values on the fly.

## Quantized Flash Attention Path

The quantized flash attention path (`MlasFlashAttentionQuantizedKV`) processes K/V in blocks with online softmax, fusing QK, masking, softmax, and SV into a single tiled loop. This avoids the O(S×T) memory allocation for the full attention matrix.

### Algorithm

For each (batch, head, q_block) tile:

1. **QK GEMM** — `MlasQKGemm` on a block slice of quantized K cache (Bc rows at a time)
1b. **Attention bias** — Add the corresponding tile of the bias tensor (if present) to QK scores
2. **Causal + local window masking** — Set masked positions to −∞ before softmax
3. **Online softmax** — Track running max `m` and sum `l`, rescale accumulated output with `exp(m_old − m_new)`
4. **Fused SV accumulate** — `MlasSVGemm(..., Beta=1.0)` dequantizes V on the fly and accumulates `softmax(QK_block) × V_block` into the output in a single pass (no intermediate FP32 buffer)
5. **Finalize** — Normalize accumulated output by `1/l` after all KV blocks are processed

### Activation Conditions

The flash path is selected when ALL of the following hold:

- `ORT_GQA_DISABLE_FLASH_ATTENTION` environment variable is not set (or set to `0`)
- `total_sequence_length > 1`
- No softcap
- No smooth softmax
- No head sink
- No output QK capture

Attention bias is fully supported in the flash path (applied per-tile after QK GEMM). The bias tensor shape `[B|1, N|1, S, T]` supports broadcast along both batch and head dimensions.

When any condition is not met, the kernel falls back to the naive full-materialization path.

### Block Size Selection

Block sizes are chosen based on L2 cache size:

- `kv_block_size (Bc)`: Sized so that a full KV block's scores + dequantized V fit within L2. Typical values: 128–256.
- `q_block_size (Br)`: Sized for the query tile. Typical value: 64.

### Threading

The flash kernel parallelizes across `(batch, head, q_block)` tiles using the ORT intra-op thread pool. Each thread gets a private working buffer containing space for:

- `l[Br]` and `m[Br]` — running softmax statistics
- `scores[Br × Bc]` — QK scores for current KV block
- `temp_output[Br × H]` — accumulated output

The V dequantization temp buffer was eliminated by fusing dequantization into `MlasSVGemm` with `Beta=1.0` (accumulate mode). This reduces per-thread buffer size by `Bc × H × 4` bytes (e.g., 64 KB for Bc=128, H=128).

### Flash Decoding (Decode Optimization)

For decode steps (`sequence_length == 1`), the standard `(batch, head, q_block)` partitioning yields only `batch × num_heads` tasks, which can underutilize thread pools on machines with many cores (e.g., 96 threads with batch=1, num_heads=32 produces only 32 tasks).

When `batch × num_heads < thread_count` and `kv_chunk_count > 1`, the kernel switches to a **flash decoding** strategy that also partitions along the KV sequence dimension:

- **Phase 1** (parallel over `batch × num_heads × kv_chunk_count` tasks): Each thread computes partial attention for one KV chunk, producing per-chunk `(m, l, S_exp × V)` stored in a partials buffer.
- **Phase 2** (parallel over `batch × num_heads` tasks): Merge partials using log-sum-exp rescaling: `output = Σ_c(exp(m_c − m_global) × partial_c) / Σ_c(exp(m_c − m_global) × l_c)`.

The partials buffer is allocated alongside the per-thread scratch in a single allocation:
- Per-thread scratch: `scores[Bc]` (one float per KV block element)
- Partials: `batch × num_heads × kv_chunks × (2 + H)` floats (m, l, and partial output per chunk)

## Non-Quantized Flash Attention Path (Grouped)

The non-quantized path (`ApplyAttentionGrouped` in `gqa_attention_base.h`, kernel `RunGroupedFlashAttention` in `grouped_flash_attention.cc`) serves FP32 and FP16 caches. It is portable C++ on MLAS SGEMM, MLAS FP16 conversion, and the ORT thread pool, plus MLAS's FP32-accumulating FP16 kernels (`MlasHalfAttnQK` / `MlasHalfAttnPV`) for FP16 decode on ARM64 with FP16 arithmetic.

### Algorithm

New K/V rows are first appended to the present cache (parallel over batch × kv_heads). Then, per task:

1. A task owns one (batch, KV head) pair, a block of query tokens and a chunk of the cache. Its rows are the (token, head) pairs of all `num_heads / kv_num_heads` query heads that read this KV head, so the group's heads form the GEMM M dimension.
2. The cache is walked in tiles of 128 rows. Each tile is copied (FP32) or converted (FP16) once into an FP32 scratch tile and, when a GEMM row block has more than one query row, packed once as the GEMM B operand, then used by every GEMM row block (up to 8 blocks of 128 rows) of the task. One-row blocks (decode with `num_heads == kv_num_heads`) skip the packing so MLAS uses its single-row kernels, which take no alpha: the scale is applied to the query when `|scale| <= 1` and to the finished QK dots otherwise, so applying it can't overflow where the scaled dot is finite. A KV head is therefore read once per task, not once per query head.
   For FP16 caches where `MlasHalfAttnAccelerationSupported()` (ARM64 with FP16 arithmetic), steps of at most 16 query rows (`sequence_length * num_heads / kv_num_heads`, i.e. decode; with `query_seqlens`, the longest valid prefix counts instead of `sequence_length`) skip the copy: `MlasHalfAttnQK` and `MlasHalfAttnPV` read each FP16 tile in place, widen it in registers (FCVTL) and accumulate in FP32; on CPUs with FEAT_FHM, `Q*K'` multiplies the FP16 query and key directly with FMLAL, which gives the same FP32 scores. Larger steps convert each tile once, which is faster once enough query rows share it.
3. **QK GEMM** with the scale as alpha, then per row: softcap, attention bias (with the windowed-cache offsets), and the causal / local-window bounds of that row's token. Tiles outside a block's bounds are skipped.
4. **Online softmax** in FP32 keeps the maximum `m`, an exponential scale `c`, and scaled sums
   `l = sum(exp(score - m)) / c` and `acc = sum(exp(score - m) * V) / c`.
   Before each tile, the next bound is at least `old_l * old_c * exp(old_m - new_m) + valid_rows`.
   Rounding this bound up to a power of two makes its log cheap and lets most tiles skip accumulator
   rescaling. The log of the bound is folded into the existing exp pass, rather than multiplying all
   probabilities in another pass. Finalization divides by the scaled `l`.
   Very small probabilities retain exp-then-scale with the actual denominator to avoid additional
   underflow. Split weights include each split's scale and are normalized before multiplying its
   bounded output. With smooth softmax or `head_sink`, `m` starts at the sink logit; the sink term
   `exp(sink - m) / c` joins the denominator only once, after merging.
   Scaling probabilities before they multiply V (here and in the FP32 GEMV decode kernel) avoids large
   unnormalized sums. A probability too small for FP32 (below about `2^-150`, or `2^-126` with denormals
   flushed to zero) rounds to zero first, so its term is lost even where its product with a huge V would
   be representable; many such terms can add up to more than the output's rounding error. Where finite
   inputs round past the FP32 maximum in the final normalization or the split merge, the output is
   clamped to the maximum. The `P × V` accumulation of a tile isn't: with values within a few ULPs of the
   FP32 maximum it can still round to inf, which stays inf even if a later tile's larger score would
   have scaled it down.
5. **SV GEMM** accumulates `P × V_tile` into the row accumulators. Masked columns of a tile get zero weight but stay in the GEMM, so a NaN or infinite V row reaches every row of a GEMM row block that multiplies its tile, including rows that don't attend it. Which rows those are depends on the tiling, and so on the thread count; on the naive path such a row reaches every row.
6. **Finalize**: divide by `l`, folding in the smooth-softmax or `head_sink` logit, and write the rows (converted back to FP16 for FP16 outputs). Rows past `query_seqlens` are not written.

### Work split and split-KV decode

Tasks take as many GEMM row blocks as possible while there are still at least as many tasks as threads, so prefill loads each tile once for many query rows. When there are fewer tasks than about 4 per thread (2 for prefill-sized tasks), typically in decode or with few KV heads, caches whose attendable part `T` (with `local_window_size`, from the first query token's window on) is longer than 512 rows are split into at most `ceil(T / 512)` chunks, each a multiple of 128 rows except the last. Each chunk keeps its own `(m, l, acc)` state and a second parallel pass merges the chunks with a log-sum-exp reduction; a chunk whose softmax sum is NaN still takes part, and a chunk without mass joins with weight 0, so NaN scores, and NaN or infinite values at zero weight, propagate as they do without a split. Because the token blocks and the cache splits depend on the thread count, outputs can differ in the last bits between intra-op thread counts (about 1e-7 for FP32, one or two ULPs for FP16); at a fixed thread count they are deterministic. Planning arithmetic uses `std::ptrdiff_t` over the int32 lengths.

### Activation Conditions

The grouped path is used when ALL of the following hold. Otherwise FP32 steps that are causal, with `total_sequence_length > 1` and no softcap, smooth softmax or head sink, run the MLAS FP32 flash path (`MlasFlashAttentionGQA` in `flashattn_gqa.cpp`: a tiled kernel for prefill and a GEMV kernel for single-token decode), and everything else runs the naive path:

- No quantized KV cache (`k_quant_type == NONE`)
- `ORT_GQA_DISABLE_FLASH_ATTENTION` is not set (or set to `0`)
- No output QK capture
- `local_window_size != 0`
- `present_key` and `present_value` are provided, or the cache is read only (`kv_sequence_length == 0` with both present outputs omitted)
- Not FP32 single-token decode with `num_heads == kv_num_heads` on a non-x64 CPU, ARM64EC included. MLAS has no single-row kernel for the grouped kernel's `Q*K'` product there, and its GEMV decode kernel is faster for that step. On x64, GEMV is retained for up to 2048 cached rows when the batch's K and V footprint over those rows is at most 16 MiB and no local window is requested. This protects warm-cache latency for short ungrouped steps without rerouting FP16, grouped heads, windowed attention, larger cache footprints, or long contexts. Windowed steps keep the grouped kernel, which skips masked cache rows instead of reading the whole range before masking it.
- For FP16 caches where MLAS has FP16 GEMMs (ARM64 with FP16 arithmetic): at least 2 query heads per KV head, and either a decode-sized step (at most 16 query rows, `sequence_length * num_heads / kv_num_heads`, counting only the longest valid prefix with `query_seqlens`) with at least 4096 attended cached rows (`total_sequence_length`, capped at `local_window_size`), or a larger step on a CPU with FEAT_FHM. Other FP16 steps keep the naive path there; see [FP16 caches on ARM64](#fp16-caches-on-arm64).

Causal and bidirectional attention, local windows, softcap, attention bias, smooth softmax, head sink, rotary embeddings, packed QKV, ragged and right-padded batches, shared and separate past/present buffers, and the sliding-window cache are all supported.

### FP16 caches on ARM64

Where MLAS has FP16 GEMMs (ARM64 with FP16 arithmetic), the naive path keeps FP16 caches in FP16: the QK and SV HGEMMs multiply and accumulate in FP16, the scores and probabilities are stored in FP16, and the softmax denominator is summed in FP16. Its error therefore grows with the number of cached rows attended (median relative L2 error per head against FP64, one 24/8/128 node with random inputs: 7e-3 at 2K rows, 1.3e-2 at 8K, 2.6e-2 at 32K), while a path that accumulates in FP32 stays at the FP16 output rounding (2e-4). On the other hand an FP16 FMLA does twice the work of any FP32-accumulating instruction, so the naive path is faster wherever the CPU's arithmetic, not the cache read, is the limit.

The grouped path takes the FP16 steps where FP32 accumulation costs little or nothing, and reads the cache once per KV head instead of once per query head:

- at least 2 query heads per KV head. With one, both paths read the cache once, and the FP32 accumulation only adds instructions (1.6x slower than the naive path on N1 at 8K to 32K rows). With two, decode on the grouped path is about 1.15x slower on N1 at 8K to 32K rows; from three on it is faster (the table below; with 32/4 heads, 1.5x faster at 32K).
- decode-sized steps (at most 16 query rows) over at least 4096 attended rows, with `MlasHalfAttnQK` / `MlasHalfAttnPV` (FP32 accumulation, the cache read in place). Shorter caches stay in the CPU caches, so decode is compute-bound there as well (the naive path is 1.3x to 1.7x faster below 4K rows on N1), and FP16 accumulation's error is smallest. On Snapdragon X2 Elite (FEAT_FHM), decode with 24/8 heads is 10 to 27% faster than the naive path at 16K and 32K rows, and within 20% either way at 4K and 8K. Steps of a few tokens (speculative decoding) take the grouped path too; on N1 four tokens with 24/8 heads are 1.2x slower than the naive path at 8K rows and on par at 32K.
- larger steps (prefill) on CPUs with FEAT_FHM, with FP32 tiles and SGEMM. FHM isn't used for these; it marks the Armv8.4 and later cores (such as Snapdragon X2 Elite) where SGEMM on the converted tiles keeps up with the HGEMM. There, prefill of 128 tokens with 24/8 heads takes as long on the grouped path as on the naive path (41 vs 42 ms after 8K rows and 156 vs 154 ms after 31K, 4 threads) with an error about 20x smaller (4e-4 instead of 5e-3 to 9e-3 relative to FP64, worst head), while `MlasHalfAttnQK` / `MlasHalfAttnPV` would be 2x slower. On cores without FHM prefill keeps the naive path: on Neoverse N1 the HGEMM runs at the FP32 FMA peak, so no FP32-accumulating kernel can match it (the grouped path is 1.4x slower at 128 tokens after 32K).

On CPUs with FEAT_FHM, `MlasHalfAttnQK` multiplies the FP16 query and key with FMLAL, which gives the same FP32 scores as widening; `MlasHalfAttnPV` widens the cache rows (FMLAL would round the probabilities to FP16).

One node, 24 query heads, 8 KV heads, head size 128, FP16 caches, random N(0, 1) inputs, decode of one token on Neoverse N1 (no FEAT_FHM) with pinned cores, median of 3 runs; error is the median relative L2 error per head against FP64:

| Cached rows | Threads | Before (ms) | After (ms) | Error before | Error after |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 4 | 0.34 | 0.33 (naive path) | 6.9e-3 | 6.9e-3 |
| 2,048 | 8 | 0.17 | 0.17 (naive path) | 6.9e-3 | 6.9e-3 |
| 8,192 | 4 | 2.30 | 2.19 | 1.3e-2 | 2.1e-4 |
| 8,192 | 8 | 1.38 | 1.15 | 1.3e-2 | 2.1e-4 |
| 32,768 | 4 | 11.2 | 10.4 | 2.6e-2 | 2.1e-4 |
| 32,768 | 8 | 6.24 | 5.44 | 2.6e-2 | 2.1e-4 |

`ORT_GQA_DISABLE_FLASH_ATTENTION=1` sends these steps back to the naive path.

## MLAS Dispatch Paths

MLAS selects the best available quantized KV-cache GEMM implementation through the platform dispatch table.

Current CPU paths include:

- scalar fallback in `qkv_quant.cpp`
- AVX2 FP32 fused-dequant kernels
- AVX512 FP32 fused-dequant kernels
- ARM NEON kernels

The AVX512 implementation also contains an optional approximate VNNI QK path for INT8 per-tensor K cache. It is disabled by default because it quantizes the FP32 query row before the dot product, which changes the `MlasQKGemm` numeric contract and can make results differ from scalar, AVX2, and NEON paths.

To opt in explicitly, set:

```bash
ORT_MLAS_QKGEMM_S8_APPROX_VNNI=1
```

This opt-in currently applies only to AVX512 INT8 per-tensor `MlasQKGemm`. It does not affect INT8 per-channel, INT4, or `MlasSVGemm` paths.

## Tests and Benchmarks

### Test locations

CPU GroupQueryAttention coverage is split across operator-level and MLAS-level tests:

- `onnxruntime/test/contrib_ops/group_query_attention_op_test.cc`
  - C++ operator tests, including quantized INT8/INT4 prompt cases and validation failures, the grouped kernel against an FP64 reference (`GroupedFlashAttention_Reference_CPU`), the grouped path against the naive path (`GroupedFlashAttentionMatchesPerHeadPath_CPU`), and FP16 decode and prefill over an 8K cache against FP64 (`Fp16DecodeMatchesFp64_CPU` and `Fp16PrefillMatchesFp64_CPU`, which the FP16-accumulating naive path fails on ARM64 with FP16 arithmetic; the prefill test checks the looser bound of the naive path on CPUs without FEAT_FHM).
- `onnxruntime/test/python/transformers/test_gqa_cpu_quantized.py`
  - Python integration tests for CPU quantized KV-cache decoding accuracy.
- `onnxruntime/test/python/transformers/test_gqa.py`
  - Broader GroupQueryAttention test helper coverage, including cache-type configuration.
- `onnxruntime/test/mlas/unittest/test_qkv_quant.cpp`
  - MLAS `MlasKVQuantize`, `MlasKVDequantize`, `MlasQKGemm`, and `MlasSVGemm` contract tests.
- `onnxruntime/test/mlas/unittest/test_halfattn.cpp`
  - `MlasHalfAttnQK` and `MlasHalfAttnPV` against FP64, and on ARM64 the widen and FEAT_FHM kernels directly (suites `HalfAttn`, `HalfAttnNeon`, `HalfAttnNeonFhm`; the last runs only on CPUs with FEAT_FHM, for example under `qemu-aarch64 -cpu max`).

The MLAS benchmark for quantized KV-cache GEMM and flash attention is:

- `onnxruntime/test/mlas/bench/bench_qkv_quant.cpp`

### Running tests

Build and test commands depend on the local build directory. For an existing CPU Release build rooted at `build/cpu_test/Release`, the focused tests can be run with:

```bash
cd build/cpu_test/Release

# MLAS quantized KV-cache primitive tests.
./onnxruntime_mlas_test

# CPU operator tests for quantized GroupQueryAttention.
./onnxruntime_test_all --gtest_filter="*GroupQueryAttentionQuantized*"
```

The Python integration test can be run from the repository root after activating the build/test environment:

```bash
python onnxruntime/test/python/transformers/test_gqa_cpu_quantized.py
```

### Running benchmarks

Rebuild the benchmark target after changing MLAS code:

```bash
cmake --build build/cpu_test/Release --target onnxruntime_mlas_benchmark -j $(nproc)
```

Run the representative INT8 per-tensor QKGemm decode benchmark for scalar, AVX2, and the default platform dispatch:

```bash
cd build/cpu_test/Release
unset ORT_MLAS_QKGEMM_S8_APPROX_VNNI
./onnxruntime_mlas_benchmark \
  --benchmark_filter='BM_QKGemm(/M:1/N_seqlen:512/K_head:128/QuantType:0|_Scalar/M:1/N:512/K:128/QuantType:0|_Avx2/M:1/N:512/K:128/QuantType:0)' \
  --benchmark_min_time=0.5s \
  --benchmark_repetitions=3 \
  --benchmark_report_aggregates_only=true
```

Run the opt-in approximate AVX512 VNNI path with:

```bash
cd build/cpu_test/Release
ORT_MLAS_QKGEMM_S8_APPROX_VNNI=1 ./onnxruntime_mlas_benchmark \
  --benchmark_filter='BM_QKGemm/M:1/N_seqlen:512/K_head:128/QuantType:0' \
  --benchmark_min_time=0.5s \
  --benchmark_repetitions=3 \
  --benchmark_report_aggregates_only=true
```

Run flash vs naive full-attention benchmark:

```bash
cd build/cpu_test/Release
./onnxruntime_mlas_benchmark \
  --benchmark_filter='BM_GQA_(Naive|Flash)' \
  --benchmark_min_time=0.5s \
  --benchmark_repetitions=3 \
  --benchmark_report_aggregates_only=true
```

To force the naive path at the operator level (for A/B testing during inference):

```bash
ORT_GQA_DISABLE_FLASH_ATTENTION=1 ./your_inference_app
```

### Updated benchmark results

The following results were measured on an Intel Xeon Platinum 8480C, 96 CPUs, using the CPU Release benchmark binary. Shape: `M=1`, `N=512`, `K=128`, INT8 per-tensor QKGemm.

| Implementation | Latency (ns, mean) | vs Scalar |
|---|---:|---:|
| Scalar fallback | 31,027 | 1.0x |
| AVX2 FP32 fused dequant-dot | 4,234 | 7.3x |
| AVX512 FP32 fused dequant-dot, default | 3,736 | 8.3x |
| AVX512 VNNI approximate, `ORT_MLAS_QKGEMM_S8_APPROX_VNNI=1` | 2,020 | 15.4x |

For comparison, the earlier PR description reported the approximate AVX512 VNNI path at 1,938 ns for this shape, with scalar at 30,179 ns and AVX2 at 4,219 ns. The default AVX512 path is now the exact FP32 fused-dequant implementation, so it is slower than approximate VNNI but preserves the `MlasQKGemm` FP32-query contract.

### Flash Attention vs Naive benchmark results

Measured on Intel Xeon Platinum 8480C, 96 CPUs. INT8 quantized KV cache, threads=8.

Two benchmark levels are reported:
- **Operator-level** (`benchmark_gqa_cpu_flash.py`): Measures the full GQA operator via `InferenceSession`, including KV cache concatenation, quantization of new K/V, and Python/C++ boundary overhead.
- **MLAS kernel-level** (`bench_qkv_quant.cpp`): Measures only the attention kernel (QK+softmax+SV), isolating the algorithmic gain from operator overhead.

```bash
# Operator-level Python benchmark:
cd /tmp
PYTHONPATH=build/cpu/Release python \
  onnxruntime/test/python/transformers/benchmark_gqa_cpu_flash.py --warmup 5 --repeats 20

# MLAS kernel-level C++ benchmark:
cd build/cpu/Release
./onnxruntime_mlas_benchmark \
  --benchmark_filter='BM_GQA_(Naive|Flash)' \
  --benchmark_min_time=0.5s \
  --benchmark_repetitions=3 \
  --benchmark_report_aggregates_only=true
```

#### Latency — Prefill (S = T, prompt phase)

Shape: B=1, num_heads=16, kv_num_heads=8, head_size=128, INT8 per-tensor.

| Seq Length | Naive (ms) | Flash (ms) | Speedup | Source |
|---:|---:|---:|---:|:---|
| 512 | 7.7 | 8.9 | 0.9x | operator |
| 1024 | 36.8 | 30.2 | 1.2x | operator |
| 2048 | 157.9 | 110.2 | 1.4x | operator |
| 4096 | 790.6 | 427.1 | 1.9x | operator |
| 512 | 9.9 | 8.1 | 1.2x | MLAS kernel |
| 1024 | 44.4 | 27.0 | 1.6x | MLAS kernel |
| 2048 | 190.9 | 116.9 | 1.6x | MLAS kernel |
| 4096 | 1257.8 | 461.6 | 2.7x | MLAS kernel |

The operator-level naive path is faster than the MLAS-level naive at small S because the naive path's QK GEMM batches all heads in one call, amortizing thread dispatch. At larger S, the flash kernel's O(S×Bc) tiling wins decisively.

MLAS kernel-level per-channel results:

| Seq Length | Naive (ms) | Flash (ms) | Speedup | Source |
|---:|---:|---:|---:|:---|
| 512 | 10.7 | 10.8 | 1.0x | MLAS kernel |
| 1024 | 49.5 | 41.7 | 1.2x | MLAS kernel |
| 2048 | 212.1 | 164.1 | 1.3x | MLAS kernel |
| 4096 | 1223.9 | 607.8 | 2.0x | MLAS kernel |

#### Latency — Decode (S = 1, token generation)

Shape: B=1, num_heads=16, kv_num_heads=8, head_size=128, INT8 per-tensor.
Flash decoding is NOT active for this config (batch×heads=16 > threads=8).

| Total Seqlen | Naive | Flash | Speedup | Source |
|---:|---:|---:|---:|:---|
| 513 | 0.133 ms | 0.149 ms | 0.9x | operator |
| 1025 | 0.258 ms | 0.224 ms | 1.2x | operator |
| 2049 | 0.453 ms | 0.394 ms | 1.2x | operator |
| 4097 | 0.681 ms | 0.679 ms | 1.0x | operator |
| 512 | 32 us | 22 us | 1.4x | MLAS kernel |
| 1024 | 71 us | 47 us | 1.5x | MLAS kernel |
| 2048 | 120 us | 87 us | 1.4x | MLAS kernel |
| 4096 | 210 us | 174 us | 1.2x | MLAS kernel |

At the MLAS kernel level, the flash path is consistently 1.2–1.5x faster for decode due to fused single-pass KV access (better cache locality). At the operator level, the gain is partially masked by KV cache concatenation overhead (~100us), which dominates at short sequences but becomes less significant at longer ones.

MLAS kernel-level per-channel decode results:

| Total Seqlen | Naive (us) | Flash (us) | Speedup | Source |
|---:|---:|---:|---:|:---|
| 512 | 53 | 31 | 1.7x | MLAS kernel |
| 1024 | 86 | 52 | 1.7x | MLAS kernel |
| 2048 | 172 | 97 | 1.8x | MLAS kernel |
| 4096 | 299 | 191 | 1.6x | MLAS kernel |

#### Latency — Flash Decoding (S = 1, KV partitioned across threads)

Shape: B=1, num_heads=4, kv_num_heads=4 (MHA), head_size=128, threads=8.
Flash decoding IS active (batch×heads=4 < threads=8, KV partitioned across idle threads).

| Total Seqlen | Naive (us) | Flash (us) | Speedup | Quant |
|---:|---:|---:|---:|:---|
| 512 | 31 | 25 | 1.2x | per-tensor |
| 1024 | 41 | 25 | 1.6x | per-tensor |
| 2048 | 67 | 34 | 2.0x | per-tensor |
| 4096 | 197 | 54 | 3.7x | per-tensor |
| 512 | 25 | 28 | 0.9x | per-channel |
| 1024 | 72 | 27 | 2.7x | per-channel |
| 2048 | 144 | 37 | 3.9x | per-channel |
| 4096 | 304 | 60 | 5.1x | per-channel |

(Source: MLAS kernel-level benchmark)

#### Peak Memory — Prefill (S = T, prompt phase)

| Seq Length | Naive Peak (MB) | Flash Peak (MB) | Memory Reduction |
|---:|---:|---:|---:|
| 2048 | +294 | +44 | 6.7x |
| 4096 | +1107 | +82 | 13.5x |
| 4096 (N=32) | +2131 | +87 | 24.5x |

**Summary**: The flash path's primary benefit for prefill is **memory reduction** — avoiding the full O(N×S×T) attention matrix. For S=4096 with 16 heads, the naive path allocates ~1 GB for attention scores while the flash path uses ~80 MB regardless of sequence length. The prefill latency speedup (1.2–2.7x at kernel level, 1.2–1.9x at operator level) comes from improved cache locality. For decode, the tiled kernel provides 1.2–1.8x kernel-level speedup from fused single-pass KV access; at operator level the gain is visible for T≥1024 but masked by KV concat overhead at shorter sequences. When flash decoding is active (batch×heads < threads), KV partitioning across idle threads yields an additional 2–5x speedup for long sequences.
### Non-Quantized (Grouped) Flash Attention vs Per-Head benchmark results

One layer, 4 threads pinned to physical cores of a Xeon w5-2565X, LLC flushed between decode calls, median of 3 runs; "before" is the per-head path this replaced (the naive path for FP16, the `MlasFlashAttentionGQA` path for FP32), with 32,000 cached tokens:

| Shape (q heads / kv heads / head size) | Decode FP16 (ms) | Decode FP32 (ms) | Prefill 128 tokens FP16 (ms) |
|---|---:|---:|---:|
| 24 / 8 / 128 | 32.4 → 5.86 | 21.3 → 7.75 | 113.6 → 81.4 |
| 32 / 8 / 128 | 48.0 → 6.00 | 28.2 → 7.92 | 154.2 → 105.6 |
| 28 / 4 / 128 | 42.6 → 3.59 | 24.4 → 4.53 | 152.5 → 95.6 |

Ungrouped FP32 steps of a few tokens (`num_heads == kv_num_heads`, 2 to 16 query tokens, such as speculative decoding verification) are about 1.1x to 1.3x slower than on the `MlasFlashAttentionGQA` tiled path they used before, on x64 and on Neoverse N1; the gap closes at about 64 tokens, and grouped heads and longer prompts are faster.

#### Warm-cache dispatch checks

Cache-evicted measurements alone do not characterize short decode. Use
`onnxruntime/test/python/transformers/benchmark_gqa_cpu_dispatch.py` for shared
past/present buffers, both warm and evicted caches, and FP32 and FP16. Compare
builds in separate alternating processes, pinned to the same physical cores:

```bash
python benchmark_gqa_cpu_dispatch.py --heads 8 --kv-heads 8 --cache warm --batches 9 --calls 200
python benchmark_gqa_cpu_dispatch.py --heads 8 --kv-heads 8 --cache evicted --batches 9 --calls 5
```

Repeat with `--heads 32 --kv-heads 32` and `--dtype fp16`. The default lengths
span 1K through 32K; `--spinning 0` also checks sleeping worker threads. Eviction
is outside the timed interval, using a 512 MiB buffer by default. Warm results
are medians of batch means. The short FP32 GEMV exception trades some evicted-cache
throughput for warm-cache latency; it does not apply to FP16 or grouped heads.

## Current CPU Limitations

The current CPU GroupQueryAttention implementation has a few important limitations:

- Quantized K and V cache modes must match.
- Quantized CPU cache scales are `float` only.
- `kv_cache_bit_width` must be `0` when quantization is disabled, and `4` or `8` when quantization is enabled.
- INT4 cache storage uses packed `uint8` bytes and requires consumers to use the packed head dimension.
- The default AVX512 quantized KV-cache GEMM path preserves FP32 query and attention-probability operands; the approximate VNNI QK path is opt-in only.
- Hardware dispatch affects performance, but should not change default numeric semantics.
- The quantized flash attention path does not support softcap, smooth softmax, head sink, or QK output capture, and the non-quantized (grouped) path does not support QK output capture. These fall back to the naive path.
- On ARM64 with FP16 arithmetic, FP16 decode over fewer than 4096 cached rows, FP16 steps with `num_heads == kv_num_heads`, and FP16 prefill on CPUs without FEAT_FHM still accumulate in FP16 (naive path); see [FP16 caches on ARM64](#fp16-caches-on-arm64). There the softmax denominator is an FP16 sum of at most 1 per attended row, so when more than 65504 rows score close to the maximum (near-uniform attention over a 64K cache) it overflows and the output becomes zero.
- The MLAS quantized GEMM helpers operate on one per-batch/per-head tile at a time; outer parallelism is managed by the GQA kernel (or by the flash attention kernel internally).

## Future Work

Further optimization opportunities include:

- Improve the exact AVX512 INT8 per-tensor QK path without quantizing the FP32 query, for example by processing multiple K-cache rows per query row while keeping FP32 FMA semantics.
- Add AVX512-specific exact micro-kernels for common decode shapes such as `M=1`, `N=512/2048`, and `K=64/128`.
- Add dedicated accuracy/performance tests for the approximate VNNI opt-in path before enabling it in any production configuration.
- Reduce temporary copies in quantized cache concatenation when past and present buffers cannot be shared directly.
- Explore prepacking or layout transforms for long-lived quantized KV caches when the cache update pattern makes that worthwhile.

CPU features that are limited or not implemented relative to the broader operator schema include:

- Float8 KV-cache execution is described by the contrib operator schema, but the current CPU quantized path covered here is INT8/INT4.
- The CPU quantized path requires K and V quantization modes to match.
- Scale shapes are restricted to the CPU implementation's scalar or per-head-channel forms, rather than arbitrary broadcastable shapes.
- The approximate AVX512 VNNI QK path is opt-in only and is not part of the default numeric contract.
- Some schema features are supported by validation and shared attention code, but may not have the same optimized coverage in every CPU quantized path.

## Code Structure Summary

- `GroupQueryAttentionBase<T>::GroupQueryAttentionBase(...)`
  - reads attributes such as `num_heads`, `kv_num_heads`, quantization type, and `kv_cache_bit_width`
- `GroupQueryAttention<T>::Compute(...)`
  - validates input tensors, scale tensors, and sequence lengths
  - allocates output and present-cache tensors
  - dispatches to the quantized or non-quantized attention path
- `GroupQueryAttentionBase<T>::ApplyAttentionQuantized(...)`
  - quantizes new K/V values into the present cache
  - concatenates past and present cache chunks when needed
  - calls `MlasQKGemm` and `MlasSVGemm`
- `GroupQueryAttentionBase<T>::ApplyAttentionGrouped(...)`
  - appends new K/V rows to the present cache (parallel over batch × kv_heads)
  - invokes `RunGroupedFlashAttention` for FP32 and FP16 caches
- `MlasHalfAttnQK(...)` / `MlasHalfAttnPV(...)`
  - `C = alpha * A * B^T` with FP16 `A` and `B`, and `C += A * B` with FP32 `A` and FP16 `B`, accumulating in FP32 and reading the FP16 cache rows in place
  - NEON widen kernels on ARM64 with FP16 arithmetic, FMLAL for `Q*K'` with FEAT_FHM, portable loops elsewhere
- `GroupQueryAttentionBase<T>::ApplyAttentionQuantizedFlash(...)`
  - concatenates new K/V into present cache (parallel over batch × kv_heads)
  - invokes `MlasFlashAttentionQuantizedKV` with L2-cache-aware block sizes
- `MlasQKGemm(...)`
  - computes FP32 query times quantized K cache transpose
- `MlasSVGemm(...)`
  - computes `C = Beta*C + A*dequant(B)` where A is FP32 attention probabilities and B is quantized V cache
  - `Beta=0` (overwrite) for naive path; `Beta=1.0` (accumulate) for flash path
- `MlasFlashAttentionQuantizedKV(...)`
  - flash attention kernel with online softmax, tiled QK/SV over quantized KV cache
  - parallelizes across (batch, head, q_block) tiles via thread pool
