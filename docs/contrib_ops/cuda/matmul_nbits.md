# MatMulNBits — CUDA Operator Documentation

This document describes the CUDA execution-provider implementation of the
**MatMulNBits** (`com.microsoft::MatMulNBits`) operator: its kernel dispatch
chain, the fast / fallback / specialized kernels, the weight format they expect,
and the environment variables that control routing.

MatMulNBits computes `Y = A · dequant(B)ᵀ (+ bias)` where `B` is an `N × K`
weight matrix quantized to 2, 4, or 8 bits with block-wise (group) scales and
optional zero points. It is the building block for weight-only quantized linear
layers (including MoE routers and LM heads).

Source files:

- [onnxruntime/contrib_ops/cuda/quantization/matmul_nbits.cc](../../../onnxruntime/contrib_ops/cuda/quantization/matmul_nbits.cc) — operator, `ComputeInternal`, dispatch chain, dequant+GEMM fallback.
- [onnxruntime/contrib_ops/cuda/quantization/matmul_nbits.h](../../../onnxruntime/contrib_ops/cuda/quantization/matmul_nbits.h) — kernel class, constructor-time configuration, environment-variable parsing.
- [onnxruntime/contrib_ops/cuda/quantization/matmul_nbits.cuh](../../../onnxruntime/contrib_ops/cuda/quantization/matmul_nbits.cuh) — `TryMatMulNBits` fast-path entry and bias-add launcher.
- [onnxruntime/contrib_ops/cuda/quantization/matmul_2bits.cu](../../../onnxruntime/contrib_ops/cuda/quantization/matmul_2bits.cu) — 2-bit fast GEMV / small-batch dispatch.
- [onnxruntime/contrib_ops/cuda/quantization/dequantize_blockwise_2bits.cu](../../../onnxruntime/contrib_ops/cuda/quantization/dequantize_blockwise_2bits.cu) — generic 2-bit fallback dequantization.
- [onnxruntime/contrib_ops/cuda/quantization/matmul_4bits.cu](../../../onnxruntime/contrib_ops/cuda/quantization/matmul_4bits.cu) — 4-bit fast GEMV kernels (generic + router specialization).

---

## Table of Contents

1. [Operator Schema](#1-operator-schema)
2. [Weight Format](#2-weight-format)
3. [Dispatch Chain](#3-dispatch-chain)
4. [Fast Path — Fused GEMV](#4-fast-path--fused-gemv)
   - [4.1 Generic 4-bit GEMV kernel](#41-generic-4-bit-m1-gemv-kernel)
   - [4.2 Small-M batched GEMV](#42-small-m-batched-gemv)
   - [4.3 Router GEMV specialization](#43-router-gemv-specialization)
   - [4.4 2-bit fused kernels](#44-2-bit-fused-kernels)
5. [Fallback Path — Dequantize + GEMM](#5-fallback-path--dequantize--gemm)
6. [fpA_intB_gemm Path (CUTLASS weight-only)](#6-fpa_intb_gemm-path-cutlass-weight-only)
7. [Bias Handling](#7-bias-handling)
8. [Environment Variables](#8-environment-variables)
9. [Testing](#9-testing)

---

## 1. Operator Schema

| Attribute | Meaning |
|-----------|---------|
| `K` | Input feature dimension (columns of `A`, columns of the logical `B`). |
| `N` | Output feature dimension (rows of the logical `B`). |
| `bits` | Quantization bit width: `2`, `4`, or `8`. |
| `block_size` | Power-of-two quantization group size along `K`, at least 16. Fast-path support varies by bit width. One scale (and optional zero point) per group. |
| `accuracy_level` | Minimum accuracy level for internal handling of `A`; default `0` means unset. |
| `activation` | Optional fused activation. `"swiglu"`: the `N` rows alternate blocks of 4 gate and 4 up rows and `Y = SiLU(gate) * up` has `N / 2` columns (CUDA only; INT4 fpA_intB path in the SM80 layout, no bias; §6.8). |
| `weight_prepacked` | CUDA fpA_intB weight-layout selector. `0` (default): `B` is in standard MatMulNBits layout and may be runtime-prepacked. `1`: `B` is already prepacked in the CUDA SM80 fpA_intB layout. `2`: `B` is prepacked in the CUDA SM90 (Hopper) fpA_intB layout, consumed by the native SM90 kernel (requires an SM90 device and `block_size` in {64, 128}). The native SM90 kernel is not compiled on Windows/MSVC builds (CUDA 13 host stubs hit MSVC `C2719` with over-aligned TMA parameters — see [moe_qmoe.md §14.1](./moe_qmoe.md)); on those builds the default `0`/`1` layouts run the SM80 compatibility kernel on Hopper instead. |

| Input | Index | Notes |
|-------|-------|-------|
| `A` | 0 | Activations, FP16 / BF16 / FP32. Shape `[M, K]`. |
| `B` | 1 | Packed 2/4/8-bit weights. |
| `scales` | 2 | Per-group scales, same element type as `A`. |
| `zero_points` | 3 | Optional. Packed integer (symmetric default) **or** same type as `A`. |
| `g_idx` / `reorder_idx` | 4 | Optional group/reorder index (act-order). Not supported for 2-bit CUDA weights. |
| `bias` | 5 | Optional `[N]` bias added to the output. |

`M` is the (flattened) token count: `M = 1` is the decode / GEMV case that the
fast kernels target.

---

## 2. Weight Format

For `bits=b`, `B` is stored as
`[N, ceil(K / block_size), block_size / (8 / b)]` bytes: each expert/output row
`n` is a contiguous packed run with `8 / b` weights per byte, preceded
conceptually by `K / block_size` scales in the `scales` tensor. Quantization is
**column-wise block** by default
(`column_wise_quant_blk_ = true`); row-wise layouts interleave `K` blocks across
`N` and cannot be sliced along `N` (this disables the chunked fallback).

Symmetric 4-bit weights store values `0..15` that dequantize to `(q − 8) ·
scale`; the fast kernels hard-code the zero point of `8` when no `zero_points`
input is present.

For 2-bit weights, four codes are packed into each byte, low two-bit code first.
Packed zero points use the same four-per-byte layout and default to `2` when the
input is absent. The CUDA implementation supports power-of-two block sizes from
16 through 256; fused kernels accept block sizes that divide their 512-element
warp iteration. `g_idx` is rejected for 2-bit weights.

### 2.1 CUDA fpA_intB prepacked layout

`weight_prepacked=1` means input `B` has the same tensor shape and byte count as
the standard MatMulNBits `B`, but its bytes are already reordered into the CUDA
fpA_intB SM80 weight-only layout. During ORT prepacking the CUDA EP passes those
bytes directly to the fpA_intB kernels without an additional GPU copy: when `B`
is already device-resident (e.g. a constant initializer pinned to the GPU) the
prepacking step is skipped entirely; when `B` is host-resident it is transferred
to device as usual but the runtime weight transpose / mixed-GEMM preprocessing
step is **not** performed.

The offline CUDA packer exposed through Python produces this layout:

```python
from onnxruntime.capi import onnxruntime_cuda_quant_preprocess as _cuda_quant

prepacked_flat = _cuda_quant.pack_weights_for_cuda_mixed_gemm(
  q_weight.reshape(N, -1), N, K, bits, 80
)
prepacked_b = np.asarray(prepacked_flat, dtype=np.int8).view(np.uint8).reshape(q_weight.shape)
```

The final argument is the target packing architecture. Use `80` for the SM80
layout (consumed by the SM80 CUTLASS kernel, including on newer GPUs via the
compatibility path) and set `weight_prepacked=1` on the node. Use `90` for the
native SM90 (Hopper) layout and set `weight_prepacked=2` on the node.

`weight_prepacked=2` selects the native SM90 (Hopper TMA/WGMMA) mixed-GEMM
kernel and its Hopper weight layout. It requires a compute capability 9.0 device
and `block_size` in `{64, 128}` (the SM90 kernel needs `group_size` to be a
multiple of the 64-element Hopper K tile, so `block_size=32` uses the
non-Hopper kernel). On SM90 devices, runtime-prepacked (`weight_prepacked=0`)
and SM80-prepacked (`weight_prepacked=1`) weights continue to route to the SM80
CUTLASS kernel/layout.

---

## 3. Dispatch Chain

`MatMulNBits<T>::ComputeInternal` tries the cheapest applicable path first and
falls through to progressively more general ones:

```mermaid
flowchart TD
  A[ComputeInternal] --> F{has_fpA_intB_gemm_?<br/>FP16/BF16, ORT-prepackable weights,<br/>block 32/64/128, FP16 sm>=75 / BF16 sm>=80}
  F -- yes --> FP[fpA_intB CUDA GEMV<br/>or CUTLASS grouped GEMM] --> R[return]
  F -- no --> G{reorder_idx == null<br/>and zero_points not typed-T?}
  G -- no --> DQ
  G -- yes --> T1[TryMatMulNBits<br/>fused fast GEMV]
  T1 -- success --> R
  T1 -- fail due to bias --> T2[TryMatMulNBits without bias]
  T2 -- success --> BIAS[MatMulNBitsBiasAdd] --> R
  T2 -- fail --> DQ
  DQ[Dequantize blockwise 2b/4b/8b] --> GEMM[cuBLAS GEMM<br/>full-N or chunked along N]
  GEMM --> BIAS2[optional bias add] --> R
```

The fast fused path is only attempted when there is **no** `reorder_idx` and the
`zero_points` (if any) are packed integers (not the same element type as `A`).

---

## 4. Fast Path — Fused GEMV

`TryMatMulNBits` ([matmul_nbits.cuh](../../../onnxruntime/contrib_ops/cuda/quantization/matmul_nbits.cuh))
dispatches by bit width:

- `bits == 8` → `TryMatMul8Bits` (no bias support; returns `false` if bias set).
- `bits == 4` → `TryMatMul4Bits`.
- `bits == 2` → `TryMatMul2Bits` (`1 <= M <= 8`; no fused bias support; larger `M` or bias falls through to §5).

`TryMatMul4Bits` ([matmul_4bits.cu](../../../onnxruntime/contrib_ops/cuda/quantization/matmul_4bits.cu))
first applies a guard common to all fused kernels:

```
n % kColsPerThreadBlock (8) == 0   and   k % 8 == 0   and   m <= 16
```

i.e. the fused path handles a single token or a small batch. If the guard passes,
it chooses between the M=1 kernel (§4.1), the small-M batched kernels (§4.2),
and the router specialization (§4.3).

### 4.1 Generic 4-bit M=1 GEMV kernel

`MatMulFloat4BitsKernelM1<T, block_size, has_zero_point>` is implemented in
`matmul_4bits_m1_impl.cuh` and instantiated by the dtype-specific translation
units:

- **Launch:** grid `(ceil(N / 8), 1)`, block `(warpSize, 8)` — one **warp per
  output column** (`kColsPerThreadBlock = 8` warps per block).
- **Scales / zero points** are staged into shared memory once per thread block
  and the launcher returns `false` if the total requirement exceeds the per-block limit.
- **Inner loop:** each lane consumes eight packed int4 weights per iteration,
  followed by a warp reduction.
- **Supported `block_size`:** 16 / 32 / 64 / 128.
- **Bias:** not supported — the kernel returns `false` to `TryMatMul4Bits` when
  `bias != nullptr` (see §7 for how bias is then handled).

### 4.2 Small-M batched GEMV

For `2 <= M <= 16`, `TryMatMul4Bits` first attempts the register-tiled
half/BF16 batched kernel and then the shared-memory `MatMulFloatInt4KernelSmallM`
path. These paths dequantize each packed weight word once and reuse it across
multiple activation rows.

### 4.3 Router GEMV specialization

`MatMulFloatInt4RouterKernel<T, BlockSize>` is a specialization for MoE-router
GEMVs (`output(1, N) = A(1, K) · dequant(B(N, K)) + bias(N)`). It is selected by
`IsSupportedRouterGemvShape` when:

- `zero_points == nullptr` (symmetric), `M == 1`,
- `block_size ∈ {32, 64}` and `K % block_size == 0`,
- the `(N, K)` pair matches the exact-gated router shape:

| Model | `N` (experts) | `K` (hidden size) |
|-------|---------------|-------------------|
| gpt-oss-20b | 32 | 2880 |

Design notes:

- **One warp per expert column**, `kColsPerThreadBlock = 8` warps per block;
  grid is `(N / 8, 1)`. `N` is supplied at runtime via the grid and `K` at
  runtime as a kernel argument, so a single instantiation per `(T, BlockSize)`
  serves every router shape. Only `BlockSize` is a template parameter because it
  drives the scale stride.
- **No shared memory:** scales are read directly from global memory (and are
  L2-resident at these tiny sizes), avoiding the staging `__syncthreads` of the
  generic kernel.
- **Bias is fused:** lane 0 adds `bias[n_id]` before the store.
- **Group size 32 vs 64:** both are supported because `kPerIter = 256` is
  divisible by each, keeping the per-iteration scale stride exact. 64 halves the
  number of scale loads relative to 32; pick whichever quantization granularity
  gives the best accuracy/latency trade-off for the model. (Per-row / per-column
  quantization, i.e. one scale per expert, is **not** a supported MatMulNBits
  layout and is intentionally excluded.)
- The same correctness invariants as the generic kernel apply (3-tier unroll +
  remainder, warp-shuffle reduction).

To add another router, extend `IsSupportedRouterGemvShape` with its `(N, K)`;
no kernel change is required as long as `N % 8 == 0` and `K % block_size == 0`.

### 4.4 2-bit fused kernels

The 2-bit fast path handles `1 <= M <= 8`, `N % 8 == 0`, and `K % 16 == 0`.
Each thread loads one aligned 32-bit word containing 16 codes. The M=1 kernel
uses one warp per output column; M=2 through 8 use register-tiled batched
kernels. The block size must be at least 16 and divide both `K` and the
512-element warp iteration. FP16 half2 kernels require SM53 or newer; older
devices decline the fused path and use generic dequantization plus cuBLAS.

---

### 4.5 Opt-in FP16 raw INT4 tail outputs

`ORT_MATMULNBITS_UNALIGNED4_FAST_PATH=1` optionally extends the existing raw
INT4 fused kernels to output widths `N % 8 == 4`, including `N=324`.
It defaults to **off**. Eligibility is restricted to FP16, `bits=4`,
`block_size=32`, column-wise quantization, `N >= 4`, `K > 0` divisible by 32,
and `1 <= M <= 4`, with no zero points, bias or `g_idx`. The fpA_intB path
and forced chunking are excluded. The kernels themselves support `M <= 8`, but
for `M = 5..8` the batched tail kernel was slower than the fallback in
measurements (see below), so larger `M` keeps the existing dequantize + GEMM path.
Existing aligned matrices and default-off dispatch remain unchanged; this
selector does not turn on fpA_intB.

For M=1, the existing shared-scale kernel is instantiated with tail masking.
The final CTA loads only valid scale rows and fills invalid shared slots with
zero. All eight warps participate in the scale-loading barrier before invalid
output warps exit; those warps never read weights or store output. For M=2..4,
the existing register-batched kernel uses one output per warp, with whole
invalid warps exiting before tensor reads. That kernel has no CTA barrier.
Valid outputs retain the original kernel's unpacking, FP16 accumulation order
and warp reduction. No packing, persistent allocation, expert routing, or
model precision change is introduced.

Measured on one H200 (CUDA 13.0, FP16, `block_size=32`, device-resident I/O,
median of 7x500 `Run`s, which include per-run host launch overhead). Off is the
existing dequantize + GEMM fallback; on is this selector:

| N x K | M=1 off / on (us) | M=2 | M=3 | M=4 | M=5 | M=8 |
| --- | --- | --- | --- | --- | --- | --- |
| 324 x 10240 | 24.7 / 19.3 | 28.9 / 17.7 | 28.4 / 20.4 | 26.3 / 20.7 | 26.6 / 38.8 | 26.3 / 42.6 |
| 324 x 4096 | 21.7 / 16.4 | 25.6 / 16.0 | 25.6 / 17.1 | 23.6 / 17.3 | 23.6 / 24.8 | 23.0 / 25.7 |
| 1028 x 4096 | 23.0 / 16.2 | 28.3 / 15.8 | 28.4 / 16.9 | 26.3 / 17.1 | 25.8 / 24.4 | 25.9 / 26.0 |
| 4100 x 2048 | 26.9 / 16.1 | 30.8 / 17.1 | 31.0 / 18.4 | 31.0 / 19.0 | 30.7 / 25.5 | 29.6 / 26.8 |

The selector is therefore limited to `M <= 4`. These are operator-level
timings, not end-to-end model throughput.

When explicitly enabled, each kernel prints at most one successful dispatch
receipt per M1/batched branch:

```text
[MatMulNBitsUnaligned4] node="projection" M=1 K=10240 N=324 type=FP16 bits=4 branch=M1_SHARED_TAIL
[MatMulNBitsUnaligned4] node="projection" M=4 K=10240 N=324 type=FP16 bits=4 branch=BATCHED_REGISTER_TAIL
```

Atomic flags prevent duplicate lines from concurrent Runs. A receipt follows
the launch and a successful non-synchronizing CUDA error peek; it is not proof
of completed asynchronous execution. Capture can record this launch without
new cache/event dependencies; graph replay does not re-enter host dispatch.

The numerical reference is the **original aligned raw INT4 kernel**, padding
N324 to N328 and comparing the first 324 FP16 output bytes (similarly N4 to 8
and N12 to 16). This is **not** a promise of byte parity with the previous
dequantization-plus-cuBLAS fallback, whose arithmetic differs. Full-model
token/quality parity and an independently audited performance/memory pilot
are required before accepting the selector for a run.

GPU validation (CUDA EP or the CUDA plugin EP; skipped when CUDA is unavailable):

```bash
python -m unittest onnxruntime/test/python/transformers/test_matmul_nbits_unaligned4.py -v
```

The paired test requires 144 byte comparisons over M1,2,3,4; N4,12,324;
K32,320,10240; and constant, signed-zero, adversarial and realish tensors.
Independent poison rows in the padded reference must not affect valid outputs.
Because `InferenceSession` allocates tensors from the ORT CUDA arena rather
than exact-sized standalone buffers, this session-level test does not provide
exact-boundary OOB detection under `compute-sanitizer`; verifying strict
allocation boundaries requires a direct kernel launch harness with exact-sized
input and output buffers and prefix/suffix poison guards.

---

## 5. Fallback Path — Dequantize + GEMM

When neither the fpA_intB path nor the fused GEMV applies (e.g. `M > 1`,
`reorder_idx` present, typed zero points, or an unsupported shape), the operator
dequantizes `B` into a scratch buffer and runs a dense cuBLAS GEMM:

- `DequantizeNBits` dispatches the column-wise 2/4/8-bit implementations; the
  row-wise fallback uses `DequantizeBlockwise4b` / `DequantizeBlockwise8b`. These
  expand packed weights to `T` into a `N × K_padded` scratch buffer, where
  `K_padded = ceil(K / block_size) · block_size`.
- A single cuBLAS `GEMM` (`transb = true`) then produces `Y`.

**Chunked variant.** For large `N`, materializing the full `N × K_padded`
dequantized matrix can dominate device memory. The implementation slices the
dequant+GEMM along `N` into chunks when:

- column-wise quantization and no `reorder_idx`, **and**
- `force_chunked_` is set, **or** scratch `> 256 MB` and `N > 2 ×
  chunk_target_rows`.

`chunk_target_rows` defaults to 32768 (configurable, see §8) — chosen so each
tile saturates the SMs while keeping scratch ≲128 MB.

---

## 6. fpA_intB_gemm Path (CUTLASS weight-only)

`onnxruntime_USE_FPA_INTB_GEMM` is the master build option and defaults to `ON`
for CUDA builds. Its default kernel set is intentionally compact, excludes the
native Hopper kernel, and covers the SM80-layout RC model contract:

- FP16 or BF16 activations and INT2, INT4 or INT8 weights,
- scale-only quantization with no zero-points, bias, or `g_idx`, at
  `block_size=32` for 4/8-bit and `block_size=64` for 2-bit (2-bit has no valid
  `block_size=32`; see §6.1),
- `N % (bits==8 ? 32 : bits==4 ? 64 : 128) == 0`, `K % block_size == 0`, and
  `sm_ >= 75` for FP16 or `sm_ >= 80` for BF16,
- unpacked weights or `weight_prepacked=1` (the SM80 layout).

Set `onnxruntime_USE_FPA_INTB_GEMM_FULL=ON` to build the legacy full kernel
matrix. Full mode additionally supports `block_size=128`, `block_size=64` for
4/8-bit, zero-points, bias, and the native SM90 layout
(`weight_prepacked=2`). The native SM90 kernel supports only
`block_size ∈ {64, 128}`; see §2.1.

### 6.1 2-bit weights

`bits=2` reuses the SM80 column-interleaved weight layout. The compact set
carries the FP16/BF16 scale-only variants at `block_size=64`; `block_size=128`
and zero-points need `onnxruntime_USE_FPA_INTB_GEMM_FULL=ON`. Relative to 4-bit
the eligibility rules add two constraints:

- `N` must be a multiple of **128** rather than 64, because the 2-bit layout
  interleaves 8 columns per 128-byte cache line instead of 4.
- `block_size` must be **64 or 128**. At 2 bits a single `ldmatrix.x4` fills a
  warp's whole B fragment for a complete 64-element K tile, and the fused GEMV
  likewise applies one scale to each thread's 64-element run, so a 32-element
  quantization group has no valid kernel.

There is **no native SM90 (Hopper) 2-bit kernel**. `weight_prepacked=2` is
rejected for `bits=2`, and on an SM90 device 2-bit weights run the SM80
compatibility kernel. A native Hopper layout for 2-bit is future work.

The layout parameters follow the same formulas as the other widths, evaluated at
`sizeof_bits<ElementB> = 2`:

| | 8-bit | 4-bit | 2-bit |
|---|---|---|---|
| `ThreadblockK` (fp16 activations) | 64 | 64 | 64 |
| `ColumnsInterleaved` / `kInterleave` | 2 | 4 | 8 |
| LDSM row-permutation tile (`kPerm_W*`) | 16 | 32 | 64 |
| `kWarpGemmIterationsForB` (B smem loads per K tile) | 4 | 2 | 1 |
| GEMV `kStepK` | 16 | 32 | 64 |
| GEMV `CtaN`, `M = 2-3` (no zero-points; see §6.4) | 8 | 8 | 4 |
| Required `N` alignment | 32 | 64 | 128 |
| Supported `block_size` | 32/64/128 | 32/64/128 | 64/128 |

`CtaN` is halved for 2-bit so that the per-block register tile of dequantized
weights (`CtaN * kStepK` halves) and the number of columns a block covers
(`CtaN * kInterleave = 32`) both stay at the values the 4-bit kernel was tuned
for.

`kWarpGemmIterationsForB == 1` is what makes 2-bit the first width to exercise an
odd B-load count per K tile. The dequantizing mainloops
(`cutlass_extensions/gemm/threadblock/dq_mma_{multistage,pipelined}_{finegrained,percol}.h`)
index the two-deep B register pipeline with the *within-tile* load index, which is
only a valid cursor when that count is even. They now rotate the two buffers
(`warp_frag_B[0] = warp_frag_B[1]`) after the last k-iteration when the count is
odd, keeping both indices compile-time constants. A running read cursor also
fixes the correctness bug but is not loop-invariant across the mainloop, so
`warp_frag_B` becomes dynamically indexed and ptxas gives it a 64-byte per-thread
stack frame; that cost 4-7% at `M >= 128`. The generated code is unchanged for 4-
and 8-bit (verified by diffing PTX against the pre-2-bit baseline).

The offline weight transform gains a `QuantType::W2_A16` that mirrors the 4-bit
pipeline: row-permute, sub-byte transpose, 8-column interleave, then a
`[e0,e2,...,e14,e1,e3,...,e15]` pair-interleave with the codes re-centred on the
symmetric zero point 2. `FastInterleavedAndBiasedNumericArrayConverter<T,
uint2b_t, N>` inverts exactly that pair-interleave, which is why its output
comes back in logical order.

#### The row-permutation map is forced, not tuned

`kPerm_W2_A16` follows the same closed form as the existing 8- and 4-bit maps.
With `tile = 8 * kInterleave` and `i = (tile/4)*q + r`:

```
perm[i] = 2q + 8*(r >> 1) + (r & 1)
```

which reproduces `kPerm_W8_A16` at `kInterleave = 2` and `kPerm_W4_A16` at
`kInterleave = 4`, and gives the 64-entry 2-bit map at `kInterleave = 8`.

This map is a **correctness requirement, not a bank-conflict optimization**, and
it has no free parameters:

- `ldmatrix` always moves 16-bit elements, so one of its element slots carries
  `16/bits` weights (`= kInterleave`). The permutation is what puts the weight a
  thread needs into the slot `ldmatrix` will hand that thread; it composes with
  the fixed `ldmatrix` pattern and the fixed converter shuffle to the identity.
- Measured on H200 with `ncu`: the 2-bit `CtaShape128x128x64` kernel executes
  **0 shared-memory bank conflicts** on both loads and stores
  (`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum = 0`, over 832
  load and 128 store wavefronts); 4-bit is also 0. Bank-conflict avoidance is
  already handled by the swizzled smem layout
  (`layout::ColumnMajorTensorOpMultiplicandCrosswise<2, 64>`), which is a
  separate mechanism from this map.
- Perturbing the map fails `MatMulNBitsFpAIntBLayout.Int2WeightsRoundTripExactly`
  immediately: swapping the two entries *within* one pair, or swapping two whole
  pairs, both produce wrong results. Every position is pinned.

So there is no A/B test to run on the map itself. Any bank-conflict work would
have to change the shared-memory layout and the permutation together.

`MatMulNBitsFpAIntBLayout` in
[onnxruntime/test/contrib_ops/matmul_nbits_fpa_intb_layout_test.cc](../../../onnxruntime/test/contrib_ops/matmul_nbits_fpa_intb_layout_test.cc)
pins this layout down: it runs the op with `A = I` so the output *is* the
dequantized weight matrix, and compares it exactly.

#### Measured behaviour (H200, FP16, `block_size=128`)

Latencies in microseconds for the bonsai2-27B 2-bit shapes, from the benchmark
table printed by `Fp16Int2GroupwiseTest`:

| shape | `M` | fpA_intB GEMV | fpA_intB GEMM | fused 2-bit GEMV (§4) | dequant + cuBLAS (§5) |
|---|---|---|---|---|---|
| `N=17408, K=5120` | 1 | **15.03** | 40.17 | 21.79 | 138.55 |
| `N=5120, K=6144` | 1 | **7.75** | 24.67 | 9.93 | 54.19 |
| `N=1024, K=5120` | 1 | **5.41** | 18.25 | 5.67 | 16.19 |
| `N=17408, K=5120` | 512 | n/a | 446.8 | n/a | **204.4** |
| `N=17408, K=5120` | 2048 | n/a | 1703 | n/a | **556.2** |

So the 2-bit fpA_intB path is a **decode** optimization: the fused GEMV is the
fastest option at every production shape for `M <= 8` (1.05-1.45x over the
hand-written 2-bit GEMV and 2.9-9.2x over dequant+cuBLAS), and the tactic
profiler switches to the CUTLASS GEMM at around `M = 14`.

Above roughly `M = 128` the 2-bit CUTLASS GEMM is **slower than dequant+cuBLAS**
(2.2x at `M=512`, 3.1x at `M=2048`). This is specific to 2 bits, not to the
weight-only path: under the same harness the 4-bit GEMM is 1.3x *faster* than
dequant+cuBLAS at `M=512`. The warp B fragment is fixed at 32 bytes per thread by
`ldmatrix.x4`, so at 2 bits it decodes to 128 halves where 4 bits decodes to 64,
and one B load feeds 4 MMA k-steps instead of 2.

Converting that fragment one k-step at a time — so only 32 halves are live rather
than 128 — was implemented and measured, and it is a **loss**: 9-15% slower than
the shipped kernel across every production shape at `M >= 128`. It saves 6
registers (226 -> 220), but occupancy is 1 CTA/SM either way, so the saving buys
nothing while the strided gather that rebuilds each k-step's converter word is
pure added ALU. Do not retry it without first changing what limits occupancy.

When enabled via `ORT_FPA_INTB_GEMM`, eligible MatMulNBits nodes use the
TensorRT-LLM-derived CUTLASS weight-only kernels. Weight and scale inputs (and
zero-points in full mode) must be constant initializers that ORT can prepack.

At run time a profiler picks the best tactic; small `M` may use a dedicated CUDA
GEMV kernel (`bestTactic->enableCudaKernel`), otherwise a CUTLASS grouped GEMM.
The compact fpA_intB GEMV does not support zero-points or bias. This path takes
precedence over everything in §3 when active.

For `weight_prepacked=0`, the CUDA EP preprocesses the standard MatMulNBits
weight initializer into the fpA_intB layout during ORT prepacking. For
`weight_prepacked=1`, the initializer is treated as already preprocessed and is
copied directly after a byte-size check.

### 6.2 M chunking

The fpA_intB path launches a single GEMM over all `M` rows by default. Two
buffers grow with `M`:

- the runtime CUTLASS workspace, `ceil(M/16) * ceil(N/64) * 28` bytes on the
  SM80 kernel (the native SM90 kernel reserves a fixed stream-K workspace), and
- the tactic-profiler scratch for an `M` bucket, which holds `A` (`M x K`), a
  weight-sized buffer, scales, and a full output `C` (`M x N`). It is allocated
  once at kernel construction (largest initial bucket, 2048 by default) and again
  on first use of any `M` whose rounded bucket was not profiled.

For a large-vocabulary LM head this scratch is dominated by `C`. With
Qwen3.8-27B (`N=248320`, `K=5120`, INT4, `block_size=32`), the profiler scratch is
~1.72 GiB at `M=2048` and ~4.7 GiB for a lazily profiled `M=8192` prefill chunk.

Setting `ep.cuda.matmul_nbits_m_chunk_size` (or `ORT_MATMULNBITS_M_CHUNK_SIZE`)
to a positive value `Mc` computes `Y` in row chunks of at most the effective
`Mc`. For values below 8192, the configured `Mc` is rounded down to a supported
profile bucket.

- `M > Mc`, and
- `M` exceeds the 256 MiB row cutoff, `floor(256 MiB / ((N + K) * sizeof(T)))`.
  Below 8192, that cutoff is rounded down to the previous profile bucket because
  the profiler rounds requested M up; at and above 8192, profiler buckets
  saturate at 8192.

Small layers are not split, because the extra launches cost time and save almost
nothing.

`ORT_MATMULNBITS_FORCE_CHUNKED=1` bypasses the size condition (it also forces
the §5 fallback's N chunking). For Qwen3.8-27B in FP16/BF16 the size condition
means:

| node | `N` | `K` | size-gate cutoff (`M` >) |
|---|---|---|---|
| LM head | 248320 | 5120 | 512 |
| MLP gate/up | 17408 | 5120 | 4096 |
| MLP down | 5120 | 17408 | 4096 |
| any node with `N + K <= 16384` | | | >= 8192 |

Each chunk reuses one workspace sized for the effective `Mc`, looks up its own tactic (a
trailing partial chunk may pick a different tactic, including the GEMV for fewer
than 16 rows). Constructor profiling is capped at the largest `M` that can still
run unchunked, `max(Mc, size-gate M)`, so a large node never profiles a bucket
above that cap. At `Mc=256` the LM-head profiler scratch above
drops to ~0.86 GiB; the remainder is the weight-sized and scale buffers, which do
not depend on `M`. Prefer a power of two so trailing chunks round to an
already-profiled bucket.

Capacity-aware placement reserves a complete runtime-preparation peak. If a
partial tail can lazily profile, its profiling scratch is added to the reusable
GEMM workspace retained from earlier chunks. The accountant takes the maximum of
that preparation peak and ordinary runtime workspace, rather than charging the
same workspace twice. This is a requested-buffer bound, not a measurement of
allocator-reserved memory or device VRAM usage.

Measured on H200 for that LM-head node alone (FP16, fpA_intB SM80 kernel,
`arena_extend_strategy=kSameAsRequested`, NVML sampled from a separate process):

| `M` | chunk | session-creation peak | run peak | session creation | first run | steady run |
|---|---|---|---|---|---|---|
| 2048 | off | 3112 MiB | 3080 MiB | 17.5 s | 584 ms | 78.4 ms |
| 2048 | 256 | 2234 MiB | 3080 MiB | 8.2 s | 619 ms | 79.0 ms |
| 8192 | off | | 10762 MiB | 18.5 s | 21716 ms | 464-480 ms |
| 8192 | 2048 | | 5990 MiB | 18.3 s | 2239 ms | 316-324 ms |
| 8192 | 256 | | 5990 MiB | 9.0 s | 2208-2362 ms | 313-390 ms |

When `M` exceeds the largest profiled bucket, chunking removes the lazy
profiling of the large bucket: -4.7 GiB peak and a ~10x faster first run. The
remaining 5990 MiB is mostly the `Y` output itself (3.8 GiB at `M=8192`).

When `M` is within the profiled range, chunking only lowers the session-creation
peak (the profiler's `M x N` output buffer), and the run peak is about as high:

| component (M=2048), from the NVML timeline | MiB | depends on M chunk |
|---|---|---|
| CUDA context and other runtime allocations | 658 | no |
| raw `B` + scales initializers, kept after prepack | 692 | no |
| prepacked `B` + scales | 684 | no |
| `A` and other run allocations | 64 | no |
| output `Y` (969 MiB) + CUTLASS workspace (13 MiB) | 980 | workspace only (13 -> 2 MiB) |

The raw initializer stays resident because it is freed into the BFC arena.
With `session.use_device_allocator_for_initializers=1` it is released, and the
peaks become 3114 -> 2568 MiB (chunk off -> 256; run peak 2430 / 2416 MiB). In a
full model the session-creation peak also overlaps other nodes' initializers, so
the saving applies per profiled node.

Both the Level-1 (partition-time) and Level-2 `DeclareWorkspaceRequirements`
estimates use the chunk policy. The `ep.cuda.matmul_nbits_m_chunk_size` session
option takes precedence over `ORT_MATMULNBITS_M_CHUNK_SIZE`, matching runtime
configuration. A maximum-shape hint is a bound, not an exact runtime shape:
Level 1 also covers smaller, unchunked launches below the size gate and missing
tail-profile buckets.

For dynamic `M`, a positive chunk size can bound the largest launch. Without a
launch bound, a profiling-scratch estimate alone is insufficient: capacity-aware
placement intentionally declines CUDA assignment when ordinary runtime workspace
is unknown. It may use CPU fallback, or initialization fails if no compatible
fallback exists. This partition-time coverage is for the in-tree CUDA EP; it
does not establish equivalent CUDA plugin placement accounting.

M chunking applies only to the fpA_intB path. The dequantize + cuBLAS fallback
(§5) needs no `M`-proportional scratch; its dequantized-weight buffer is bounded
by `N` chunking (`ORT_MATMULNBITS_CHUNK_SIZE`). The fused GEMV (§4) handles
`M <= 16` and needs no workspace.

Eligible symmetric INT8 nodes with `M` at or above the large-M threshold (§6.6)
do not use row chunks at all: one cuBLAS GEMM over a dequantized `[N, K]` copy of
the weights replaces the chunked CUTLASS launches, and that copy, not the CUTLASS
workspace, is the node's workspace for those rows.

Prepacked weights are intentionally strict:

- If ORT was built without `onnxruntime_USE_FPA_INTB_GEMM=ON`, any nonzero
  `weight_prepacked` value throws during kernel construction.
- Any nonzero `weight_prepacked` value forces the fpA_intB path on, so the enable
  flag (`ep.cuda.fpa_intb_gemm` session config, or the `ORT_FPA_INTB_GEMM` env
  var) is ignored for prepacked weights — the layout choice was fixed at export
  time and cannot be turned off at run time.
- Nonzero `weight_prepacked` requires FP16 or BF16 input `A` in the default
  compact build or a full build, because only the CUDA fpA_intB path consumes
  this layout.
- `weight_prepacked` must match the layout the selected kernel expects: `1` is
  the SM80 layout, `2` is the native SM90 (Hopper) layout. `2` additionally
  requires a compute-capability 9.0 device and `block_size ∈ {64, 128}` and is
  rejected otherwise.

---

### 6.3 fpA_intB Tactic Autotune Cache

The fpA_intB profiler (§6) tunes CUTLASS/CUDA tactics per problem shape. By
default this is in-process only and re-run every session. When a cache location
is configured, tuned tactics are **persisted to disk** and reused across
sessions, and the first-time tuning cost is reduced. Design details:
[gemm_profiler_cache.md](gemm_profiler_cache.md).

**Reduced first-time sweep + lazy fallback.** Instead of profiling a dense
`M = 1 … 8291` sweep at construction, the profiler now tunes a small bucket set
(`{1,2,4,…,2048}` by default, clamped to the problem range and always including
`M=1` and the top bucket). If a runtime `M` maps to an unprofiled bucket, that
single bucket is profiled lazily on first use and kept in the in-process map for
the rest of the session. Lazy profiling is skipped
while a CUDA graph is being captured (profiling kernels/events/allocations are
illegal during capture), so run a
warmup inference **before** capture to tune any `M` buckets your captured graph
needs (a graph-enabled session does this itself for INT8 layers that take the
large-`M` dequantization route, §6.6). Set `ORT_FPA_INTB_PROFILE_M` (comma-separated) to override the bucket set;
its maximum also sets the initial
profile range.

**Load on create, save on close.** When a session is created, each
`MatMulNBits` kernel loads matching tactics from the cache before profiling, so
only missing buckets are tuned. If another session or process changed the cache
file since this process last read or wrote it, the file is read again first.
Newly tuned tactics (from the construction-time sweep and from lazy profiling)
are only staged in memory while the session runs. They are written to disk once,
when the session closes (`~CUDAExecutionProvider` for the built-in EP, `~CudaEp`
for the CUDA plugin EP), so neither session creation nor inference does any
cache file writes. Tactics of sessions still alive at process exit are written
when the provider library is unloaded.

**Enabling persistence.** Persistence is opt-in. Provide a directory, an
explicit file prefix, or enable the model sidecar, via environment variable or
session-config option:

| Env var | Session-config key | Effect |
|---------|--------------------|--------|
| `ORT_CUDA_GEMM_TACTIC_CACHE_DIR` | `ep.cuda.gemm_tactic_cache_dir` | Directory for the cache file; the file name is derived from the hardware signature. |
| `ORT_CUDA_GEMM_TACTIC_CACHE_PREFIX` | `ep.cuda.gemm_tactic_cache_prefix` | Explicit file prefix; writes `<prefix>.matmulnbits_fpa_intb.tsv`. |
| `ORT_CUDA_GEMM_TACTIC_CACHE_TO_MODEL` | `ep.cuda.gemm_tactic_cache_to_model` | `1` stores the cache next to the model as `<model_path>.matmulnbits_fpa_intb.tsv`. Ignored for models loaded from bytes. |
| `ORT_CUDA_GEMM_TACTIC_CACHE_MODE` | `ep.cuda.gemm_tactic_cache_mode` | `load_save` (default): load on create, save on close. `load`: read-only, never writes (e.g. a pre-tuned cache shipped with an application). `save`: ignore existing rows, re-tune, and save on close; the session profiles every shape again even if another session in the same process already tuned it (nodes with the same shape inside the session still share one tuning). Other values fail session creation. |

Resolution order: session-config prefix → session-config dir → model sidecar →
env prefix → env dir. A non-empty prefix wins over a directory, and an explicit
session-config location overrides the sidecar and both env locations. Each
setting is read from session config first and falls back to its env var. When
no location is set, nothing is
written and behavior is unchanged. Cache instances are process-global and keyed
by their resolved location, so all `MatMulNBits` nodes/sessions that resolve to
the same location share one cache, while sessions configured with different
locations each get their own. Missing cache directories are created on the first
write.

**Stale-tactic guard.** On load, each CUTLASS tactic read from disk is checked
against the tactics the current runner can actually dispatch (`getConfigs()`);
any row that no longer matches is dropped and that bucket is re-profiled, so a
parseable-but-incompatible cache row is never handed to the kernel.
Validation skips buckets above the session's fpA_intB launch limit when M chunking is enabled.

**File format.** A tab-separated file (`<prefix>.matmulnbits_fpa_intb.tsv`) with
`#`-prefixed header lines carrying a format version and a hardware/build
signature (GPU name, SM, CUDA runtime, ORT version/commit/build config), a
column-name row, and one row per `(problem shape, M bucket) → tactic`. Readers
map by column name, so appended columns are backward/forward compatible.

**Hardware guard.** On load, the file's signature must strictly match the current
`device_name`, `sm`, `cuda_runtime`, and `ort_version`; otherwise the file is
ignored and shapes are re-profiled. This prevents reusing tactics across different
GPUs or toolkit/ORT versions (e.g. RTX 4090 vs RTX 4060, which share `sm_89`).
`ort_git_commit`, `ort_build_config`, `multiprocessor_count`, and `cuda_driver`
are recorded in the header for diagnostics but are **not** part of the guard: a
tactic is only a config selected among `getConfigs()`, so a cross-commit or
cross-build reuse can at worst pick a slightly suboptimal (never incorrect)
tactic, and the stale-tactic guard above re-validates every CUTLASS tactic
against the current runner anyway. The header also carries a
`tactic_selection_version` that must match exactly; it is bumped whenever the
profiler's selection logic changes, so caches tuned under an older policy are
re-profiled even when the ORT version is unchanged.

**Offline tuning tool.** To pre-populate a cache without running your own
workload, use
[onnxruntime/python/tools/fpa_intb_tune.py](../../../onnxruntime/python/tools/fpa_intb_tune.py):

```bash
python -m onnxruntime.tools.fpa_intb_tune \
    --model model.onnx \
    --output-prefix /path/to/cache/mymodel \
    --m-values 1,8,16,32,64,128,256,512,1024,2048
```

It enables the fpA_intB path, the cache prefix, and the profile bucket set through
session config entries, creates a CUDA-EP session (which profiles the bucket set during
kernel construction), best-effort runs dummy inferences at each `M`, releases the session
so all staged buckets are flushed, validates the cache signature against the active CUDA
device and installed wheel, then prints the cache path and a summary of tuned shapes.
Buckets already in the cache are reused; pass `--retune` to profile every bucket
again (`ep.cuda.gemm_tactic_cache_mode=save`).
CPU fallback, missing files, incompatible signatures, and caches without successful
tactics are errors. BF16 dummy inputs use explicitly typed OrtValues.
The tool also requires a fresh session-specific record of selected tactics and verifies that
each full tactic configuration was persisted, so an unrelated cache or an unsaved correction
cannot report success. Valid cache hits succeed without rewriting the original
file. The tool currently requires a built-in CUDA Python package; CPU packages with a registered
CUDA plugin are rejected with an explicit build-metadata diagnostic. The cache itself supports
both built-in and plugin providers.

**onnxruntime-genai integration.** Two options:

1. *Environment variable* (no config change): export
   `ORT_CUDA_GEMM_TACTIC_CACHE_DIR=/path` before launching genai.
2. *genai_config.json* (recommended): add the session-config key under the
   decoder's `session_options`. genai forwards any unrecognized `session_options`
   entry to `AddConfigEntry`, so it reaches the CUDA EP:

   ```json
   "decoder": {
     "session_options": {
       "ep.cuda.gemm_tactic_cache_dir": "/path/to/cache",
       "provider_options": [ { "cuda": { "enable_cuda_graph": "1" } } ]
     }
   }
   ```

### 6.4 GEMV column tile (`CtaN`) by `M`

Each 128-thread GEMV block covers `CtaN * kInterleave` output columns. The tile
is chosen in
[dispatcher.h](../../../onnxruntime/contrib_ops/cuda/llm/fpA_intB_gemv/dispatcher.h);
for scale-only weights (no zero-points) it is:

| `M` | 4-bit / 8-bit `CtaN` | 2-bit `CtaN` |
|---|---|---|
| 1 | 8 (4-bit with `block_size=32`: 2, with 256 threads) | 4 |
| 2-3 | 8 | 4 |
| 4-15 | 4 | 4 |
| 8, narrow tile (below) | 2 | not eligible |

From `M = 4` the 4/8-bit kernel is register-limited, so its tile is halved. At
`M = 8` (the DFlash2 verify batch) a small-`N` projection still
launches only `N / (4 * kInterleave)` blocks, too few to fill the GPU, so a
further-halved `CtaN = 2` ("narrow") tile can double the block count. The tile
only decides which block covers which columns and every output keeps the same K
reduction, so results are bit-identical. Only the SM80-interleaved layouts
without zero-points qualify (4-bit `kStepK = 32`, 8-bit `kStepK = 16`, FP16 or
BF16, `N % (2 * kInterleave) == 0`); the Hopper layout, zero-point kernels, and
2-bit weights keep the default tile.

`PickM8GemvCtaN` in
[fpA_intB_gemv.h](../../../onnxruntime/contrib_ops/cuda/llm/fpA_intB_gemv/fpA_intB_gemv.h)
selects the narrow tile as follows. `W` is the number of bytes a 4-bit launch
streams: the packed weights plus one 16-bit scale per column and group,
`N * K / 2 + 2 * N * (K / block_size)`.

| Device | 4-bit | 8-bit |
|---|---|---|
| A100 (SM 8.0, 108 SMs) | scale-only: `3456 < N <= 4320`, or `K <= 3072` and `1728 < N <= 2560` | scale-only: `864 < N <= 1304` |
| H200 (SM 9.0, 132 SMs) | scale-only: `N <= 4224` and `W <= 28 MB`, or `4224 < N <= 5280` and `W <= 42 MB`; with bias: `4224 < N <= 5280` and `W <= 34 MB` | never |
| Other devices | `N / 16 <= 320` | `N / 8 <= 160` |

The dispatcher does not query the device. The caller reports it in
`Params::device_sm` (`major * 10 + minor`) and `Params::device_sm_count`;
`MatMulNBits` and its tactic profiler fill both from the execution provider's
device properties. A caller that leaves them at 0 gets the "Other devices" rule.
The A100 and H200 rules need both values, because an A30 is also SM 8.0 but has
56 SMs, and the 114-SM H100 PCIe and 78-SM H20 are also SM 9.0.

- **A100.** The windows have an upper bound because more blocks help only until
  the narrow tile crosses a resident-block wave boundary: five 4-bit narrow
  blocks fit per SM, so `N = 4320` fills all `108 * 5` slots and `N >= 4336`
  starts a second wave. There the narrow tile is 4-5% (`N = 4336`, `K = 1024`)
  to 58% (`N = 5120`, `K = 4096`) slower than the default. The windows apply to
  scale-only launches without activation scale, bias, or alpha-in-advance and
  with `block_size` 32, 64, or 128; any other A100 launch keeps the default
  tile. The measurements are in
  [matmul_nbits_small_m_experiments.md](./matmul_nbits_small_m_experiments.md#2026-10-27-a100-fpa_intb-gemv-m8-tile-dispatch-validation).
- **H200.** A narrow 4-bit block covers 8 columns and five fit per SM (92
  registers); a default block covers 16 columns and three fit (142-146
  registers). One wave therefore holds `132 * 5 * 8 = 5280` narrow columns
  against 6336 default columns.
  - `N <= 4224` (`132 * 32`): neither tile leaves the busiest SM more than 32
    columns, so the narrow tile gains only 2-5% on average from lower latency,
    and only while `W` is small. Beyond about 28 MB it is mostly a small loss at
    `3168 < N <= 4224` (median 0.5% for FP16 and 2.6% for BF16; at most 2.2% and
    4.6%).
  - `4224 < N <= 5280`: the default tile leaves some SMs 48 columns against 40
    for the narrow tile, which is 13% faster on average (7-18% for the middle
    80% of shapes). The gain fades as `W` grows and is gone at about 44 MB; the
    rule stops at 42 MB.
  - `N > 5280`: the narrow tile needs a second wave and is 6-83% slower up to
    `N = 6144`. Further up (measured for `block_size` 32 only) it is slower in
    78% of the shapes and faster by at most 5% in scattered windows that the
    rule does not chase.
  - With a bias the narrow kernel is 6-32% slower than the default one for
    `N <= 4224`: its K loop compiles differently (84 instead of 92 registers)
    and the penalty grows with `K`. Only the wave window of `4224 < N <= 5280`
    survives, up to 34 MB.
  - 8-bit never takes the narrow tile, with or without a bias: at `K <= 2048` it
    is faster in at most 55% of the shapes and by at most 6%, at `K = 3072-8192`
    about 4-5% (median; up to 8%) slower, and at `K = 9216-17408` about 8% (up
    to 10.5%) slower.
  - The caps are in bytes, not weight counts, because `block_size` 32, 64 and
    128 follow one curve in bytes but not in elements. As on the A100, the rule
    applies to launches without activation scale or alpha-in-advance and with
    `block_size` 32, 64, or 128; any other launch keeps the default tile. The
    same SM 9.0 / 132-SM pair is reported by H100 SXM, H800 and GH200, which
    share the rule but were not measured. The measurements are in
    [matmul_nbits_small_m_experiments.md](./matmul_nbits_small_m_experiments.md#2026-10-28-h200-fpa_intb-gemv-m8-tile-dispatch-tuning).
- **Other devices** keep the `grid.y` cutoffs from the first H200 tuning pass.
  The H200 now has its own rule above, so these remain only where no rule was
  measured. That first pass covered FP16/4-bit and BF16/8-bit; FP16/8-bit and
  BF16/4-bit reuse the cutoff of the layout they share and have **not** been
  measured on other devices. The cutoffs also apply to launches with a bias,
  which slow the narrow tile down on the H200 and were not measured elsewhere.
  Both rules depend on SM count and per-block resource use, so re-measure the
  narrow versus default tile at the window edges on a new device or after
  changing the kernel's register or shared-memory footprint.

### 6.5 Tensor-core INT8 GEMV (SM 9.0)

The scalar GEMV converts, scales and multiplies every weight once per
activation row. On the Qwen3.8 INT8 decode projections that costs about 11
thread instructions per weight and reaches only 28-37% of the H200 DRAM
bandwidth. For BF16 activations and symmetric INT8 weights,
[int8_tc_gemv.cuh](../../../onnxruntime/contrib_ops/cuda/llm/fpA_intB_gemv/int8_tc_gemv.cuh)
makes the weights the A operand of `mma.sync.m16n8k16` (BF16 inputs, FP32
accumulation) and the 1-8 activation rows the B operand, so all activation rows share each dequantized weight.

- **Gate** (`CanUseInt8TensorCore` in
  [dispatcher.h](../../../onnxruntime/contrib_ops/cuda/llm/fpA_intB_gemv/dispatcher.h)):
  `Params::tensor_core`, BF16 activations, symmetric INT8 weights in the SM80
  interleaved layout (no zero points, bias, activation scale or
  alpha-in-advance, and `alpha == 1` because the kernel does not apply it),
  device SM 9.0, `1 <= M <= 8`, `N % 16 == 0`,
  `K % 64 == 0`, `K % block_size == 0` and 16-byte-aligned activation and
  weight pointers, and a loaded kernel compiled for SM80+ (checked via
  `cudaFuncGetAttributes`, including PTX JIT loads). Every other launch keeps the scalar kernel and its tile rule
  (§6.4).
- **Layout.** The runtime's SM80 interleaved weights are consumed as they are.
  The K permutation of that layout is absorbed by choosing which activation
  words feed each `mma`.
- **Numerics.** The stored byte `q = value + 128`, placed in a BF16 lane, is
  exactly `q * 2^-133`. One `fma.rn.bf16x2` with `2^126` and `-1` turns a pair
  of them into `(q - 128) / 128` (exact), a `mul.rn.bf16x2` by `128` produces
  the exact BF16 integer `q - 128`, and a second `mul.rn.bf16x2` multiplies by
  the group scale, so a weight is `bf16_rn((q - 128) * scale)` with no
  post-accumulation unscaling. The weights therefore equal the scalar kernel's
  `bf16_rn((q - 128) * scale)` across the entire finite BF16 scale range
  (including subnormal scales below `2^-119` down to `2^-133`). No
  scale-dependent pre-scaling is involved, so large scales cannot overflow and
  tiny scales are not rounded prematurely or flushed to zero. Products
  accumulate in FP32 and the warps' partial sums are reduced through shared
  memory in a fixed order, so a row's result does not depend on `M`.
- **Launch configuration.** `LaunchInt8TcGemvAuto` picks the K split (4 or 8
  warps), the prefetch depth and the blocks per SM from the block count
  `N / 16` relative to the SM count, so that the grid fits in one wave.
- **Overlap with the previous kernel.** On SM 9.0+ a node with constant weights
  and scales may start while the previous kernel still runs (programmatic
  dependent launch). It loads its first weights right away and its activations
  after `griddepcontrol.wait`. The tactic profiler times a kernel alone and
  cannot see this, so nodes with `M <= 8` and `K >= 2048` run this GEMV instead
  of a tuned tactic (§6.3), but only where the launch really overlaps: the driver
  accepts the launch attribute, the loaded kernel has SM 9.0 code, and neither
  `ORT_MATMUL_NBITS_PDL` nor `ORT_DENSE_PDL` is `0`. Everywhere else, and with
  deterministic compute, the choice is the same as for the other nodes.
- **L2 prefetch.** A launch that overlaps can also request the weights of the
  next `ORT_MATMUL_NBITS_L2_PREFETCH` K steps for the L2 cache (§8).
- **Early dependent-launch trigger.** The tensor-core kernel and the scalar GEMV
  kernel (`kernel` in `dispatcher.h`) issue `griddepcontrol.launch_dependents`
  first thing on SM 9.0+. A successor launched with programmatic dependent
  launch (the hyper-connection down kernel of Qwen3.8-Flash-Next) can then
  start and prefetch its constant weights while the GEMV runs; it reads the
  output only after `griddepcontrol.wait`. Plain launches and older
  architectures are unaffected. The effect was measured together with the same
  trigger in the gate-mul kernel of `GatedAdd`: 1.4-1.7% per `S = 8` decode
  cycle, generated tokens identical in 45 of 45 runs.
- **Switch.** `ORT_DISABLE_FPA_INTB_GEMV_TC=1` restores the scalar kernel
  (§8). Session option `ep.cuda.disable_fpa_intb_gemv_tc` takes precedence.
  Both accept `0` or `1` and are resolved once during kernel construction.
  The resolved flag is passed to the tactic profiler (§6.3) and dispatch.
  In-memory and persistent tactic-cache keys include the flag, and the
  selection-version bump invalidates measurements from the previous kernel.
- **Measured (H200, `M = 8`, `block_size = 32`, cold weights).** With the final
  range-free dequantization above, standalone kernel latency against the scalar
  `fpA_intB_gemv` kernel is `24.9 → 14.3 µs` for `in_proj` (`N = 16480`,
  `K = 2560`), `12.7 → 10.6 µs` for `out_proj` (`N = 2560`, `K = 6144`), and
  `~20.0 → 12.6 µs` for `N = 13952`, `K = 2560` (earlier versions that folded
  `2^67` into the scale or kept a `1/128` weight factor took `13.0 / 9.7 / 11.8 µs`
  and `13.5 / 10.0 / 12.1 µs`). On the final revision of #33689 (merged with
  `main` `0a12bc0480`, #33714 `ebde3f13e5`, #33707 `204d6593c0`, and
  #33650 / #32126 `78d59a59c7`; GenAI #2808 `5d561a2f5`; `B = 1`, DFlash2
  `S = 8`, mean of 2 rotated GPU rounds x median of 5 runs), toggling
  `ORT_DISABLE_FPA_INTB_GEMV_TC` from `1` to `0` shortens the decode cycle at
  2K / 8K / 32K context by `-4.5% / -4.7% / -4.3%` (`11.37 → 10.85`,
  `11.54 → 10.99`, `11.74 → 11.24 ms`) on `all_int4`, `-5.3% / -4.1% / -5.2%`
  (`11.29 → 10.70`, `11.38 → 10.91`, `11.78 → 11.16 ms`) on `top16`, and
  `-5.1% / -5.3% / -4.9%` (`11.29 → 10.71`, `11.47 → 10.87`,
  `11.81 → 11.23 ms`) on `top08`. Across the full #33689 diff (baseline provider
  built from the same companion PRs without #33689 vs the final #33689 provider,
  with all other PRs and package options held constant), the decode cycle at
  2K / 8K / 32K drops from `13.82 / 13.96 / 14.02 ms` to
  `10.85 / 10.99 / 11.24 ms` (`-21.4% / -21.3% / -19.9%`) on `all_int4`,
  `14.29 / 14.66 / 14.59 ms` to `10.70 / 10.91 / 11.16 ms`
  (`-25.1% / -25.6% / -23.5%`) on `top16`, and `14.42 / 14.51 / 14.92 ms` to
  `10.71 / 10.87 / 11.23 ms` (`-25.7% / -25.1% / -24.7%`) on `top08`.


### 6.6 Large-M INT8 and INT4: dequantize once + cuBLAS (SM 9.0 default)

The CUTLASS mixed-input GEMM converts every weight again for each row chunk
(§6.2) and reaches about 300 TFLOPS on H200, where a BF16 cuBLAS GEMM on the same
shapes reaches about 730 TFLOPS. For large `M` the dense INT8 layers therefore
expand the weights once per call into a row-major `[N, K]` scratch matrix
(`DequantizeInt8InterleavedKernel` in
[int8_dequant.cuh](../../../onnxruntime/contrib_ops/cuda/llm/fpA_intB_gemv/int8_dequant.cuh))
and run one cuBLAS GEMM instead of the CUTLASS launches. With
`ep.cuda.matmul_nbits_fp8_prefill`, INT4 nodes run these products as FP8 GEMMs
instead (§6.9).

- **Gate** (`ComputeFpAIntBDequantGemmMinM` in
  [matmul_nbits.h](../../../onnxruntime/contrib_ops/cuda/quantization/matmul_nbits.h),
  decided per node during kernel construction): FP16 or BF16 activations,
  symmetric INT8 weights (no zero points, no bias) in the SM80 interleaved layout
  (weights prepacked for SM 9.0 keep CUTLASS), `N % 16 == 0`, `K % 64 == 0`, a
  power-of-two `block_size >= 16` that divides `K`, and
  `N * K * sizeof(T) <= 256 MiB`. A 1.3 GiB LM head therefore keeps CUTLASS.
  At run time the route is also skipped under CUDA graph capture (the scratch
  would be allocated during capture) and with deterministic compute, which keep
  the CUTLASS path. Because the captured launch uses the CUTLASS tactic of its
  `M` bucket and cannot profile during capture, a session with CUDA graphs
  enabled (`enable_cuda_graph` for the CUDA EP, the equivalent runtime
  configuration for the plugin EP) tunes that bucket, and the remainder bucket
  of a row-chunked `M`, in the warmup run that takes this route, before the
  scratch is allocated. Without it the warmup would never profile the CUTLASS
  path and the capture would fail with "No valid fpA_intB MatMulNBits tactic".
  Decode (`M <= 16`) is untouched at the default threshold;
  a configured threshold below 17 would also move GEMV-sized `M` onto this route
  and is not recommended.
- **Threshold.** `M >= ep.cuda.fpa_intb_dequant_gemm_min_m` (else
  `ORT_FPA_INTB_DEQUANT_GEMM_MIN_M`). The default is 512 on SM 9.0, where it was
  tuned, and 0 elsewhere; `0` disables the route. Like the other `ep.cuda.*`
  knobs it is resolved once during kernel construction, an explicit session
  option beats the environment variable, and anything but an integer in
  `[0, INT_MAX]` (negative, empty, text) fails session initialization. On H200
  the sweep over 128 / 256 / 512 was 3-5% slower, 0-3% slower and 2.5-3.5%
  faster than CUTLASS for 128-512-token prompts: the extra pass reads 1 B and
  writes 2 B per weight, so the route only pays once the GEMM is large.
- **Numerics.** A weight is `(q - 128) * scale` in fp32 with one rounding to the
  activation type, the same value the GEMV kernels and the CUTLASS converter use
  (probing all `93.6M` weights of the Qwen3.8-Flash-Next `16480 x 2560`,
  `2560 x 6144`, and `13952 x 2560` nodes with `M = 512` identity slices gives `0`
  mismatches between `dequant+cuBLAS` and CUTLASS). Against an FP64 reference of
  those exact BF16 weights at `M = 512, 1024, 2048, 4096, 8192`, `dequant+cuBLAS`
  has `1.11e-4 .. 1.87e-4` relative RMS error across all shapes: its output is
  bitwise identical (`0.0` difference) to CUTLASS whenever CUTLASS selects
  `split_k = 1` (`16480 x 2560` and `13952 x 2560` at all `M`, and `2560 x 6144`
  at `M = 4096, 8192`), and is closer to the FP64 reference than CUTLASS on
  `2560 x 6144` at `M = 512, 1024, 2048` (`1.83e-4` vs `2.15e-3 .. 2.98e-3`
  relative RMS, cosine similarity `>= 0.9999956`), where CUTLASS reduces split-K
  partial sums in BF16. In full-model long-prompt verification on the final
  #33689 stack (`ep.cuda.fpa_intb_dequant_gemm_min_m = 512` vs `0`, with all
  other settings held constant; `ORT_FPA_INTB_DEBUG=1` confirms `97`
  `dequant+cuBLAS` launches per prefill chunk at `M = 512, 1024, 2048, 4096, 8192`,
  `388` launches across four 8192-token chunks at `32768`, and `0` launches when
  `min_m = 0` or `M = 256`):
  - Across 55 natural-text prompts per package (`10` each at `512, 1024, 2048,
    4096, 8192` tokens and `5` at `32768` tokens = `165` pairs across `all_int4`,
    `top16`, `top08`), the first generated token agrees in `158 / 165` (`95.8%`)
    runs (`53/55`, `53/55`, `52/55`; `100%` at `4096` and `32768`).
  - Across the 27 natural MMLU-Pro prompts with `>= 512` tokens (`512..1150`
    tokens) on all three packages (`81` evaluations), `min_m = 512` scores
    `54 / 81` (`66.7%`, `17 / 17 / 20`) vs `51 / 81` (`63.0%`, `17 / 16 / 18`)
    for `min_m = 0`, with `80 / 81` (`98.8%`) first-token agreement.
  - Across 30 MMLU-Pro prompts per package padded with natural-text history to
    exact lengths `1024, 2048, 4096` (`10` per length = `90` evaluations),
    `min_m = 512` scores `57 / 90` (`63.3%`, `21 / 18 / 18`) vs `56 / 90`
    (`62.2%`, `19 / 19 / 18`) for `min_m = 0`, with `81 / 90` (`90.0%`) answer
    agreement and `84 / 90` (`93.3%`) first-token agreement.
- **Memory.** The scratch is `N * K * sizeof(T)` bytes (84 MB for the largest
  Qwen3.8-Flash-Next layer, `in_proj`), taken from the arena for one call.
  Both estimates charge it: the Level-1 workspace becomes
  `max(CUTLASS workspace, N * K * sizeof(T))` for every admitted `M` at or above
  the threshold (the session option is passed to the estimator through
  `WorkspaceEstimatorConfig`; an invalid value leaves the node without a
  workspace estimate, like an invalid chunk size), and Level 2
  (`DeclareWorkspaceRequirements`) declares the same maximum. The route profiles
  only in a graph-enabled session and then before the scratch exists, so the
  lazy-profile peak keeps the CUTLASS figure. The Level-2
  figure is exact when the route runs and an upper bound when graph capture or
  deterministic compute keep CUTLASS. The last-compute workspace probe used by
  the tests reports the scratch size when the route ran.
- **Measured (H200, BF16, group 32).** `in_proj` (`N = 16480`, `K = 2560`):
  dequantization 50 us, dequantization + GEMM 110 us at `M = 512` and 944 us at
  `M = 8192` against CUTLASS 128 / 2050 us. `out_proj` (`N = 2560`, `K = 6144`):
  22 us, 47 us and 350 us against CUTLASS 723 us at `M = 8192`. On the final
  #33689 stack (`main` `0a12bc0480` + #33714 `ebde3f13e5` + #33707 `204d6593c0` +
  #33650 / #32126 `78d59a59c7` + #33689 final head, GenAI #2808 `5d561a2f5`,
  package config `prefill.chunk = 8192` and `qmoe_row_tile_size = 8192`, 2 rotated
  GPU rounds x median of 5 runs), enabling the route (`min_m = 512` vs `0`)
  reduces TTFT at `512 / 1024 / 2048 / 8192 / 32768` tokens by
  `-2.6% / -3.5% / -6.8% / -11.0% / -11.2%` (`650.5 → 579.2 ms` at 8192,
  `2752.6 → 2444.2 ms` at 32768) on `all_int4`,
  `-3.8% / -5.4% / -7.4% / -11.8% / -11.2%` (`672.1 → 593.1 ms` at 8192,
  `2839.7 → 2522.0 ms` at 32768) on `top16`, and
  `-0.6% / -3.7% / -6.5% / -11.2% / -10.8%` (`674.5 → 599.2 ms` at 8192,
  `2850.7 → 2544.0 ms` at 32768) on `top08` (and `-10.7% / -11.2% / -10.9%` at
  8192, `-11.5% / -11.2% / -10.7%` at 32768 against the baseline provider built
  without #33689); prompts under 512 tokens are unchanged.

#### INT4 weights

Symmetric INT4 nodes in the SM80 interleaved layout (`block_size` 32, 64 or 128, `N % 64 == 0`) take the same route.
`dequantize_kernel` in [dispatcher.h](../../../onnxruntime/contrib_ops/cuda/llm/fpA_intB_gemv/dispatcher.h) reuses the
GEMV kernel's indexing, interleaved converter and layout mapper, so `out[c][j]` is exactly the weight the GEMV
multiplies with activation `j` of column `c`, rounded the same way (converter output times the scale in the activation
type). An INT4 matrix expands 4x, so the route works in column slices: each slice is the largest multiple of 64 columns
whose `[cols, K]` copy fits the 256 MiB scratch cap (`FpAIntBDequantGemmSliceColumns`); a slice is dequantized and its
output columns written by one cuBLAS GEMM (`ldc = N`), and the next slice reuses the scratch in stream order. The
estimators charge one slice. Muse Glimmer 1.5 (H200, BF16, `gate_up` `39936 x 6656` in two slices, `down`
`6656 x 19968` in one): 32K-token prefill went from 6475 to 9432 tok/s at 4096-row chunks and 10020 tok/s at 8192-row
chunks; the CUTLASS INT4 GEMMs had reached about 360 TFLOPS, the BF16 cuBLAS GEMMs reach 650-770. The KLD of the full
model against its BF16 reference is unchanged (0.01518 vs. 0.01529).

---

### 6.7 Tensor-core INT4 GEMV for 2-16 rows (SM 9.x)

From `M = 2` on, the scalar INT4 GEMV is issue bound for the same reason as INT8
(every weight is converted and multiplied once per activation row), and the
profiled CUTLASS tactics use 16-row tiles at a fraction of the DRAM bandwidth.
For BF16 or FP16 activations and symmetric group-32 INT4 weights in the SM80
interleaved layout, `LaunchBf16Int4TcGemv` / `LaunchFp16Int4TcGemv` (kernel in
[int4_tc_gemv.cuh](../../../onnxruntime/contrib_ops/cuda/llm/fpA_intB_gemv/int4_tc_gemv.cuh))
serve `2 <= M <= 16` rows on SM 9.x when `Params::tensor_core` is set; the
dispatcher calls them ahead of the scalar kernel, so the tactic profiler (§6.3)
compares them with CUTLASS for the `M` buckets up to 16 (the CUDA-kernel tactic serves
`M = 16` only where this kernel applies, `canUseInt4TensorCoreGemv`). Single-row decode
keeps the scalar kernel's tuned variants.

- **Mapping.** The weights are the A operand of `mma.sync.m16n8k16` (BF16 or
  FP16, FP32 accumulation) and one or two 8-row tiles of activations the B
  operand, with the lane mapping and dequantization of the short GEMM
  (`(c - 8) * scale` rounded to the activation type once, as the scalar kernel
  and the CUTLASS dequantizer do).
- **Pipelining.** Each block covers one to four 16-column tiles with K-split
  warps over 128-wide steps; each warp keeps one or two steps of weight and
  scale loads in flight, while the activations (L2 resident) are loaded just
  before use so they take no pipeline registers (or, for the 9..16-row down
  configuration, with the step's weights). Partial sums are reduced
  through shared memory in a fixed order, so a row's result does not depend on
  `M` within one configuration (shapes whose 2..8-row and 9..16-row
  configurations split K differently round differently above eight rows).
- **Cluster split-K** (`LaunchTcGemvSplit`, SM 9.x). A deep K (`K >= 16384`,
  `N % 64 == 0`: down) splits its 128-wide steps between the two blocks of a
  thread block cluster (grid `N / 64 x 2`, cluster `1 x 2`). Each block reduces
  its warps' sums in shared memory, and rank 0 adds rank 1's from distributed
  shared memory and writes the output, so the order of the sum is fixed. With
  four 16-column tiles per block, one activation load serves twice the columns,
  which halves the L2 activation reads per weight byte, and the grid keeps 208
  blocks of 8 warps (two per SM, one wave). The 2..8-row and 9..16-row
  configurations split K the same way, so a row's result does not depend on `M`.
  The launcher declines (and the unsplit configuration runs) when the device or
  the kernel image is below SM 9.0.
- **Configurations** (`LaunchTcGemvRows`, tuned on the Muse Glimmer
  projections and its 202048 x 6656 FP16 LM head by the effective time of each
  node in the captured verify graphs):

  | Rows | Shape | K-split warps x 16-column tiles, steps in flight, blocks per SM |
  |---|---|---|
  | 2..8 | K >= 16384, N % 64 == 0 (down), SM 9.x | cluster split-K x 2: 8 x 4, 1, 2 |
  | 2..8 | N >= 65536 (LM head) | 4 x 4, 1, 3 |
  | 2..8 | N >= 32768 (gate/up) | 4 x 2, 1, 6 |
  | 2..8 | 4096 < K < 16384 (q/k/v/gate) | 8 x 2, 1, 3 |
  | 9..16 | K >= 16384, N % 64 == 0 (down), SM 9.x | cluster split-K x 2: 8 x 4, 1, 2, activations loaded with the weights |
  | 9..16 | N >= 32768 | 4 x 4, 1, 3 |
  | 9..16 | K >= 16384 (down without the split) | 8 x 2, 1, 2, activations loaded with the weights |
  | 9..16 | K > 4096, N < 16384 | 4 x 2, 2, 4 |
  | other | | 8 x 2, 2, 2 (8 x 1, 4, 2 when `N % 32 != 0`) |

  Isolated replays of one node are misleading for this tuning: they keep
  matrices up to ~60 MB partly in L2, while a decode step streams them cold.
  Judge a configuration by the whole captured graph, too: a kernel that holds
  more registers or shared memory per SM leaves less room for its PDL successor
  to start early, which can give back its own gain (a `cp.async` weight ring cut
  q/k/v/gate from 22.9 to 20.3 us at 16 rows but delayed the QK norm kernel
  after it by 1.7 us, and the 16-row verify graph got 70 us slower).
- **Programmatic dependent launch.** The first weight stages load before
  `griddepcontrol.wait`; activations are read and the output written after it.
- **Effect.** On H200 with the Muse Glimmer projections at `M = 8` (an 8-row
  speculative verification step): q/k/v/gate (N 8704, K 6656) 33 -> 21 us,
  o (6656 x 4096) 21 -> 10 us, gate/up (39936 x 6656) 71 -> 55 us and down
  (6656 x 19968) 59 -> 33 us, against the previously selected scalar or CUTLASS
  kernels. The 2..8-row configurations above then cut the effective time per
  node in the 8-row verify graph from 56.6 to 46.2 us (gate/up) and from 17.2 to
  14.3 us (q/k/v/gate), and the whole graph by 10.6% together with the FP16 LM
  head (202048 x 6656). The head takes 193 us at 8 rows and 250 us at 16 rows
  instead of 286 / 289 us for a CUTLASS split-K tactic, which also rounded about
  a quarter of the logits differently from the correctly rounded FP32 sum (the
  GEMV: under 1%). At 16 rows, down (6656 x 19968) with sixteen K-split warps
  fit one block per SM, so its 208 blocks ran in two waves; eight warps with two
  blocks per SM run in one: 39.6 -> 37.6 us, the 16-row verify graph -1.5%. The
  cluster split-K then takes down from 29.0 to 27.1 us at 4 rows, 30.0 to
  27.2 us at 8 rows and 37.7 to 35.6 us at 16 rows (the verify graphs -1.4%,
  -2.3% and -1.3%); the same split was slower for q/k/v/gate, o and gate/up, and
  splits that kept 32-column tiles were slower for every projection. The
  tactic selection version is 6 with these kernels, so cached tactics are
  re-profiled.

### 6.8 Fused SwiGLU (`activation = "swiglu"`)

A gate/up projection followed by the default `SwiGLU` can run as one MatMulNBits
whose rows alternate blocks of 4 gate and 4 up rows (`[g0..g3, u0..u3, g4..g7,
u4..u7, ...]`). Blocks of 4 match the SM80 interleaved layout, where each group of
4 output columns is one contiguous chunk, so an offline builder can permute either
the logical rows or the prepacked chunks.

- **GEMV epilogues.** The scalar kernel reduces a tile of whole 8-column blocks and
  writes `SwiGluActivation(bf16(gate), bf16(up))` to row stride `N / 2`; the INT4
  tensor-core GEMV pairs lane `g < 4` (gate columns `g`, `g + 8` of its 16-column
  tile) with lane `g + 4` (`__shfl_xor` 16). Both round the projections to the
  activation type first, so with the same tactic the result is bit-identical to the
  unfused graph. The paired-K and INT8 tensor-core GEMVs and the SM 12.x short GEMMs
  have no fused epilogue and are skipped: `ep.cuda.fpa_intb_gemv_paired_k` has no
  effect on these nodes, also when it is `"force"`.
- **Other routes.** A CUTLASS tactic writes the `[rows, N]` product of each launch
  into a staging buffer, and the dequantize + cuBLAS route (§6.6) one column slice
  (a multiple of 64 columns) of at most the rows per launch at a time; a vectorized
  `LaunchSwiGLUBlock4` kernel then writes the activated half-width columns into `Y`.
  The staging buffer is declared as a second workspace slot and counted in the
  Level-1 estimate.
- **Tactics.** The profiler (§6.3) times each candidate as the node runs it, the GEMV
  with its fused epilogue and a CUTLASS kernel together with the staged activation, and
  keeps the choice under its own cache key. A SwiGLU node and its unfused projection may
  thus run different kernels, which round a projection differently: the scalar GEMV
  accumulates in the activation type, and a split-K tactic rounds its partial sums to it.
- **Scope.** INT4 weights on the fpA_intB path in the SM80 layout (`weight_prepacked`
  0 or 1; the SM90 layout's GEMV tiles cover fewer than 8 columns), `N % 8 == 0`, no
  bias. The WebGPU, DML, QNN, WebNN, OpenVINO and MIGraphX execution providers do not
  claim such nodes, and the CPU and JS kernels reject the attribute; the MatMulNBits
  bias, MLP, QKV and QLoRA fusions leave them alone.
- **Effect.** Muse Glimmer 1.5 30B on H200 (52 gate/up projections, N 39936):
  single-stream decode +2.2% (156 -> 160 tok/s), 16-row speculative verification
  +0.8%, with identical greedy tokens.

### 6.9 FP8 prefill (opt-in, SM 9.0)

With `ep.cuda.matmul_nbits_fp8_prefill = "1"` (or `ORT_MATMUL_NBITS_FP8_PREFILL=1`),
4-bit nodes with BF16 or FP16 activations run the rows that take the dequantize +
cuBLAS route (§6.6, `M >= ep.cuda.fpa_intb_dequant_gemm_min_m`, 512 by default) as
FP8 E4M3 GEMMs. Decode-sized products keep the exact paths, and so do CUDA graph
capture and deterministic compute.

- **Operands** ([fp8_prefill.cuh](../../../onnxruntime/contrib_ops/cuda/llm/fpA_intB_gemv/fp8_prefill.cuh)).
  Each activation row is divided by the smallest power of two that brings its largest
  `|value|` to at most 448, and each weight column of a slice by the power of two that
  bounds `8 * max |group scale|` (`|q - 8| <= 8`). Both divisions are exact, so every
  value is rounded once, to E4M3 (nearest even, saturating). The weight slice comes
  from the same dequantization kernel as §6.6 (`dequantize_kernel<..., Fp8Out>`).
- **GEMM.** cuBLASLt with outer-vector scaling (`CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F`
  for both operands, cuBLAS 12.9+) multiplies the FP32 sums by the row and column scales
  and writes the activation type directly. It applies the column scales first, so a node
  with a column scale that could overflow the largest possible sum keeps the BF16 / FP16
  route (checked once, when the scales are packed). Activation rows are quantized 8192 at
  a time; the column slices and the `activation = "swiglu"` staging are those of §6.6.
  Heuristic results are cached by shape and pointer alignment. If cuBLASLt has no
  algorithm (or rejects the scale mode) for any launch, including a later one with a
  different last chunk, the BF16 / FP16 route recomputes the whole output.
- **Scratch.** One E4M3 weight slice with its column scales, up to 8192 E4M3
  activation rows with their scales, and 4 MiB of cuBLASLt workspace
  (`MatMulNBitsFp8PrefillScratchBytes`). The Level-1 and Level-2 workspace estimates
  include it from the route's threshold on.
- **Speed** (H200, Muse Glimmer 1.5 30B). The projections at 8192 rows run 1.65-1.76x
  faster than BF16 (1.4-1.5 vs. 0.8-0.9 PFLOPS). 32K-token prefill goes from 9,832 to
  13,813 tok/s (TTFT 3.33 -> 2.37 s). On SPEED-Bench c1 with DFlash 2 tree drafting,
  TTFT drops 24-33% in every cell and geomean output throughput goes from 318.5 to
  349.4 tok/s (+9.7%).
- **Accuracy.** KLD against the BF16 reference, with the prompt prefilled through this
  route and the scored rows computed exactly (as decoding after an FP8 prompt):
  0.01431 -> 0.01443, top-1 agreement 96.56% -> 96.49%. Logits computed by the FP8
  GEMMs themselves (here, every scored row of a long prefill): 0.0161 -> 0.0212. In
  practice that applies to the first generated token only. MMLU-Pro (200 questions):
  170 -> 169. The 179 prompts below 512 tokens give identical outputs; 2 of the 21
  longer ones change, and one of those changes its answer.

### 6.10 Large-M W8A8: INT8 tensor cores (SM 12.x, SM 8.9)

GeForce Blackwell runs INT8 MMAs at four times the BF16 rate and RTX Spark at
twice the rate, so prompts can trade the block scales and the BF16 activations
for one INT8 scale per output column and one per row:

1. the prepacked weights are re-quantized once per call to INT8 with one scale
   per column (`max|w| / 127`),
2. every row of `A` is quantized to INT8 with one scale,
3. `Y = float(sum) * row_scale * column_scale`, rounded once. The INT32 sums are
   exact for `K <= 133144`.

No finite result is lost to an intermediate value, also at the ends of the BF16
range: a row scale of `2^96` or more is multiplied last, because `sum * row_scale`
could overflow before a small column scale brings the product back, and rows and
columns with a maximum below `2^-64` are multiplied by `2^64` before
`127 / maximum` is computed.

**Eligibility.** Symmetric weights in the SM80 layout, no bias, `N % 16 == 0`,
`K % 64 == 0`, `M >= 512` (`ORT_FPA_INTB_W8A8_MIN_M`; the default is off on SM 12.1
and other devices). INT8 activations have to be allowed: `accuracy_level = 4`, or
`accuracy_level = 0` with `ep.cuda.matmul_nbits_w8a8_prefill = 1`. INT4 weights take
the route on SM 12.x with the value `2` only. `activation = "swiglu"` also requires
the fused kernel (§6.8). Deterministic compute and CUDA graph capture keep CUTLASS. The alignment of
`A` and `Y` decides per call: the fused kernel needs 32 bytes for both, the cuBLAS
route 16 bytes for `A` and 8 for `Y`. INT8 weights take the first of the two that
fits and INT4 weights the fused kernel only; other tensors keep CUTLASS.

**Fused kernel (SM 12.x).** `w8a8_prefill_sm120.cu` keeps the sums of a 256 x 128
tile in the registers of one thread block per SM and writes `Y` directly. The
cuBLAS route (SM 8.9, less aligned tensors, or `ORT_FPA_INTB_W8A8_FUSED=0`) runs a
cuBLAS INT8 GEMM and converts its INT32 output in a second kernel, which moves 8
more bytes per output value through memory. The results are the same bits:

- the quantizers write the INT8 copies in MMA fragment order, so a pipeline stage
  (64 K values) is two bulk copies and a fragment is one shared-memory load;
- the tiles and their K steps are one sequence that is cut into equal ranges, one
  per SM. As the sums are exact, the cut cannot change a result. The blocks of a
  tile add their sums in the order in which they arrive, and the last one writes
  the output, so no block waits for one that has not started. Small outputs share
  tiles between SMs the same way.
- NaN and infinite rows or columns are computed from the unquantized operands.
- Fused `activation = "swiglu"` is supported by the SM 12.x fused W8A8 kernel: it
  stages at most `kW8A8SwiGluRows` (1024) output rows at a time and runs
  `LaunchSwiGLUBlock4` before the next launch overwrites the staging buffer. The
  fused kernel accepts up to 512M weight elements. The cuBLAS route retains its
  128M-element cap, including when alignment prevents using the fused kernel.

### 6.11 SM 12.0 TMA decode GEMV (`tma_gemv_sm120.cu`)

For large 4-bit weights (at least 14 MB of codes + scales, `K % 256 == 0`,
`N % 64 == 0`) and `1 <= M <= 32` rows on SM 12.0, `MatMulNBits` (constant symmetric INT4,
`block_size = 32`, SM80 layout, `short_scales` where `-24 * scale` is exact, no bias,
PDL and tensor-core GEMV enabled) dispatches to the shared TMA decode kernel in
[tma_gemv_sm120.cu](../../../onnxruntime/contrib_ops/cuda/llm/common/tma_gemv_sm120.cu)
(also supporting NVFP4 weights). Each block computes 128 output columns, streams
256-K weight/scale stages with 2D TMA copies while overlapping the preceding kernel
via PDL, stages activations once for all 128 columns, and splits `K` across clusters
of up to 2 blocks when `2 * ceil(N / 128) <= num_sms`. `activation = "swiglu"` is
fused in the epilogue. Compiled in `onnxruntime_providers_cuda[_plugin]_sm120_tma`
under `ORT_ENABLE_BLOCKQUANT_SM120`. Set `ORT_TMA_GEMV=0` to disable.

The kernel belongs to the native SM 12.x sources (`onnxruntime_providers_cuda_sm120`,
built whenever native SM 12.x code is requested). Builds without native code for the
device keep the cuBLAS route: for example a build for `120-real` on SM 12.1, or for
`120-virtual` only. INT4 weights then keep CUTLASS.
`ORT_FPA_INTB_DEBUG=1` prints which kernel ran.

| RTX 5090, BF16, block 32, `M` x `N` x `K` | cuBLAS route | fused | |
|---|---:|---:|---:|
| 4096 x 12352 x 2048 | 509 us | 306 us | -40% |
| 8192 x 12352 x 2048 | 1064 us | 569 us | -47% |
| 4096 x 2048 x 4096 | 147 us | 119 us | -19% |
| 1024 x 12352 x 2048 | 141 us | 97 us | -31% |
| 512 x 2048 x 4096 | 40 us | 42 us | +5% |

The minimum of 512 rows is that of §6.6. No measurement around it is recorded for
SM 12.0 or SM 8.9: the table compares the two W8A8 kernels with each other, not with
the CUTLASS GEMM that runs below the minimum. The usage text of
[profile_matmul_nbits.py](../../../onnxruntime/test/python/transformers/profile_matmul_nbits.py)
has a command that times both sides.

**Memory.** INT8 copies of the weights and of up to 32 MiB of rows (8 MiB on
integrated GPUs, whose L2 cache is smaller), plus 128 KiB per SM: 54 MiB instead of
157 MiB for `4096 x 12352 x 2048`. Longer inputs run in several launches. The Level-1
and Level-2 workspace estimates do not know the alignment of the tensors and charge
nodes with INT8 weights the larger scratch of the two routes.

## 7. Bias Handling

Only the router specialization (§4.3) fuses bias inside the GEMV. For every other
fast-path shape, `TryMatMul2Bits` / `TryMatMul4Bits` / `TryMatMul8Bits` return `false` when bias is
present. `ComputeInternal` then:

1. Retries `TryMatMulNBits` with `bias = nullptr`; on success it adds the bias
   with a separate `MatMulNBitsBiasAdd` kernel (`LaunchMatMulNBitsBiasAdd`,
   accumulating in float for half/bfloat16 accuracy).
2. If the fast path still does not apply, falls through to the dequant+GEMM
   fallback (§5), which ignores bias, followed by the same bias-add kernel.

---

## 8. Environment Variables

| Variable | Type / default | Effect |
|----------|----------------|--------|
| `ORT_DISABLE_QMOE_ROUTER_GEMV_SPECIALIZATION` | bool, `0` | Disable the router GEMV specialization (§4.3); shapes fall back to the generic GEMV / dequant path. Useful for A/B benchmarking. |
| `ORT_FPA_INTB_GEMM` | int/string, `0` | Enable the CUTLASS weight-only path (§6). `0` or `off` disables it, otherwise enables it. |
| `ORT_MATMULNBITS_UNALIGNED4_FAST_PATH` | `0` or `1`, `0` | Opt in to FP16 scale-only raw INT4 tail-output kernels for N%8=4, block32 and M1..4 (§4.5). |
| `ORT_FPA_INTB_PROFILE_M` | comma list, unset | Override the M buckets profiled for the fpA_intB tactic cache (§6.1). The maximum value also bounds the initial profile range. Session-config equivalent: `ep.cuda.fpa_intb_profile_m`. |
| `ORT_CUDA_GEMM_TACTIC_CACHE_DIR` | path, unset | Directory for the persistent fpA_intB tactic cache (§6.1). Unset means the cache is in-process only. Session-config equivalent: `ep.cuda.gemm_tactic_cache_dir`. |
| `ORT_CUDA_GEMM_TACTIC_CACHE_PREFIX` | path prefix, unset | Explicit cache file prefix (§6.1); writes `<prefix>.matmulnbits_fpa_intb.tsv`. Session-config equivalent: `ep.cuda.gemm_tactic_cache_prefix`. |
| `ORT_CUDA_GEMM_TACTIC_CACHE_TO_MODEL` | bool, `0` | Store the fpA_intB tactic cache next to the model (§6.1). Session-config equivalent: `ep.cuda.gemm_tactic_cache_to_model`. |
| `ORT_CUDA_GEMM_TACTIC_CACHE_MODE` | string, `load_save` | `load_save`, `load` (read-only), or `save` (re-tune) for the fpA_intB tactic cache (§6.1). Session-config equivalent: `ep.cuda.gemm_tactic_cache_mode`. |
| `ORT_MATMULNBITS_FORCE_CHUNKED` | int, `0` | Force the chunked dequant+GEMM fallback (§5) regardless of the size heuristic, and bypass the fpA_intB M-chunking size condition (§6.2). |
| `ORT_MATMULNBITS_CHUNK_SIZE` | int64, `32768` | Target rows per chunk in the chunked fallback. Values `< 1` reset to the default. |
| `ORT_MATMULNBITS_M_CHUNK_SIZE` | int, `0` | Max rows of `A` per fpA_intB launch (§6.2). `0` disables M chunking. Overridden by the `ep.cuda.matmul_nbits_m_chunk_size` session config entry. Also applies to the CUDA plugin EP. |
| `ORT_FPA_INTB_DEQUANT_GEMM_MIN_M` | int in `[0, INT_MAX]`, `512` on SM 9.0 and `0` elsewhere | Minimum `M` for the dequantize-once + cuBLAS route of eligible symmetric INT8 nodes (§6.6). `0` disables it. Session option `ep.cuda.fpa_intb_dequant_gemm_min_m` takes precedence. Read once during kernel construction; an invalid value fails session initialization. |
| `ORT_MATMUL_NBITS_W8A8_PREFILL` | `0`, `1` or `2`, unset | INT8 activations for large `M` in nodes with `accuracy_level = 0` (§6.10); `2` includes INT4 weights. Session option `ep.cuda.matmul_nbits_w8a8_prefill` takes precedence. |
| `ORT_FPA_INTB_W8A8_MIN_M` | int, `512` on SM 12.0 and SM 8.9 and `0` elsewhere | Minimum `M` for the W8A8 route (§6.10). `0` disables it. |
| `ORT_FPA_INTB_W8A8_FUSED` | `0` or `1`, `1` | Use the fused W8A8 kernel on SM 12.x (§6.10) instead of the cuBLAS INT8 GEMM. The results are the same bits. |
| `ORT_TMA_GEMV` | `0` or `1`, `1` | Enable the SM 12.0 TMA decode GEMV (§6.11) for large INT4 (`block_size = 32`, short scales) and NVFP4 weights with `1 <= M <= 32`. |
| `ORT_DISABLE_FPA_INTB_GEMV_TC` | `1` disables, unset | Use the scalar fpA_intB GEMV kernel instead of the SM 9.0 tensor-core INT8 GEMV (§6.5). Accepts `0` or `1` (default `0`); session option `ep.cuda.disable_fpa_intb_gemv_tc` takes precedence. Read once during kernel construction. |
| `ORT_MATMUL_NBITS_PDL` | `0` or `1`, `1` | `0` starts the GEMV and short GEMM kernels only after the previous kernel has finished, also in the tactic profiler (§6.5). The BF16 x INT4 short GEMM overlaps the previous kernel only for up to 16 rows and if its thread blocks fit on the device at once. Tactics that were timed with and without the overlap are cached separately. Read once during kernel construction. `ORT_DENSE_PDL=0` turns the overlap off for all kernels of the process that use it. |
| `ORT_MATMUL_NBITS_L2_PREFETCH` | int, `4` on integrated GPUs and `0` elsewhere | K steps of weights that the tensor-core INT8 GEMV (§6.5) and the BF16 x INT4 short GEMM request for the L2 cache ahead of their loads when they overlap the previous kernel. Values are limited to `[0, K / 64]`. Read once during kernel construction. |
| `ORT_MATMUL_NBITS_FP8_PREFILL` | `0` or `1`, `0` | Run the large-`M` products of eligible INT4 nodes on SM 9.0 as FP8 E4M3 GEMMs (§6.9). Session option `ep.cuda.matmul_nbits_fp8_prefill` takes precedence. Read once during kernel construction; any other value fails session initialization. |

> Environment variables are read with ORT's cross-platform
> `ParseEnvironmentVariableWithDefault` helper (safe on Windows), not
> `std::getenv`. Tensor-core dispatch configuration is resolved during kernel
> construction and is never re-read during inference.

---

## 9. Testing

- CUDA EP internal tests run through `CUDA_EP_Unittest` in
  [onnxruntime/test/providers/cuda/cuda_provider_test.cc](../../../onnxruntime/test/providers/cuda/cuda_provider_test.cc).
  Run them from `onnxruntime_provider_test` with:

  ```bash
  ./onnxruntime_provider_test --gtest_filter=CUDA_EP_Unittest.*
  ```

  For the non-plugin CUDA EP, configure with `onnxruntime_USE_CUDA=ON`,
  `onnxruntime_BUILD_UNIT_TESTS=ON`, and `onnxruntime_ENABLE_CUDA_EP_INTERNAL_TESTS=ON`.
  Building the provider-test target also builds the internal-test module:

  ```bash
  cmake --build <build-directory> --config Release --target onnxruntime_provider_test
  ```

  On Windows, this is an aggregate build target: it compiles the internal-test
  objects, exports only the host symbols they require from the executable's static
  libraries, then links the executable. Generated `/INCLUDE` directives ensure MSVC
  extracts those symbols even when only the module references them.
  The module links against its import library.
  The tests remain in the module; there is no additional runtime interface. The executable
  remains named `onnxruntime_provider_test.exe`, and the CTest name remains
  `onnxruntime_provider_test`. The default build also includes both artifacts.

  Tests using core `Node` and `Tensor` objects call provider implementations through
  statically linked test adapters with opaque, borrowed pointers. The adapters use
  the existing provider-host accessors, avoiding the distinct core/provider C++ types
  in cross-translation-unit signatures. The module uses manual C++ API initialization
  consistently and imports host test utilities instead of linking a second copy that
  depends on the executable's `ort_env` global. On Windows it links `onnx_proto` directly.

  Before the full build, Windows CUDA CI builds only `onnxruntime_provider_test`
  and requires the executable, its import library, and the internal-test DLL to be produced from
  fresh outputs. It then runs `CUDA_EP_Unittest.All` explicitly on the GPU runner.
  Its XML report must contain the completed wrapper test. The wrapper also requires
  at least one successful internal test after execution; an empty or entirely skipped
  internal run fails the check.

  This wrapper executes the internal CUDA-UT shared library and covers the
  fpA_intB / MatMulNBits groupwise GEMM tests under
  [onnxruntime/test/contrib_ops/cuda_kernels/fpA_intB_gemm_kernel_test.cc](../../../onnxruntime/test/contrib_ops/cuda_kernels/fpA_intB_gemm_kernel_test.cc)
  as well as the SM90 validation tests in
  [onnxruntime/test/contrib_ops/cuda_kernels/matmul_nbits_sm90_validation_test.cc](../../../onnxruntime/test/contrib_ops/cuda_kernels/matmul_nbits_sm90_validation_test.cc).
- Python operator tests: `onnxruntime/test/python/transformers` (see the QMoE /
  GEMV profiling helpers, e.g. `profile_qmoe_gemv.sh`).
- CUDA prepacked-weight parity tests:
  [onnxruntime/test/python/quantization/test_op_matmulnbits_prepacked_cuda.py](../../../onnxruntime/test/python/quantization/test_op_matmulnbits_prepacked_cuda.py).
  These use `onnxruntime_cuda_quant_preprocess.pack_weights_for_cuda_mixed_gemm(..., 80)` to produce
  `weight_prepacked=1` initializers and compare their outputs against runtime
  fpA_intB prepacking for int4/int8 and GEMV/GEMM-shaped `M` values.
- Constructor failure tests for unsupported prepacked configurations live in
  [onnxruntime/test/contrib_ops/matmul_4bits_test.cc](../../../onnxruntime/test/contrib_ops/matmul_4bits_test.cc).
- CUDA 2-bit fused, fallback, chunked, and validation coverage lives in
  [onnxruntime/test/contrib_ops/matmul_2bits_test.cc](../../../onnxruntime/test/contrib_ops/matmul_2bits_test.cc).
  Run it from `onnxruntime_provider_test` with
  `--gtest_filter=MatMul2BitsCuda.*`.
- fpA_intB tactic cache (§6.3) unit tests:
  [onnxruntime/test/contrib_ops/cuda_kernels/gemm_tactic_cache_test.cc](../../../onnxruntime/test/contrib_ops/cuda_kernels/gemm_tactic_cache_test.cc)
  (config serialize/parse round-trip, signature-mismatch rejection, appended-column
  tolerance, store/load and merge). Build with `onnxruntime_ENABLE_CUDA_EP_INTERNAL_TESTS=ON`
  and run `./onnxruntime_provider_test --gtest_filter=CUDA_EP_Unittest.All`.
- fpA_intB GEMV `M = 8` tile dispatch (§6.4), in
  [onnxruntime/test/contrib_ops/cuda_kernels/fpA_intB_gemm_kernel_test.cc](../../../onnxruntime/test/contrib_ops/cuda_kernels/fpA_intB_gemm_kernel_test.cc):
  the four `*M8NarrowTile` fixtures check the executed `CtaN` against the
  dispatch rule of the device they run on (the A100 windows on an A100, the H200
  rule on an H200) and compare `M = 8` bitwise with two `M = 4` launches and with
  the CUTLASS reference; they also check that a launch that does not report its
  device uses the device-independent cutoffs. The fixtures are scale-only
  `block_size = 32` launches; bias and the other group sizes are covered by the
  pure-function tests. `FpAIntBGemvTest.A100M8DispatchUsesMeasuredWindows`,
  `FpAIntBGemvTest.A100M8DispatchKeepsDefaultTileWithBias`,
  `FpAIntBGemvTest.H200M8DispatchUsesMeasuredRule`,
  `FpAIntBGemvTest.H200M8DispatchCapsFollowWeightAndScaleBytes`,
  `FpAIntBGemvTest.H200M8DispatchWithBiasUsesWaveWindowOnly`,
  `FpAIntBGemvTest.OtherDevicesKeepM8DispatchCutoffs` and the
  `FpAIntBGemvTest.*DeviceRequiresMatchingSmAndSmCount` tests evaluate
  `PickM8GemvCtaN` and the device predicates for every device class and are
  independent of the GPU model.
- fpA_intB tensor-core INT8 GEMV (§6.5), in
  [onnxruntime/test/contrib_ops/cuda_kernels/fpA_intB_gemv_int8_tensor_core_test.cc](../../../onnxruntime/test/contrib_ops/cuda_kernels/fpA_intB_gemv_int8_tensor_core_test.cc)
  (`Int8TensorCoreGemvTest.*`, run through `CUDA_EP_Unittest.All`): one-hot
  activations isolate the dequantization and must match the scalar kernel
  bitwise, random activations are compared with a reference, a row's result must
  not depend on the row count, the launch configuration must follow the grid
  size, and launches outside the gate must use the scalar kernel. The tests skip
  on devices other than SM 9.0.
- fpA_intB tensor-core INT4 GEMV (§6.7), in
  [onnxruntime/test/contrib_ops/cuda_kernels/fpA_intB_gemv_int4_tensor_core_test.cc](../../../onnxruntime/test/contrib_ops/cuda_kernels/fpA_intB_gemv_int4_tensor_core_test.cc)
  (`Int4TensorCoreGemvTest.*`): one-hot activations at every K position must
  match the scalar kernel for one and two row tiles and both column-tile widths,
  random activations for 2-16 rows are compared with a double-precision
  reference (including each 2-8-row and 9-16-row tile configuration), a row's result must not
  depend on the row count (also with the cluster split-K), and single-row, non-SM-9.x or `tensor_core = false`
  launches must use the scalar kernel. `FusedSwiGluMatchesUnfusedOutputs` checks
  the fused SwiGLU epilogues of the scalar and tensor-core kernels against the
  unfused outputs. The tests report SM 9.0 to the dispatcher, so they run on any
  SM 8.0+ device (the cluster split-K runs on SM 9.x devices only; elsewhere the
  deep-K shapes take the unsplit configuration).
- Fused SwiGLU through the operator (§6.8), in
  [matmul_nbits_fpa_intb_layout_test.cc](../../../onnxruntime/test/contrib_ops/matmul_nbits_fpa_intb_layout_test.cc)
  (`MatMulNBitsFpAIntBLayoutTest.Bf16Int4SwiGluActivationMatchesUnfusedProjection`:
  the GEMV, CUTLASS and dequantize + cuBLAS routes against the unfused projection)
  and `MatMulNBits.ActivationRejectedByCpuKernel`.
- FP8 prefill (§6.9), in the same file:
  `MatMulNBitsFpAIntBLayoutTest.Fp8PrefillRoundsLargeMProductsToE4M3` (SM 9.0) feeds
  rows with one nonzero activation that E4M3 cannot represent, against weights with
  power-of-two group scales that it can. At 8704 rows (two activation chunks) every
  output must equal the E4M3-rounded product exactly, for FP16 and BF16, with and
  without `activation = "swiglu"`. At 64 rows it must equal the exact product.
  `Fp8PrefillOptionAcceptsOnlyZeroOrOne` checks the option validation, and
  `MatMulNBitsWorkspace.Fp8PrefillScratchAgreementAcrossLevels` (CUDA EP internal tests)
  that the Level-1 estimate, the Level-2 declaration and the runtime request agree.
- W8A8 prefill (§6.10): `TestMatMulNBitsW8A8Prefill` in
  [test_matmul_nbits_short_gemm.py](../../../onnxruntime/test/python/transformers/test_matmul_nbits_short_gemm.py)
  checks by the `ORT_FPA_INTB_DEBUG` output which kernel runs for each option value, at
  511 and 512 rows and with tensors at offsets of 2 to 32 bytes, and that the fused
  kernel returns the bits of the cuBLAS route (SM 12.x). `MatMulNBitsFpAIntBLayout.W8A8*`
  covers BF16 scales near both ends of the range, infinities and NaN, and
  `MatMulNBitsWorkspace.*W8A8*` (CUDA EP internal tests) the estimates.
  `ORT_FPA_INTB_W8A8_MIN_M` lets the cuBLAS route run on every SM 8.0+ device.
- GEMV profiling baselines and methodology are recorded in
  [qmoe_gemv_experiments.md](qmoe_gemv_experiments.md) and, for small-`M`
  MatMulNBits GEMV, in
  [matmul_nbits_small_m_experiments.md](matmul_nbits_small_m_experiments.md).
- To compare the router specialization against the generic path, run the same
  model with and without `ORT_DISABLE_QMOE_ROUTER_GEMV_SPECIALIZATION=1`.

After editing any `.cu` kernel, rebuild the CUDA provider
(`ninja onnxruntime_providers_cuda`) and re-run the relevant tests; note the
nvcc incremental-build caveats in the repository build notes.
